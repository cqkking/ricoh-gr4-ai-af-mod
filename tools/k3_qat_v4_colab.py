#!/usr/bin/env python3
"""
Colab T4 GPU Multi-Source UniDet + OHEM + Anti-Color-Shortcut v4 INT16 QAT trainer
for Ricoh GR IV CEVA-XM4 (K-3 III 56x38 U-Net).

Key fixes over v3 based on 13 real-camera photos (R0000239..R0000251):
  1. Strong Color/Hue/Saturation Jitter + 20% Grayscale -> breaks red/pink flower color shortcut
  2. Oxford Flowers102 (1,600 pure flower images) + COCO val2017 (~2,200 clutter hard negatives)
  3. OHEM (Online Hard Negative Pixel Mining): top 12% hardest bg/non-face pixels get 3x weight
  4. Multi-scale Zoom-Out (0.55x-0.92x, p=0.35) -> fixes medium/far small side-profile recall (R0000240)
  5. Oxford-IIIT Pet top 14% ear-tip trim -> centers Ch1 box on cat/dog eyes/face instead of ear tips
  6. WIDER FACE train (up to 6,000 real face images) for training, WIDER FACE val for clean validation
"""
import hashlib
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/content")
from k3_qat_scaffold import BLOB1_LAYER_SPECS, DEFAULT_Q_SHIFTS, build_pytorch_model, make_disk_psf_kernel, quantize_int16

LB_ROW_MIN = 9
LB_ACTIVE_H = 38
GRID_W = 56
GRID_H = 56


def apply_disk_psf(img_hwc: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return img_hwc
    k = make_disk_psf_kernel(radius)
    kh, kw = k.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(img_hwc, ((py, py), (px, px), (0, 0)), mode="reflect")
    out = np.zeros_like(img_hwc, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            w = float(k[dy, dx])
            if w > 0.0:
                out += w * padded[dy : dy + img_hwc.shape[0], dx : dx + img_hwc.shape[1], :]
    return np.clip(out, 0.0, 1.0)


def letterbox_canvas(img: Image.Image):
    ow, oh = img.size
    scale = min(GRID_W / max(ow, 1), LB_ACTIVE_H / max(oh, 1))
    nw = max(1, int(round(ow * scale)))
    nh = max(1, int(round(oh * scale)))
    ox = (GRID_W - nw) // 2
    oy = LB_ROW_MIN + (LB_ACTIVE_H - nh) // 2
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
    canvas[oy : oy + nh, ox : ox + nw, :] = np.asarray(resized, dtype=np.uint8)
    return canvas, scale, ox, oy, nw, nh


def load_wider_split(gt_path: Path, img_root: Path, max_samples: int, seed: int):
    t0 = time.time()
    lines = [ln.strip() for ln in gt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries = []
    i = 0
    while i < len(lines):
        rel = lines[i]; i += 1
        n = int(lines[i]); i += 1
        boxes = []
        if n == 0:
            i += 1
        else:
            for _ in range(n):
                parts = list(map(int, lines[i].split())); i += 1
                x, y, w, h = parts[0], parts[1], parts[2], parts[3]
                invalid = parts[7] if len(parts) > 7 else 0
                if invalid == 0 and w > 4 and h > 4:
                    boxes.append((x, y, x + w, y + h))
        if boxes:
            entries.append((rel, boxes))
    rng = random.Random(seed)
    rng.shuffle(entries)
    samples = []
    for rel, boxes in entries:
        if len(samples) >= max_samples:
            break
        p = img_root / rel
        if not p.exists():
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        canvas, scale, ox, oy, nw, nh = letterbox_canvas(img)
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        mask[oy : oy + nh, ox : ox + nw] = 3  # UniDet Non-Face
        valid = 0
        for x1_o, y1_o, x2_o, y2_o in boxes:
            x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
            if (x2 - x1) >= 2 and (y2 - y1) >= 2 and (x2 - x1) * (y2 - y1) >= 6:
                mask[y1:y2, x1:x2] = 1
                valid += 1
        if valid == 0:
            continue
        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        samples.append((canvas, mask, "wider"))
    print(f"[DATA] WIDER ({gt_path.name}): {len(samples)} imgs in {time.time()-t0:.1f}s", flush=True)
    return samples


def load_oxford_pets(pet_root: Path, max_samples: int = 3686, seed: int = 42):
    t0 = time.time()
    xml_files = sorted((pet_root / "annotations" / "xmls").glob("*.xml"))
    random.Random(seed).shuffle(xml_files)
    samples = []
    for xp in xml_files:
        if len(samples) >= max_samples:
            break
        ip = pet_root / "images" / f"{xp.stem}.jpg"
        tp = pet_root / "annotations" / "trimaps" / f"{xp.stem}.png"
        if not ip.exists():
            continue
        try:
            root = ET.parse(xp).getroot()
            hbs = []
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None: continue
                x1, y1 = int(float(bb.findtext("xmin", "0"))), int(float(bb.findtext("ymin", "0")))
                x2, y2 = int(float(bb.findtext("xmax", "0"))), int(float(bb.findtext("ymax", "0")))
                if x2 > x1 and y2 > y1:
                    # Trim top 14% to avoid ear-tip upward center bias
                    y1_adj = y1 + int(round((y2 - y1) * 0.14))
                    hbs.append((x1, y1_adj, x2, y2))
            if not hbs: continue
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue
        canvas, scale, ox, oy, nw, nh = letterbox_canvas(img)
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        if tp.exists():
            try:
                tri = np.asarray(Image.open(tp).resize((nw, nh), Image.NEAREST), dtype=np.uint8)
                sub = mask[oy : oy + nh, ox : ox + nw]
                sub[(tri == 1) | (tri == 3)] = 2
            except Exception:
                pass
        valid = 0
        for x1_o, y1_o, x2_o, y2_o in hbs:
            x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
            if (x2 - x1) >= 2 and (y2 - y1) >= 2 and (x2 - x1) * (y2 - y1) >= 6:
                mask[y1:y2, x1:x2] = 1
                valid += 1
        if valid == 0:
            continue
        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        samples.append((canvas, mask, "pet"))
    print(f"[DATA] Oxford-IIIT Pet: {len(samples)} imgs in {time.time()-t0:.1f}s", flush=True)
    return samples


def load_coco_val2017(coco_root: Path, seed: int = 42):
    t0 = time.time()
    ann = json.loads((coco_root / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    by_img = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append((a["category_id"], a["bbox"]))
    img_dir = coco_root / "val2017"
    persons, negs = [], []
    for im_meta in ann["images"]:
        p = img_dir / im_meta["file_name"]
        if not p.exists():
            continue
        anns = by_img.get(im_meta["id"], [])
        has_pet = any(c in (17, 18) for c, _ in anns)  # COCO cat=17, dog=18
        person_bbs = [bb for c, bb in anns if c == 1]  # COCO person=1
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        canvas, scale, ox, oy, nw, nh = letterbox_canvas(img)
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        has_p = False
        uppers = []
        for x, y, w, h in person_bbs:
            x1 = max(ox, min(ox + nw - 1, int(round(x * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round((x + w) * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round((y + h) * scale)) + oy))
            if (x2 - x1) * (y2 - y1) < 20:
                continue
            has_p = True
            mask[y1:y2, x1:x2] = 2
            uppers.append((x1, y1, x2, max(y1 + 2, min(y2, y1 + int(round((y2 - y1) * 0.35))))))
        for x1, y1, x2, y2 in uppers:
            mask[y1:y2, x1:x2] = 4
        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        if has_p:
            persons.append((canvas, mask, "coco_person"))
        elif not has_pet:
            negs.append((canvas, mask, "neg"))
    rng = random.Random(seed)
    rng.shuffle(persons); rng.shuffle(negs)
    print(f"[DATA] COCO val2017: {len(persons)} persons + {len(negs)} hard-negs in {time.time()-t0:.1f}s", flush=True)
    return persons, negs


def load_flowers_neg(flowers_root: Path, max_samples: int = 1600, seed: int = 42):
    t0 = time.time()
    jpgs = sorted((flowers_root / "jpg").glob("*.jpg"))
    random.Random(seed).shuffle(jpgs)
    samples = []
    zero_mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    for p in jpgs[:max_samples]:
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        canvas, *_ = letterbox_canvas(img)
        samples.append((canvas, zero_mask.copy(), "flower_neg"))
    print(f"[DATA] Flowers102 hard-negs: {len(samples)} imgs in {time.time()-t0:.1f}s", flush=True)
    return samples


def color_jitter_and_gray(active_u8: np.ndarray) -> np.ndarray:
    im = Image.fromarray(active_u8, mode="RGB")
    if random.random() < 0.20:
        im = im.convert("L").convert("RGB")
    else:
        if random.random() < 0.70:
            # Random hue rotation via HSV
            hsv = np.asarray(im.convert("HSV"), dtype=np.int16).copy()
            hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-45, 45)) % 256
            im = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")
        if random.random() < 0.70:
            im = ImageEnhance.Color(im).enhance(random.uniform(0.35, 1.85))
        if random.random() < 0.60:
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.65, 1.45))
        if random.random() < 0.60:
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.70, 1.30))
    return np.asarray(im, dtype=np.uint8)


class GR4V4Dataset(Dataset):
    def __init__(self, samples, is_train: bool):
        self.samples = samples
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        arr_u8, msk_u8, tag = self.samples[idx]
        arr_u8 = arr_u8.copy()
        lbl = msk_u8.copy()

        if self.is_train:
            # Horizontal flip
            if random.random() < 0.5:
                arr_u8 = arr_u8[:, ::-1, :].copy()
                lbl = lbl[:, ::-1].copy()

            # Multi-scale zoom-out (teaches medium/far small side-profile heads like R0000240)
            if random.random() < 0.35:
                sc = random.uniform(0.55, 0.90)
                nw = max(16, int(round(GRID_W * sc)))
                nh = max(12, int(round(LB_ACTIVE_H * sc)))
                ox = random.randint(0, GRID_W - nw)
                oy = LB_ROW_MIN + random.randint(0, LB_ACTIVE_H - nh)
                act_im = Image.fromarray(arr_u8[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H], mode="RGB").resize((nw, nh), Image.BILINEAR)
                act_mk = Image.fromarray(lbl[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H], mode="L").resize((nw, nh), Image.NEAREST)
                bg_val = np.array([random.randint(30, 210) for _ in range(3)], dtype=np.uint8)
                new_arr = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
                new_arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = bg_val
                new_arr[oy : oy + nh, ox : ox + nw] = np.asarray(act_im, dtype=np.uint8)
                new_lbl = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
                new_lbl[oy : oy + nh, ox : ox + nw] = np.asarray(act_mk, dtype=np.uint8)
                arr_u8, lbl = new_arr, new_lbl

            # Strong Color/Hue Jitter + 20% Grayscale on active window
            arr_u8[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = color_jitter_and_gray(
                arr_u8[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H]
            )

            arr = arr_u8.astype(np.float32) / 255.0
            # Backlit / silhouette gamma crush
            if random.random() < 0.30:
                active = arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H]
                gamma = random.uniform(1.6, 2.6)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = np.power(np.clip(active, 1e-4, 1.0), gamma)
            # Disk-PSF optical defocus
            if random.random() < 0.25:
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = apply_disk_psf(
                    arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H], random.randint(1, 2)
                )
        else:
            arr = arr_u8.astype(np.float32) / 255.0

        lbl[:LB_ROW_MIN, :] = 0
        lbl[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), torch.from_numpy(lbl.astype(np.int64)), tag


def unidet_ohem_loss(logits: torch.Tensor, target: torch.Tensor):
    """
    UniDet partial-annotation loss + OHEM (Online Hard Negative Pixel Mining):
    Top 12% hardest background / non-face pixels (where Ch1 falsely fires) get 3.0x weight.
    """
    log_Z = torch.logsumexp(logits, dim=1)
    z0, z1, z2 = logits[:, 0], logits[:, 1], logits[:, 2]

    loss_map = torch.zeros_like(log_Z)
    w_map = torch.zeros_like(log_Z)

    m0 = target == 0
    m1 = target == 1
    m2 = target == 2
    m3 = target == 3
    m4 = target == 4

    if m0.any():
        loss_map[m0] = log_Z[m0] - z0[m0]
        w_map[m0] = 1.0
    if m1.any():
        loss_map[m1] = log_Z[m1] - z1[m1]
        w_map[m1] = 3.0
    if m2.any():
        loss_map[m2] = log_Z[m2] - z2[m2]
        w_map[m2] = 1.8
    if m3.any():
        loss_map[m3] = log_Z[m3] - torch.logaddexp(z0[m3], z2[m3])
        w_map[m3] = 1.2
    if m4.any():
        loss_map[m4] = log_Z[m4] - torch.logaddexp(z1[m4], z2[m4])
        w_map[m4] = 1.5

    # OHEM on active-window background & non-face pixels
    neg_mask = (m0 | m3).clone()
    neg_mask[:, :LB_ROW_MIN, :] = False
    neg_mask[:, LB_ROW_MIN + LB_ACTIVE_H :, :] = False
    neg_losses = loss_map[neg_mask]
    if neg_losses.numel() > 64:
        k = max(1, int(neg_losses.numel() * 0.12))
        thresh = torch.topk(neg_losses, k, largest=True).values[-1]
        hard_neg = neg_mask & (loss_map >= thresh)
        w_map[hard_neg] = w_map[hard_neg] * 3.0

    return (loss_map * w_map).sum() / w_map.sum().clamp_min(1.0)


def save_npz(model, out_npz: Path, init_npz: Path):
    init_data = np.load(init_npz)
    mm = np.clip(np.round(model.mean_map.detach().cpu().numpy().reshape(-1)), 0, 255).astype(np.uint8)
    tensors = {
        "mean_map": mm,
        "std_map": np.asarray(init_data["std_map"], dtype=np.uint8).reshape(-1),
    }
    for attr, wname, bname, _shape, b_len, q_sh in BLOB1_LAYER_SPECS:
        layer = getattr(model, attr)
        w = layer.weight.detach().cpu().numpy().reshape(-1)
        tensors[wname] = quantize_int16(w, q_shift=q_sh)
        b_out = np.zeros(b_len, dtype=np.int16)
        if layer.bias is not None:
            b_q = quantize_int16(layer.bias.detach().cpu().numpy().reshape(-1), q_shift=0)
            b_out[: min(len(b_q), b_len)] = b_q[: min(len(b_q), b_len)]
        tensors[bname] = b_out
    for k in init_data.files:
        if k not in tensors:
            tensors[k] = np.asarray(init_data[k])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **tensors)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    wf_tr = load_wider_split(Path("/content/ds/wider/wider_face_split/wider_face_train_bbx_gt.txt"),
                             Path("/content/ds/wider/WIDER_train/images"), max_samples=5500, seed=42)
    wf_va = load_wider_split(Path("/content/ds/wider/wider_face_split/wider_face_val_bbx_gt.txt"),
                             Path("/content/ds/wider/WIDER_val/images"), max_samples=500, seed=42)
    pets = load_oxford_pets(Path("/content/ds/pets"), max_samples=3686, seed=42)
    coco_p, coco_n = load_coco_val2017(Path("/content/ds/coco2017"), seed=42)
    flowers = load_flowers_neg(Path("/content/ds/flowers"), max_samples=1600, seed=42)

    def split(lst, vf=0.10):
        vn = max(1, int(len(lst) * vf))
        return lst[vn:], lst[:vn]

    tr_pet, va_pet = split(pets, 0.10)
    tr_cp, va_cp = split(coco_p, 0.10)
    tr_cn, va_cn = split(coco_n, 0.10)
    tr_fl, va_fl = split(flowers, 0.10)

    train_samples = wf_tr + tr_pet + tr_cp + tr_cn + tr_fl
    val_samples = wf_va + va_pet + va_cp + va_cn + va_fl
    random.Random(42).shuffle(train_samples)
    print(
        f"[SPLIT] train={len(train_samples)} (wf={len(wf_tr)}, pet={len(tr_pet)}, coco_p={len(tr_cp)}, coco_n={len(tr_cn)}, flower={len(tr_fl)}) | "
        f"val={len(val_samples)} (wf={len(wf_va)}, pet={len(va_pet)}, coco_p={len(va_cp)}, coco_n={len(va_cn)}, flower={len(va_fl)})",
        flush=True,
    )

    train_loader = DataLoader(GR4V4Dataset(train_samples, True), batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(GR4V4Dataset(val_samples, False), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    model, _ = build_pytorch_model()
    model.load_from_npz(Path("/content/k3_stock.npz"))
    model = model.to(device)

    epochs = 24
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for xb, yb, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits_q2 = model(xb * 255.0, quantize=True)
            loss = unidet_ohem_loss(logits_q2 * 0.25, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
        scheduler.step()

        model.eval()
        va_loss = 0.0
        ch1_tp = ch1_fp = ch1_fn = 0
        wf_hit = wf_tot = pet_hit = pet_tot = neg_fp = neg_tot = fl_fp = fl_tot = 0
        with torch.no_grad():
            for xb, yb, tags in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits_q2 = model(xb * 255.0, quantize=True)
                va_loss += float(unidet_ohem_loss(logits_q2 * 0.25, yb).item())
                pred = logits_q2.argmax(dim=1)
                p_act = pred[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                y_act = yb[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                eval_m = y_act != 4
                ch1_tp += int(((p_act == 1) & (y_act == 1) & eval_m).sum())
                ch1_fp += int(((p_act == 1) & (y_act != 1) & eval_m).sum())
                ch1_fn += int(((p_act != 1) & (y_act == 1) & eval_m).sum())
                for i, tg in enumerate(tags):
                    n_p1 = int((p_act[i] == 1).sum())
                    if tg == "wider":
                        wf_tot += 1
                        if n_p1 >= 4: wf_hit += 1
                    elif tg == "pet":
                        pet_tot += 1
                        if n_p1 >= 4: pet_hit += 1
                    elif tg == "neg":
                        neg_tot += 1
                        if n_p1 >= 6: neg_fp += 1
                    elif tg == "flower_neg":
                        fl_tot += 1
                        if n_p1 >= 6: fl_fp += 1

        ch1_iou = ch1_tp / max(ch1_tp + ch1_fp + ch1_fn, 1)
        wf_r = wf_hit / max(wf_tot, 1)
        pet_r = pet_hit / max(pet_tot, 1)
        neg_fpr = neg_fp / max(neg_tot, 1)
        fl_fpr = fl_fp / max(fl_tot, 1)
        score = ch1_iou + 0.30 * wf_r + 0.25 * pet_r - 0.35 * neg_fpr - 0.35 * fl_fpr
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"E{epoch:02d}/{epochs} ({time.time()-t0:4.1f}s) | tr={tr_loss/len(train_loader):.4f} va={va_loss/len(val_loader):.4f} | "
            f"IoU={ch1_iou*100:5.1f}% | wf={wf_r*100:5.1f}% pet={pet_r*100:5.1f}% | negFP={neg_fpr*100:4.1f}% flFP={fl_fpr*100:4.1f}% | sc={score:.3f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    out_npz = Path("/content/k3_v4_qat.npz")
    save_npz(model, out_npz, Path("/content/k3_stock.npz"))
    print(f"[DONE] Saved {out_npz} ({out_npz.stat().st_size} B) | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
