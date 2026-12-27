#!/usr/bin/env python3
"""
Multi-source UniDet INT16 QAT v3 trainer for Ricoh GR IV CEVA-XM4 (K-3 III 56x38 U-Net).

Data sources & UniDet partial-annotation masking (5-state label map):
  0 = Strict Ch0 (background / hard negative / letterbox black bars)
  1 = Strict Ch1 (exact head: WIDER FACE human head, Oxford-IIIT Pet XML head)
  2 = Strict Ch2 (body: Oxford-IIIT Pet trimap body, COCO person lower torso)
  3 = UniDet Non-Face (Ch0 or Ch2, NOT Ch1): WIDER FACE pixels outside face boxes
  4 = UniDet Upper-Body (Ch1 or Ch2, NOT Ch0): COCO person upper 35% (avoids shoulder bloat on Ch1)

Aligned with recall-friendly operating point:
  - Strong coverage of side/profile/head-down/backlit heads (WIDER FACE) + back-of-body (COCO Ch2)
  - Crisp pet head localization (Oxford-IIIT Pet XML + trimaps)
  - All ~1,192 COCO hard-negative scenes to suppress complex-background false triggers
"""
import argparse
import hashlib
import io
import json
import random
import struct
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec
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


def load_wider_face(wf_root: Path, max_samples: int = 2400, seed: int = 42):
    t0 = time.time()
    gt_path = wf_root / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    img_root = wf_root / "WIDER_val" / "images"
    lines = [ln.strip() for ln in gt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    entries = []
    i = 0
    while i < len(lines):
        rel = lines[i]
        i += 1
        n = int(lines[i])
        i += 1
        boxes = []
        if n == 0:
            i += 1
        else:
            for _ in range(n):
                parts = list(map(int, lines[i].split()))
                i += 1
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
        # Active window defaults to 3 (UniDet Non-Face: Ch0 or Ch2, NOT Ch1); black bars = 0
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        mask[oy : oy + nh, ox : ox + nw] = 3
        valid_faces = 0
        for x1_o, y1_o, x2_o, y2_o in boxes:
            x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
            if (x2 - x1) >= 2 and (y2 - y1) >= 2 and (x2 - x1) * (y2 - y1) >= 6:
                mask[y1:y2, x1:x2] = 1
                valid_faces += 1
        if valid_faces == 0:
            continue
        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        samples.append((canvas, mask, "wider"))

    print(f"[DATA] WIDER FACE: {len(samples)} images in {time.time()-t0:.1f}s", flush=True)
    return samples


def load_oxford_pets(pet_root: Path, max_samples: int = 2000, seed: int = 42):
    t0 = time.time()
    xml_dir = pet_root / "annotations" / "xmls"
    tri_dir = pet_root / "annotations" / "trimaps"
    img_dir = pet_root / "images"
    xml_files = sorted(xml_dir.glob("*.xml"))
    rng = random.Random(seed)
    rng.shuffle(xml_files)

    samples = []
    for xp in xml_files:
        if len(samples) >= max_samples:
            break
        stem = xp.stem
        ip = img_dir / f"{stem}.jpg"
        tp = tri_dir / f"{stem}.png"
        if not ip.exists():
            continue
        try:
            tree = ET.parse(xp)
            root = tree.getroot()
            head_boxes = []
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                x1 = int(float(bb.findtext("xmin", "0")))
                y1 = int(float(bb.findtext("ymin", "0")))
                x2 = int(float(bb.findtext("xmax", "0")))
                y2 = int(float(bb.findtext("ymax", "0")))
                if x2 > x1 and y2 > y1:
                    head_boxes.append((x1, y1, x2, y2))
            if not head_boxes:
                continue
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue

        canvas, scale, ox, oy, nw, nh = letterbox_canvas(img)
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)

        # Body segmentation from trimap (1 = pet foreground, 2 = bg, 3 = boundary)
        if tp.exists():
            try:
                tri = Image.open(tp).resize((nw, nh), Image.NEAREST)
                tri_arr = np.asarray(tri, dtype=np.uint8)
                fg = (tri_arr == 1) | (tri_arr == 3)
                sub = mask[oy : oy + nh, ox : ox + nw]
                sub[fg] = 2
            except Exception:
                pass

        valid_heads = 0
        for x1_o, y1_o, x2_o, y2_o in head_boxes:
            x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
            if (x2 - x1) >= 2 and (y2 - y1) >= 2 and (x2 - x1) * (y2 - y1) >= 6:
                mask[y1:y2, x1:x2] = 1
                valid_heads += 1
        if valid_heads == 0:
            continue
        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0
        samples.append((canvas, mask, "pet"))

    print(f"[DATA] Oxford-IIIT Pet: {len(samples)} images in {time.time()-t0:.1f}s", flush=True)
    return samples


def load_coco_parquet(parquet_path: Path, seed: int = 42):
    t0 = time.time()
    tbl = pq.read_table(parquet_path, columns=["image", "objects"])
    imgs_col = tbl["image"].to_pylist()
    objs_col = tbl["objects"].to_pylist()

    persons, negs = [], []
    for i in range(tbl.num_rows):
        o = objs_col[i]
        cats = o["category"]
        bboxes = o["bbox"]
        img = Image.open(io.BytesIO(imgs_col[i]["bytes"])).convert("RGB")
        canvas, scale, ox, oy, nw, nh = letterbox_canvas(img)
        mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)

        has_person = False
        has_pet = False
        upper_boxes = []
        for bb, c in zip(bboxes, cats):
            if c in (15, 16):
                has_pet = True
            if c != 0:
                continue
            x1_o, y1_o, x2_o, y2_o = bb
            x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
            y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
            x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
            y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
            bw, bh = x2 - x1, y2 - y1
            if bw * bh < 20:
                continue
            has_person = True
            mask[y1:y2, x1:x2] = 2
            hy2 = max(y1 + 2, min(y2, y1 + int(round(bh * 0.35))))
            upper_boxes.append((x1, y1, x2, hy2))

        for x1, y1, x2, y2 in upper_boxes:
            mask[y1:y2, x1:x2] = 4  # UniDet Upper-Body: Ch1 or Ch2, NOT Ch0

        mask[:LB_ROW_MIN, :] = 0
        mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0

        if has_person:
            persons.append((canvas, mask, "coco_person"))
        elif not has_pet:
            # Pure hard negative (street, indoor clutter, furniture, vehicles, food, etc.)
            negs.append((canvas, mask, "neg"))

    rng = random.Random(seed)
    rng.shuffle(persons)
    rng.shuffle(negs)
    print(f"[DATA] COCO: {len(persons)} persons + {len(negs)} hard-negatives in {time.time()-t0:.1f}s", flush=True)
    return persons, negs


class GR4MultiSourceDataset(Dataset):
    def __init__(self, samples, is_train: bool, disk_psf_prob: float = 0.30, backlit_prob: float = 0.35):
        self.samples = samples
        self.is_train = is_train
        self.disk_psf_prob = disk_psf_prob
        self.backlit_prob = backlit_prob

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        arr_u8, msk_u8, tag = self.samples[idx]
        arr = arr_u8.astype(np.float32) / 255.0
        lbl = msk_u8.astype(np.int64)

        if self.is_train:
            if random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                lbl = lbl[:, ::-1].copy()

            if random.random() < self.backlit_prob:
                active = arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H]
                gamma = random.uniform(1.6, 2.7)
                active = np.power(np.clip(active, 1e-4, 1.0), gamma)
                if random.random() < 0.5:
                    bg_m = (lbl[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] == 0)[..., None]
                    active = np.where(bg_m, np.clip(active * random.uniform(1.15, 1.5), 0.0, 1.0), active)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = active
            else:
                gain = random.uniform(0.75, 1.25)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = np.clip(
                    arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] * gain, 0.0, 1.0
                )

            if random.random() < self.disk_psf_prob:
                r = random.randint(1, 3)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = apply_disk_psf(
                    arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H], r
                )

        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), torch.from_numpy(lbl), tag


def unidet_masked_loss(logits: torch.Tensor, target: torch.Tensor, w_ch0=1.0, w_ch1=3.2, w_ch2=1.8, w_u3=1.0, w_u4=1.5):
    """
    Vectorized UniDet partial-annotation loss over [B, 3, H, W] logits and [B, H, W] 5-state target.
    """
    log_Z = torch.logsumexp(logits, dim=1)  # [B, H, W]
    z0, z1, z2 = logits[:, 0], logits[:, 1], logits[:, 2]

    loss_map = torch.zeros_like(log_Z)
    w_map = torch.zeros_like(log_Z)

    m0 = target == 0
    m1 = target == 1
    m2 = target == 2
    m3 = target == 3  # Non-Face: log(exp(z0) + exp(z2)) - log_Z
    m4 = target == 4  # Upper-Body: log(exp(z1) + exp(z2)) - log_Z

    if m0.any():
        loss_map[m0] = log_Z[m0] - z0[m0]
        w_map[m0] = w_ch0
    if m1.any():
        loss_map[m1] = log_Z[m1] - z1[m1]
        w_map[m1] = w_ch1
    if m2.any():
        loss_map[m2] = log_Z[m2] - z2[m2]
        w_map[m2] = w_ch2
    if m3.any():
        lse02 = torch.logaddexp(z0[m3], z2[m3])
        loss_map[m3] = log_Z[m3] - lse02
        w_map[m3] = w_u3
    if m4.any():
        lse12 = torch.logaddexp(z1[m4], z2[m4])
        loss_map[m4] = log_Z[m4] - lse12
        w_map[m4] = w_u4

    return (loss_map * w_map).sum() / w_map.sum().clamp_min(1.0)


def export_packed_npz_and_df_ex(model, out_npz: Path, stock_df_ex: Path, out_df_ex: Path, init_npz: Path):
    manifest = codec.load_manifest()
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
    for layer in manifest["blob2_head"]["layers"]:
        tensors[layer["name"]] = np.asarray(init_data[layer["name"]], dtype=np.int16).reshape(-1)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **tensors)
    blob = codec.pack_npz_to_blob(out_npz)
    assert len(blob) == codec.TOTAL_BYTES

    df_bytes = bytearray(stock_df_ex.read_bytes())
    off = 16 + 8 + 0x3EC000
    clen, cva = struct.unpack_from("<II", df_bytes, off)
    assert clen == codec.TOTAL_BYTES and cva == 0x52960000
    df_bytes[off + 8 : off + 8 + clen] = blob
    out_df_ex.parent.mkdir(parents=True, exist_ok=True)
    out_df_ex.write_bytes(bytes(df_bytes))
    return hashlib.sha256(blob).hexdigest(), hashlib.sha256(bytes(df_bytes)).hexdigest()


def split_list(lst, val_frac=0.12):
    vn = max(1, int(len(lst) * val_frac))
    return lst[vn:], lst[:vn]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wider-root", type=Path, required=True)
    ap.add_argument("--pets-root", type=Path, required=True)
    ap.add_argument("--coco-parquet", type=Path, required=True)
    ap.add_argument("--init-npz", type=Path, required=True)
    ap.add_argument("--stock-df-ex", type=Path, required=True)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--out-df-ex", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(12)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    wf_samples = load_wider_face(args.wider_root, max_samples=2200, seed=args.seed)
    pet_samples = load_oxford_pets(args.pets_root, max_samples=1800, seed=args.seed)
    coco_persons, coco_negs = load_coco_parquet(args.coco_parquet, seed=args.seed)

    tr_wf, va_wf = split_list(wf_samples, 0.12)
    tr_pet, va_pet = split_list(pet_samples, 0.12)
    tr_cp, va_cp = split_list(coco_persons, 0.12)
    tr_neg, va_neg = split_list(coco_negs, 0.12)

    train_samples = tr_wf + tr_pet + tr_cp + tr_neg
    val_samples = va_wf + va_pet + va_cp + va_neg
    random.Random(args.seed).shuffle(train_samples)

    print(
        f"[SPLIT] train={len(train_samples)} (wider={len(tr_wf)}, pet={len(tr_pet)}, coco_p={len(tr_cp)}, neg={len(tr_neg)}) | "
        f"val={len(val_samples)} (wider={len(va_wf)}, pet={len(va_pet)}, coco_p={len(va_cp)}, neg={len(va_neg)})",
        flush=True,
    )

    train_loader = DataLoader(GR4MultiSourceDataset(train_samples, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(GR4MultiSourceDataset(val_samples, False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model, _ = build_pytorch_model()
    model.load_from_npz(args.init_npz)
    print(f"[INIT] Warm-started from {args.init_npz} | epochs={args.epochs} lr={args.lr}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for bi, (xb, yb, _tags) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            logits_q2 = model(xb * 255.0, quantize=True)
            loss = unidet_masked_loss(logits_q2 * 0.25, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            if bi % 40 == 0 or bi == len(train_loader):
                print(f"  [E{epoch:02d} {bi}/{len(train_loader)}] loss={tr_loss/bi:.4f} ({time.time()-t0:.1f}s)", flush=True)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        ch1_tp = ch1_fp = ch1_fn = 0
        wf_hit = wf_tot = pet_hit = pet_tot = cp_hit = cp_tot = neg_fp = neg_tot = 0
        with torch.no_grad():
            for xb, yb, tags in val_loader:
                logits_q2 = model(xb * 255.0, quantize=True)
                va_loss += float(unidet_masked_loss(logits_q2 * 0.25, yb).item())
                pred = logits_q2.argmax(dim=1)
                p_act = pred[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                y_act = yb[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                # Compute Ch1 IoU on strict head-supervised pixels (exclude state 4 upper-body ambiguous pixels)
                eval_m = y_act != 4
                ch1_tp += int(((p_act == 1) & (y_act == 1) & eval_m).sum())
                ch1_fp += int(((p_act == 1) & (y_act != 1) & eval_m).sum())
                ch1_fn += int(((p_act != 1) & (y_act == 1) & eval_m).sum())

                for i, tg in enumerate(tags):
                    n_p1 = int((p_act[i] == 1).sum())
                    n_fg = int(((p_act[i] == 1) | (p_act[i] == 2)).sum())
                    if tg == "wider":
                        wf_tot += 1
                        if n_p1 >= 4:
                            wf_hit += 1
                    elif tg == "pet":
                        pet_tot += 1
                        if n_p1 >= 4:
                            pet_hit += 1
                    elif tg == "coco_person":
                        cp_tot += 1
                        if n_fg >= 10:
                            cp_hit += 1
                    else:
                        neg_tot += 1
                        if n_p1 >= 6:
                            neg_fp += 1

        ch1_iou = ch1_tp / max(ch1_tp + ch1_fp + ch1_fn, 1)
        wf_r = wf_hit / max(wf_tot, 1)
        pet_r = pet_hit / max(pet_tot, 1)
        cp_r = cp_hit / max(cp_tot, 1)
        neg_fpr = neg_fp / max(neg_tot, 1)
        score = ch1_iou + 0.30 * wf_r + 0.25 * pet_r + 0.10 * cp_r - 0.30 * neg_fpr
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t0:4.1f}s) | "
            f"tr={tr_loss/len(train_loader):.4f} va={va_loss/len(val_loader):.4f} | "
            f"Ch1_IoU={ch1_iou*100:5.1f}% | wf_head={wf_r*100:5.1f}% pet_head={pet_r*100:5.1f}% "
            f"body={cp_r*100:5.1f}% neg_FP={neg_fpr*100:4.1f}% | lr={scheduler.get_last_lr()[0]:.5f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    blob_sha, df_sha = export_packed_npz_and_df_ex(model, args.out_npz, args.stock_df_ex, args.out_df_ex, args.init_npz)
    meta = {
        "epochs": args.epochs,
        "best_score": round(best_score, 4),
        "blob_sha256": blob_sha,
        "df_ex_sha256": df_sha,
        "q_shifts": DEFAULT_Q_SHIFTS,
        "weights": {"ch0": 1.0, "ch1": 3.2, "ch2": 1.8, "unidet_nonface": 1.0, "unidet_upper": 1.5},
    }
    args.out_npz.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {args.out_npz} & {args.out_df_ex} (df_ex sha256={df_sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
