#!/usr/bin/env python3
"""
Fast hardware-aligned v2 INT16 QAT trainer for Ricoh GR IV CEVA-XM4 (K-3 III 56x38 U-Net).
- Exact GR IV letterbox geometry: 56x38 active window at rows 9..46 (0..8 & 47..55 = black).
- Target classes: Ch0 = bg / hard-negatives, Ch1 = human head (front/profile/head-down) + cat/dog head, Ch2 = body.
- Augmentations: Backlit/silhouette gamma crush, Disk-PSF optical defocus, horizontal flip, exposure jitter.
- Warm-starts from stock K-3 III weights, exports NPZ + patched DF_EX.BIN.
"""
import argparse
import hashlib
import io
import json
import random
import struct
import sys
import time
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


def letterbox_image_and_mask(img: Image.Image, bboxes_xyxy, cats) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Fit image preserving aspect ratio into GR IV active 56x38 window (rows 9..46 of 56x56).
    Returns: (arr_u8 [56,56,3], mask_u8 [56,56], tag in {'pet','person','neg'})
    """
    ow, oh = img.size
    scale = min(GRID_W / max(ow, 1), LB_ACTIVE_H / max(oh, 1))
    nw = max(1, int(round(ow * scale)))
    nh = max(1, int(round(oh * scale)))
    ox = (GRID_W - nw) // 2
    oy = LB_ROW_MIN + (LB_ACTIVE_H - nh) // 2

    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
    canvas[oy : oy + nh, ox : ox + nw, :] = np.asarray(resized, dtype=np.uint8)

    mask = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    priority = []
    has_pet = False
    has_person = False

    for bb, c in zip(bboxes_xyxy, cats):
        if c not in (0, 15, 16):
            continue
        x1_o, y1_o, x2_o, y2_o = bb
        x1 = max(ox, min(ox + nw - 1, int(round(x1_o * scale)) + ox))
        y1 = max(oy, min(oy + nh - 1, int(round(y1_o * scale)) + oy))
        x2 = max(x1 + 1, min(ox + nw, int(round(x2_o * scale)) + ox))
        y2 = max(y1 + 1, min(oy + nh, int(round(y2_o * scale)) + oy))
        bw, bh = x2 - x1, y2 - y1
        if bw * bh < 18:
            continue  # skip tiny distant crowd specks
        if c in (15, 16):
            has_pet = True
            mask[y1:y2, x1:x2] = 2
            hy2 = y2 if bh <= 8 else max(y1 + 2, min(y2, y1 + int(round(bh * 0.55))))
            priority.append((x1, y1, x2, hy2))
        elif c == 0:
            has_person = True
            mask[y1:y2, x1:x2] = 2
            hy2 = max(y1 + 2, min(y2, y1 + int(round(bh * 0.36))))
            priority.append((x1, y1, x2, hy2))

    for x1, y1, x2, y2 in priority:
        mask[y1:y2, x1:x2] = 1

    # Ensure letterbox bars are strictly Ch0
    mask[:LB_ROW_MIN, :] = 0
    mask[LB_ROW_MIN + LB_ACTIVE_H :, :] = 0

    tag = "pet" if has_pet else ("person" if has_person else "neg")
    return canvas, mask, tag


def load_parquet_samples(parquet_path: Path, max_neg: int = 380, seed: int = 42):
    t0 = time.time()
    tbl = pq.read_table(parquet_path, columns=["image", "objects"])
    n_rows = tbl.num_rows
    imgs_col = tbl["image"].to_pylist()
    objs_col = tbl["objects"].to_pylist()

    rng = random.Random(seed)
    persons, pets, negs = [], [], []
    for i in range(n_rows):
        o = objs_col[i]
        cats = o["category"]
        bboxes = o["bbox"]
        raw = imgs_col[i]["bytes"]
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr, msk, tag = letterbox_image_and_mask(img, bboxes, cats)
        if tag == "pet":
            pets.append((arr, msk, tag))
        elif tag == "person":
            persons.append((arr, msk, tag))
        else:
            negs.append((arr, msk, tag))

    rng.shuffle(persons)
    rng.shuffle(pets)
    rng.shuffle(negs)
    negs = negs[:max_neg]

    def split_list(lst, val_frac=0.15):
        vn = max(1, int(len(lst) * val_frac))
        return lst[vn:], lst[:vn]

    tr_p, va_p = split_list(persons)
    tr_pet, va_pet = split_list(pets)
    tr_n, va_n = split_list(negs)

    # Oversample pets 3x in training so cats/dogs get strong signal
    train_samples = tr_p + tr_pet * 3 + tr_n
    val_samples = va_p + va_pet + va_n
    rng.shuffle(train_samples)

    print(
        f"[DATA] Loaded in {time.time()-t0:.1f}s | train={len(train_samples)} "
        f"(person={len(tr_p)}, pet={len(tr_pet)}x3, neg={len(tr_n)}) | "
        f"val={len(val_samples)} (person={len(va_p)}, pet={len(va_pet)}, neg={len(va_n)})",
        flush=True,
    )
    return train_samples, val_samples


class GR4LetterboxDataset(Dataset):
    def __init__(self, samples, is_train: bool, disk_psf_prob: float = 0.35, backlit_prob: float = 0.35):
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
            # Horizontal flip
            if random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                lbl = lbl[:, ::-1].copy()

            # Backlit / silhouette / low-light augmentation on active region
            if random.random() < self.backlit_prob:
                active = arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H]
                gamma = random.uniform(1.6, 2.7)
                active = np.power(np.clip(active, 1e-4, 1.0), gamma)
                # Sometimes brighten background slightly to simulate harsh backlight
                if random.random() < 0.5:
                    bg_m = (lbl[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] == 0)[..., None]
                    active = np.where(bg_m, np.clip(active * random.uniform(1.15, 1.5), 0.0, 1.0), active)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = active
            else:
                # Mild exposure jitter
                gain = random.uniform(0.75, 1.25)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = np.clip(
                    arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] * gain, 0.0, 1.0
                )

            # Disk-PSF optical defocus on active window only (keep letterbox bars pure black)
            if random.random() < self.disk_psf_prob:
                r = random.randint(1, 3)
                arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H] = apply_disk_psf(
                    arr[LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H], r
                )

        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), torch.from_numpy(lbl), tag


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

    # Patch Chunk 1 of stock DF_EX.BIN
    df_bytes = bytearray(stock_df_ex.read_bytes())
    off = 16 + 8 + 0x3EC000
    clen, cva = struct.unpack_from("<II", df_bytes, off)
    assert clen == codec.TOTAL_BYTES and cva == 0x52960000
    df_bytes[off + 8 : off + 8 + clen] = blob
    out_df_ex.parent.mkdir(parents=True, exist_ok=True)
    out_df_ex.write_bytes(bytes(df_bytes))
    return hashlib.sha256(blob).hexdigest(), hashlib.sha256(bytes(df_bytes)).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--init-npz", type=Path, required=True)
    ap.add_argument("--stock-df-ex", type=Path, required=True)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--out-df-ex", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(12)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_samples, val_samples = load_parquet_samples(args.parquet, max_neg=380, seed=args.seed)
    train_ds = GR4LetterboxDataset(train_samples, is_train=True)
    val_ds = GR4LetterboxDataset(val_samples, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model, _ = build_pytorch_model()
    model.load_from_npz(args.init_npz)
    print(f"[INIT] Warm-started from {args.init_npz} | epochs={args.epochs} lr={args.lr}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_weights = torch.tensor([1.0, 5.0, 2.5])

    best_score = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for bi, (xb, yb, _tags) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            logits_q2 = model(xb * 255.0, quantize=True)
            loss = F.cross_entropy(logits_q2 * 0.25, yb, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            if bi % 20 == 0 or bi == len(train_loader):
                print(f"  [E{epoch:02d} {bi}/{len(train_loader)}] loss={tr_loss/bi:.4f} ({time.time()-t0:.1f}s)", flush=True)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        ch1_tp = ch1_fp = ch1_fn = 0
        pet_hit = pet_tot = person_hit = person_tot = neg_fp = neg_tot = 0
        with torch.no_grad():
            for xb, yb, tags in val_loader:
                logits_q2 = model(xb * 255.0, quantize=True)
                va_loss += float(F.cross_entropy(logits_q2 * 0.25, yb, weight=class_weights).item())
                pred = logits_q2.argmax(dim=1)
                # Active window only
                p_act = pred[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                y_act = yb[:, LB_ROW_MIN : LB_ROW_MIN + LB_ACTIVE_H, :]
                ch1_tp += int(((p_act == 1) & (y_act == 1)).sum())
                ch1_fp += int(((p_act == 1) & (y_act != 1)).sum())
                ch1_fn += int(((p_act != 1) & (y_act == 1)).sum())
                for i, tg in enumerate(tags):
                    has_p1 = int((p_act[i] == 1).sum()) >= 3
                    if tg == "pet":
                        pet_tot += 1
                        if has_p1:
                            pet_hit += 1
                    elif tg == "person":
                        person_tot += 1
                        if has_p1:
                            person_hit += 1
                    else:
                        neg_tot += 1
                        if has_p1:
                            neg_fp += 1

        ch1_iou = ch1_tp / max(ch1_tp + ch1_fp + ch1_fn, 1)
        pet_r = pet_hit / max(pet_tot, 1)
        per_r = person_hit / max(person_tot, 1)
        neg_fpr = neg_fp / max(neg_tot, 1)
        score = ch1_iou + 0.25 * pet_r + 0.15 * per_r - 0.25 * neg_fpr
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t0:4.1f}s) | "
            f"tr={tr_loss/len(train_loader):.4f} va={va_loss/len(val_loader):.4f} | "
            f"Ch1_IoU={ch1_iou*100:5.1f}% | person={per_r*100:5.1f}% pet={pet_r*100:5.1f}% neg_FP={neg_fpr*100:4.1f}% | "
            f"lr={scheduler.get_last_lr()[0]:.5f}",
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
    }
    args.out_npz.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {args.out_npz} & {args.out_df_ex} (df_ex sha256={df_sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
