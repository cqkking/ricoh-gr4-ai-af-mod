#!/usr/bin/env python3
"""
Milestone 2: PyTorch INT16 QAT Training Script (Colab T4/L4/A100 or local GPU).

Trains a 3-channel 56x56 semantic detector matching the exact OIHW INT16 layout
of analysis/k3_layer_map.json and exports weights directly into DF_EX.BIN via
tools/k3_weight_codec.py:
  Ch0: Background / hard negatives (foliage, flowers, posters, textures)
  Ch1: Human face/eyes + Cat/Dog face (priority lock target)
  Ch2: Human head / upper body + Pet head (fallback target)

Supported --data-mode values:
  - synthetic : Instant 56x56 sanity check (no download)
  - folder    : Local directory with images/ and masks/ (56x56 or resizable PNG masks values 0/1/2)
  - coco_hf   : Streaming/subset download of detection-datasets/coco via Hugging Face datasets
                (maps person/cat/dog/bird/car boxes cleanly into Ch0/Ch1/Ch2 56x56 masks)

Usage (Colab / GPU):
  python3 tools/k3_qat_train.py --data-mode coco_hf --max-train 3000 --epochs 30 --batch-size 64 --out-npz output/k3_semantic_qat.npz
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec
from k3_qat_scaffold import DEFAULT_Q_SHIFTS, build_pytorch_model, make_disk_psf_kernel, quantize_int16

COCO_ID_TO_AF = {
    # 0=person (head/upper region -> Ch1, torso -> Ch2)
    "person": "person",
    # 1=pet (head/upper region -> Ch1, body -> Ch2)
    "cat": "pet",
    "dog": "pet",
    "bird": "pet",
    "horse": "pet",
    "sheep": "pet",
    "cow": "pet",
    # 2=salient fallback object -> Ch2
    "car": "object",
    "bicycle": "object",
    "motorcycle": "object",
    "backpack": "object",
}


def apply_disk_psf(img_hwc: np.ndarray, radius: int) -> np.ndarray:
    """Apply circular Disk-PSF optical defocus blur (float32 HWC in [0, 1])."""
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


def boxes_to_af_mask(boxes_xywh, labels, orig_w: int, orig_h: int, size: int = 56) -> np.ndarray:
    """Rasterize bounding boxes into a 56x56 3-class AF semantic mask (0=bg, 1=priority head/face, 2=body/obj)."""
    mask = np.zeros((size, size), dtype=np.int64)
    sx = size / max(float(orig_w), 1.0)
    sy = size / max(float(orig_h), 1.0)
    # Paint Ch2 first, then overwrite priority Ch1 head/face regions
    priority = []
    for (bx, by, bw, bh), kind in zip(boxes_xywh, labels):
        x1 = max(0, min(size - 1, int(round(bx * sx))))
        y1 = max(0, min(size - 1, int(round(by * sy))))
        x2 = max(x1 + 1, min(size, int(round((bx + bw) * sx))))
        y2 = max(y1 + 1, min(size, int(round((by + bh) * sy))))
        mask[y1:y2, x1:x2] = 2
        if kind in ("person", "pet"):
            # Upper ~38% of person/pet box as priority head/face lock target
            hy2 = max(y1 + 1, min(y2, y1 + max(1, int(round((y2 - y1) * 0.38)))))
            priority.append((x1, y1, x2, hy2))
    for x1, y1, x2, y2 in priority:
        mask[y1:y2, x1:x2] = 1
    return mask


def _build_dataset(args):
    import torch
    from torch.utils.data import Dataset, TensorDataset

    size = 56
    if args.data_mode == "synthetic":
        print("[INFO] Using synthetic 56x56 dataset for quick QAT pipeline verification...")
        rng = np.random.default_rng(args.seed)
        n = max(64, args.max_train)
        x_np = rng.uniform(0, 1, (n, 3, size, size)).astype(np.float32)
        y_np = np.zeros((n, size, size), dtype=np.int64)
        for i in range(n):
            cy, cx = rng.integers(14, 42, size=2)
            y_np[i, cy - 6 : cy + 6, cx - 6 : cx + 6] = 2
            y_np[i, cy - 4 : cy + 2, cx - 4 : cx + 4] = 1
            x_np[i, :, cy - 6 : cy + 6, cx - 6 : cx + 6] = np.clip(
                x_np[i, :, cy - 6 : cy + 6, cx - 6 : cx + 6] + 0.35, 0.0, 1.0
            )
        ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np))
        val_n = max(16, n // 5)
        return torch.utils.data.Subset(ds, range(n - val_n)), torch.utils.data.Subset(ds, range(n - val_n, n))

    from PIL import Image

    class FolderAFDataset(Dataset):
        def __init__(self, root: Path, is_train: bool):
            self.img_dir = root / "images"
            self.msk_dir = root / "masks"
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            self.files = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in exts)
            self.is_train = is_train

        def __len__(self):
            return len(self.files)

        def __getitem__(self, idx):
            p = self.files[idx]
            img = Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR)
            mpath = self.msk_dir / f"{p.stem}.png"
            msk = Image.open(mpath).resize((size, size), Image.NEAREST)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            lbl = np.clip(np.asarray(msk, dtype=np.int64), 0, 2)
            if self.is_train and random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                lbl = lbl[:, ::-1].copy()
            if self.is_train and random.random() < args.disk_psf_prob:
                arr = apply_disk_psf(arr, random.randint(1, args.disk_psf_max_r))
            return torch.from_numpy(arr.transpose(2, 0, 1).copy()), torch.from_numpy(lbl)

    if args.data_mode == "folder":
        if args.data_dir is None:
            raise ValueError("--data-dir is required when --data-mode=folder")
        full = FolderAFDataset(args.data_dir, is_train=True)
        n = len(full)
        val_n = max(1, int(n * 0.15))
        return torch.utils.data.Subset(full, range(n - val_n)), torch.utils.data.Subset(full, range(n - val_n, n))

    # coco_hf mode
    from datasets import load_dataset

    class HFCocoAFDataset(Dataset):
        def __init__(self, split_name: str, max_items: int, is_train: bool):
            self.is_train = is_train
            self.samples = []
            print(f"[INFO] Streaming detection-datasets/coco split={split_name} (target {max_items} AF frames)...", flush=True)
            ds = load_dataset("detection-datasets/coco", split=split_name, streaming=True)
            names = None
            if ds.features and "objects" in ds.features:
                obj_feat = ds.features["objects"]
                cat_feat = None
                if isinstance(obj_feat, dict) and "category" in obj_feat:
                    cat_feat = obj_feat["category"]
                elif hasattr(obj_feat, "feature") and isinstance(obj_feat.feature, dict):
                    cat_feat = obj_feat.feature.get("category")
                if cat_feat is not None:
                    if hasattr(cat_feat, "feature") and hasattr(cat_feat.feature, "names"):
                        names = cat_feat.feature.names
                    elif hasattr(cat_feat, "names"):
                        names = cat_feat.names
            # Fallback 0-indexed COCO-80 class IDs (detection-datasets/coco standard)
            coco80_fallback = {
                0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
                14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
                24: "backpack",
            }
            print(f"[INFO] Category names resolved: {len(names) if names else 0} (fallback_map={'off' if names else 'on'})", flush=True)
            seen = 0
            for row in ds:
                seen += 1
                objs = row.get("objects", {})
                bboxes = objs.get("bbox", [])
                cats = objs.get("category", [])
                kb, kl = [], []
                for bb, c in zip(bboxes, cats):
                    if isinstance(c, int):
                        if names and 0 <= c < len(names):
                            cname = names[c].lower()
                        else:
                            cname = coco80_fallback.get(c, "")
                    else:
                        cname = str(c).lower()
                    kind = COCO_ID_TO_AF.get(cname)
                    if kind is not None:
                        kb.append(bb)
                        kl.append(kind)
                if kb:
                    img = row["image"].convert("RGB")
                    ow, oh = img.size
                    lbl = boxes_to_af_mask(kb, kl, ow, oh, size=size)
                    arr = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)
                    self.samples.append((arr, lbl.astype(np.uint8)))
                    if len(self.samples) % 250 == 0 or len(self.samples) == 1:
                        print(f"  [{split_name}] collected {len(self.samples)}/{max_items} (scanned {seen})", flush=True)
                elif seen % 500 == 0:
                    print(f"  [{split_name}] scanned {seen}, kept {len(self.samples)}...", flush=True)
                if len(self.samples) >= max_items:
                    break
            print(f"[INFO] Kept {len(self.samples)} {split_name} frames (scanned {seen}).", flush=True)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            arr_u8, lbl_u8 = self.samples[idx]
            arr = arr_u8.astype(np.float32) / 255.0
            lbl = lbl_u8.astype(np.int64)
            if self.is_train and random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                lbl = lbl[:, ::-1].copy()
            if self.is_train and random.random() < args.disk_psf_prob:
                arr = apply_disk_psf(arr, random.randint(1, args.disk_psf_max_r))
            return torch.from_numpy(arr.transpose(2, 0, 1).copy()), torch.from_numpy(lbl)

    train_ds = HFCocoAFDataset("train", args.max_train, is_train=True)
    val_ds = HFCocoAFDataset("val", args.max_val, is_train=False)
    return train_ds, val_ds


def export_packed_npz(model, out_npz: Path, manifest: dict) -> tuple[bytes, str]:
    tensors = {
        "mean_map": np.full(codec.MAP_BYTES, 128, dtype=np.uint8),
        "std_map": np.full(codec.MAP_BYTES, 64, dtype=np.uint8),
    }

    def copy_conv(layer_name: str, w_tensor, shift: int = 10):
        w = w_tensor.detach().cpu().numpy().reshape(-1)
        tensors[layer_name] = quantize_int16(w, q_shift=shift)

    def copy_bias(layer_name: str, b_tensor, target_len: int, shift: int = 8):
        out = np.zeros(target_len, dtype=np.int16)
        if b_tensor is not None:
            b = quantize_int16(b_tensor.detach().cpu().numpy().reshape(-1), q_shift=shift)
            out[: min(len(b), target_len)] = b[: min(len(b), target_len)]
        tensors[layer_name] = out

    copy_conv("B1_L1_w_3x64_k3", model.l1.weight, shift=8)
    copy_bias("B1_L1_b_64", model.l1.bias, 64, shift=8)
    copy_conv("B1_L2_w_64x64_k3", model.l2.weight, shift=10)
    copy_bias("B1_L2_b_64", model.l2.bias, 64, shift=8)
    copy_conv("B1_L3_w_64x64_k3", model.l3.weight, shift=10)
    copy_bias("B1_L3_b_64", model.l3.bias, 64, shift=8)
    copy_conv("B1_L4_w_64x64_k3", model.l4.weight, shift=10)
    copy_bias("B1_L4_b_64", model.l4.bias, 64, shift=8)
    copy_conv("B1_L5_w_64x128_k3", model.l5.weight, shift=12)
    tensors["B1_L5_b_64_pad"] = np.zeros(64, dtype=np.int16)
    copy_conv("B1_L6_w_128x64_k3", model.l6.weight, shift=12)
    tensors["B1_L6_b_64_pad"] = np.zeros(64, dtype=np.int16)
    copy_conv("B1_L7_w_64x128_k3", model.l7.weight, shift=12)
    tensors["B1_L7_b_64_pad"] = np.zeros(64, dtype=np.int16)
    copy_conv("B1_L8_w_64x3_k1", model.head.weight, shift=12)
    tensors["B1_L8_pad_64"] = np.zeros(64, dtype=np.int16)

    for layer in manifest["blob2_head"]["layers"]:
        tensors[layer["name"]] = np.zeros(layer["len_i16"], dtype=np.int16)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **tensors)
    blob = codec.pack_npz_to_blob(out_npz)
    assert len(blob) == codec.TOTAL_BYTES, f"Bad blob size: {len(blob)} != {codec.TOTAL_BYTES}"
    sha = codec.sha256_hex(blob)
    return blob, sha


def train(args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | data_mode={args.data_mode} | q_shifts={DEFAULT_Q_SHIFTS}")

    train_ds, val_ds = _build_dataset(args)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model, _ = build_pytorch_model()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_weights = torch.tensor([1.0, 6.0, 3.0], device=device)

    best_recall = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Mild brightness/exposure jitter for low-light robustness
            gain = 0.8 + 0.4 * torch.rand(xb.size(0), 1, 1, 1, device=device)
            xb = torch.clamp(xb * gain, 0.0, 1.0)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        model.eval()
        val_loss = 0.0
        fg_correct = 0
        fg_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += float(F.cross_entropy(logits, yb, weight=class_weights).item())
                pred = logits.argmax(dim=1)
                mask = yb > 0
                fg_correct += int((pred[mask] == yb[mask]).sum().item())
                fg_total += int(mask.sum().item())
        fg_recall = fg_correct / max(fg_total, 1)
        if fg_recall >= best_recall:
            best_recall = fg_recall
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
                f"Epoch {epoch:03d}/{args.epochs} | train={total_loss/max(len(train_loader),1):.4f} "
                f"val={val_loss/max(len(val_loader),1):.4f} | fg_acc={fg_recall*100:5.1f}% | lr={scheduler.get_last_lr()[0]:.6f}", flush=True
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    manifest = codec.load_manifest()
    blob, sha = export_packed_npz(model, args.out_npz, manifest)
    meta = {
        "data_mode": args.data_mode,
        "epochs": args.epochs,
        "best_fg_acc": round(best_recall, 4),
        "blob_bytes": len(blob),
        "blob_sha256": sha,
        "npz_sha256": hashlib.sha256(args.out_npz.read_bytes()).hexdigest(),
        "q_shifts": DEFAULT_Q_SHIFTS,
    }
    meta_path = args.out_npz.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {args.out_npz} -> verified packed blob {len(blob):,} B (sha256={sha[:16]}...)")
    print(f"Manifest saved: {meta_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-mode", choices=["synthetic", "folder", "coco_hf"], default="synthetic")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--max-train", type=int, default=2500)
    ap.add_argument("--max-val", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--disk-psf-prob", type=float, default=0.35)
    ap.add_argument("--disk-psf-max-r", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-npz", type=Path, default=Path("output/k3_semantic_qat.npz"))
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
