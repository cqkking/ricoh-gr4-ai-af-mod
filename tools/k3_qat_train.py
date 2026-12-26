#!/usr/bin/env python3
"""
Milestone 2: PyTorch INT16 QAT Training Script (Colab T4/L4/A100 or local GPU).

Trains a 3-channel 56x56 semantic detector matching the exact OIHW INT16 layout
of analysis/k3_layer_map.json and exports weights directly into DF_EX.BIN via
tools/k3_weight_codec.py:
  Ch0: Background / hard negatives (foliage, flowers, posters, textures)
  Ch1: Human face/eyes + Cat/Dog face (priority lock target)
  Ch2: Human head / upper body + Pet head (fallback target)

Usage (Colab / GPU):
  python3 tools/k3_qat_train.py --epochs 30 --batch-size 64 --out-npz output/k3_semantic_qat.npz
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec
from k3_qat_scaffold import DEFAULT_Q_SHIFTS, build_pytorch_model, quantize_int16


def train(args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, FakeQInt16 = build_pytorch_model()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Synthetic sanity dataset if no real dataset directory is supplied yet
    if args.data_dir is None:
        print("[INFO] No --data-dir provided; running quick synthetic QAT pipeline check...")
        rng = np.random.default_rng(42)
        n = 128
        x_np = rng.uniform(0, 1, (n, 3, 56, 56)).astype(np.float32)
        y_np = np.zeros((n, 56, 56), dtype=np.int64)
        for i in range(n):
            cy, cx = rng.integers(14, 42, size=2)
            y_np[i, cy - 4 : cy + 4, cx - 4 : cx + 4] = 1  # Ch1 face/pet-face spot
            x_np[i, :, cy - 4 : cy + 4, cx - 4 : cx + 4] += 0.35
        x_np = np.clip(x_np, 0.0, 1.0)
        ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np))
    else:
        raise NotImplementedError(
            "Plug in Oxford-IIIT Pet / WIDER FACE / hard-negative DataLoader here "
            "(each sample: RGB 56x56 tensor + 3-class int64 mask + Disk-PSF defocus aug)."
        )

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    # Class weights: penalize false positives on Ch0 background & boost Ch1/Ch2 recall
    class_weights = torch.tensor([1.0, 6.0, 3.0], device=device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # Mild random brightness/contrast jitter for low-light robustness
            xb = torch.clamp(xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1, 1, 1, device=device)), 0.0, 1.0)
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=class_weights)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()
        if epoch == 1 or epoch == args.epochs or epoch % 5 == 0:
            print(f"Epoch {epoch:03d}/{args.epochs} | loss={total_loss/len(loader):.4f} | lr={scheduler.get_last_lr()[0]:.6f}")

    # Export Blob 1 trained INT16 weights into a full k3_weight_codec .npz package
    manifest = codec.load_manifest()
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

    # Zero-init Blob 2 slots cleanly until Blob 2 head topology is also trained
    for layer in manifest["blob2_head"]["layers"]:
        tensors[layer["name"]] = np.zeros(layer["len_i16"], dtype=np.int16)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **tensors)
    blob = codec.pack_npz_to_blob(args.out_npz)
    assert len(blob) == codec.TOTAL_BYTES
    print(f"Exported {args.out_npz} -> verified packed blob {len(blob)} B (sha256={codec.sha256_hex(blob)[:16]}...)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-npz", type=Path, default=Path("/tmp/k3_semantic_qat.npz"))
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
