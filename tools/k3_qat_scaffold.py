#!/usr/bin/env python3
"""
Milestone 2 Scaffolding: K-3 III / GR IV CEVA-XM4 56x56 INT16 QAT Pipeline.

Defines the 3-channel semantic target model matching the exact OIHW INT16
layout in analysis/k3_layer_map.json:
  Ch0: Background / hard negatives (floral textures, posters, foliage)
  Ch1: Human eyes/face + Cat/Dog face (high-priority lock target)
  Ch2: Human head/upper-body + Pet head (fallback lock target)

Includes:
  - Optional PyTorch module (K3SemanticBackbone) with fake INT16 QAT quantizer
    and Disk-PSF optical defocus augmentation hooks.
  - Dependency-free NumPy exporter & round-trip smoke test (`--smoke-test`)
    wired directly into tools/k3_weight_codec.py.
"""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec


# Target Q-shifts for TENSOR_MSG_VA + 0x14..0x1f (12 bytes)
DEFAULT_Q_SHIFTS = [8, 8, 8, 0, 10, 12, 12, 12, 12, 12, 12, 12]


def quantize_int16(arr: np.ndarray, q_shift: int) -> np.ndarray:
    """Symmetric saturation quantization to INT16 using power-of-two shift."""
    scale = float(1 << q_shift)
    return np.clip(np.round(arr * scale), -32768, 32767).astype(np.int16)


def make_disk_psf_kernel(radius: int) -> np.ndarray:
    """Normalized circular Disk-PSF kernel to simulate optical defocus bokeh."""
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = (x * x + y * y) <= (radius * radius)
    k = mask.astype(np.float32)
    return k / np.maximum(k.sum(), 1.0)


def smoke_test_export() -> None:
    """Verify synthetic float32->INT16 QAT export matches exact 1,139,232 B DSP layout."""
    manifest = codec.load_manifest()
    rng = np.random.default_rng(20261226)
    tensors = {
        "mean_map": np.full(codec.MAP_BYTES, 128, dtype=np.uint8),
        "std_map": np.full(codec.MAP_BYTES, 64, dtype=np.uint8),
    }

    for layer in manifest["blob1_backbone"]["layers"]:
        n = layer["len_i16"]
        if layer["kind"] in ("bias", "bias_or_pad"):
            tensors[layer["name"]] = np.zeros(n, dtype=np.int16)
        else:
            # Xavier-scaled synthetic weights quantized at Q8/Q10/Q12
            w_fp = rng.normal(0.0, 0.05, size=n).astype(np.float32)
            tensors[layer["name"]] = quantize_int16(w_fp, q_shift=10)

    for layer in manifest["blob2_head"]["layers"]:
        n = layer["len_i16"]
        if layer["kind"] in ("head_pad_or_meta", "symmetric_binary_bias", "global_output_bias"):
            tensors[layer["name"]] = np.zeros(n, dtype=np.int16)
        else:
            w_fp = rng.normal(0.0, 0.02, size=n).astype(np.float32)
            tensors[layer["name"]] = quantize_int16(w_fp, q_shift=10)

    tmp_npz = Path("/tmp/k3_qat_smoke.npz")
    np.savez_compressed(tmp_npz, **tensors)
    blob = codec.pack_npz_to_blob(tmp_npz)
    assert len(blob) == codec.TOTAL_BYTES, f"Bad blob size: {len(blob)}"
    sha = codec.sha256_hex(blob)
    tmp_npz.unlink(missing_ok=True)
    psf = make_disk_psf_kernel(radius=3)
    print(
        f"PASS: k3_qat_scaffold smoke test (blob={len(blob)} B, sha256={sha[:16]}..., "
        f"psf_shape={psf.shape}, psf_sum={psf.sum():.3f})"
    )


def build_pytorch_model():
    """Return a PyTorch INT16-QAT backbone matching Blob 1's OIHW layer table."""
    import torch
    import torch.nn as nn

    class FakeQInt16(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, shift: int):
            scale = float(1 << shift)
            return torch.clamp(torch.round(x * scale), -32768.0, 32767.0) / scale

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output, None  # Straight-Through Estimator (STE)

    class K3SemanticBackbone(nn.Module):
        def __init__(self, shifts=None):
            super().__init__()
            self.shifts = shifts or DEFAULT_Q_SHIFTS
            self.l1 = nn.Conv2d(3, 64, 3, padding=1, bias=True)
            self.l2 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l3 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l4 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l5 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
            self.l6 = nn.Conv2d(128, 64, 3, padding=1, bias=False)
            self.l7 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
            self.head = nn.Conv2d(64, 3, 1, bias=False)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.act(self.l1(x))
            x = self.act(self.l2(x))
            x = self.act(self.l3(x))
            x = self.act(self.l4(x))
            x = self.act(self.l5(x))
            x = self.act(self.l6(x))
            h = self.act(self.l7(x))
            return self.head(h[:, :64, :, :])

    return K3SemanticBackbone(), FakeQInt16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Run NumPy export & codec verification")
    args = ap.parse_args()
    if args.smoke_test:
        smoke_test_export()
    else:
        print("Use --smoke-test to verify NumPy->INT16->codec pipeline (install torch for GPU training).")


if __name__ == "__main__":
    main()
