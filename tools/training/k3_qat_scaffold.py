#!/usr/bin/env python3
"""
Milestone 2 Hardware-Aligned Scaffolding: K-3 III / GR IV CEVA-XM4 56x56 INT16 QAT.

Implements the exact 3-stage U-Net architecture reverse-engineered and verified
against real GR IV CEVA-XM4 silicon GRDSPDMP v2 heatmaps (median r=0.86, top-5
r=0.91..0.94, MAE=0.021, median centroid error=0.85 px across 13 landscape &
portrait captures):

  Input: uint8 RGB (3, 56, 56) minus mean_map (3, 56, 56) -> [-255, +255]
  Encoder:
    L1: Conv3x3(3 -> 64, pad=1),   >> 10, + b1, ReLU -> s1 (64, 56, 56)
    D1: CEVA_CV_scaleDownLinBy2 (2x2 box average)    ->    (64, 28, 28)
    L2: Conv3x3(64 -> 64, pad=1),  >> 12, + b2, ReLU -> s2 (64, 28, 28)
    D2: CEVA_CV_scaleDownLinBy2 (2x2 box average)    ->    (64, 14, 14)
    L3: Conv3x3(64 -> 64, pad=1),  >> 12, + b3, ReLU -> s3 (64, 14, 14)
    D3: CEVA_CV_scaleDownLinBy2 (2x2 box average)    ->    (64,  7,  7)
    L4: Conv3x3(64 -> 64, pad=1),  >> 12, + b4, ReLU -> s4 (64,  7,  7)
  Decoder (concat order = cat([skip, up])):
    U1: CEVA_CV_scaleUpLinBy2 (dst[2i]=src[i], dst[2i+1]=(src[i]+src[i+1]+1)>>1)
    L5: Conv3x3(128 -> 64, pad=1), >> 12, + b5, ReLU -> d5 (64, 14, 14)
    U2: CEVA_CV_scaleUpLinBy2
    L6: Conv3x3(128 -> 64, pad=1), >> 12, + b6, ReLU -> d6 (64, 28, 28)
    U3: CEVA_CV_scaleUpLinBy2
    L7: Conv3x3(128 -> 64, pad=1), >> 12, + b7, ReLU -> d7 (64, 56, 56)
    L8: Conv1x1(64 -> 3),          >> 12, + b8[:3]   -> logits (3, 56, 56) in Q2 (1.0 == 4)

Note on TENSOR_IN_VA stride-64 alignment:
  06_DSP.bin reads cols 4..59 inside the 56x64 stride-64 input buffer (4 px left
  border + 56 px active + 4 px right border).
"""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec


# Exact TENSOR_MSG_VA + 0x14..0x1f (12 bytes):
#   bytes 0..3:  [8, 8, 8, 0]       -> Blob 2 (head classifier)
#   bytes 4..11: [10, 12, 12, ...]  -> Blob 1 (8-layer U-Net L1..L8)
DEFAULT_Q_SHIFTS = [8, 8, 8, 0, 10, 12, 12, 12, 12, 12, 12, 12]
BLOB1_Q_SHIFTS = [10, 12, 12, 12, 12, 12, 12, 12]

# Exact Blob 1 layer order in analysis/k3_layer_map.json (all convs OIHW row-major)
BLOB1_LAYER_SPECS = [
    ("l1", "B1_L1_w_3x64_k3",    "B1_L1_b_64",     (64,   3, 3, 3), 64, 10),
    ("l2", "B1_L2_w_64x64_k3",   "B1_L2_b_64",     (64,  64, 3, 3), 64, 12),
    ("l3", "B1_L3_w_64x64_k3",   "B1_L3_b_64",     (64,  64, 3, 3), 64, 12),
    ("l4", "B1_L4_w_64x64_k3",   "B1_L4_b_64",     (64,  64, 3, 3), 64, 12),
    ("l5", "B1_L5_w_64x128_k3",  "B1_L5_b_64_pad", (64, 128, 3, 3), 64, 12),
    ("l6", "B1_L6_w_128x64_k3",  "B1_L6_b_64_pad", (64, 128, 3, 3), 64, 12),
    ("l7", "B1_L7_w_64x128_k3",  "B1_L7_b_64_pad", (64, 128, 3, 3), 64, 12),
    ("head", "B1_L8_w_64x3_k1",  "B1_L8_pad_64",   ( 3,  64, 1, 1), 64, 12),
]

# Stock K-3 III per-channel mean RGB (fallback when mean_map is not loaded from K-3 III)
DEFAULT_MEAN_RGB = (121, 115, 102)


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
            w_fp = rng.normal(0.0, 0.05, size=n).astype(np.float32)
            tensors[layer["name"]] = quantize_int16(w_fp, q_shift=12)

    for layer in manifest["blob2_head"]["layers"]:
        n = layer["len_i16"]
        if layer["kind"] in ("head_pad_or_meta", "symmetric_binary_bias", "global_output_bias"):
            tensors[layer["name"]] = np.zeros(n, dtype=np.int16)
        else:
            w_fp = rng.normal(0.0, 0.02, size=n).astype(np.float32)
            tensors[layer["name"]] = quantize_int16(w_fp, q_shift=8)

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
    """Return hardware-aligned K3SemanticBackbone (3-stage U-Net) and STE quantizer."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RoundSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.floor(x + 0.5)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    class FakeQInt16(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, shift: int):
            scale = float(1 << shift)
            return torch.clamp(torch.round(x * scale), -32768.0, 32767.0) / scale

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output, None

    def round_ste(x):
        return RoundSTE.apply(x)

    def ceva_scale_down_lin_by2(x, quantize: bool = True):
        y = F.avg_pool2d(x, kernel_size=2, stride=2)
        return round_ste(y) if quantize else y

    def ceva_scale_up_lin_by2(x, quantize: bool = True):
        """Exact CEVA_CV_scaleUpLinBy2: dst[2i]=src[i], dst[2i+1]=(src[i]+src[i+1]+1)>>1."""
        B, C, H, W = x.shape
        xp = F.pad(x, (0, 1, 0, 0), mode="replicate")
        mid_w = (xp[:, :, :, :-1] + xp[:, :, :, 1:]) * 0.5
        if quantize:
            mid_w = round_ste(mid_w)
        out_w = torch.stack([x, mid_w], dim=-1).reshape(B, C, H, W * 2)

        yp = F.pad(out_w, (0, 0, 0, 1), mode="replicate")
        mid_h = (yp[:, :, :-1, :] + yp[:, :, 1:, :]) * 0.5
        if quantize:
            mid_h = round_ste(mid_h)
        out = torch.stack([out_w, mid_h], dim=-2).reshape(B, C, H * 2, W * 2)
        return out

    class K3SemanticBackbone(nn.Module):
        """
        Hardware-faithful 3-stage U-Net matching K-3 III 06_DSP.bin Blob 1.

        Parameter convention (matches hardware directly):
          - weight: float32 representing W_int16 / 2^q_shift (so conv(x, W) has
            exact hardware activation scale; export multiplies by 2^q_shift).
          - bias:   float32 representing post-shift int16 bias directly (export
            rounds to int16 with shift=0).
          - mean_map buffer: float32 (1, 3, 56, 56) in [0..255].
          - Input x: float32 RGB in [0..255] (shape B, 3, 56, 56).
          - Output logits: float32 in Q2 hardware units (1.0 == 4), so pass
            `logits * 0.25` to F.cross_entropy() during training.
        """
        def __init__(self, shifts=None):
            super().__init__()
            self.shifts = list(shifts or DEFAULT_Q_SHIFTS)
            self.blob1_shifts = list(self.shifts[4:12])
            self.l1 = nn.Conv2d(3, 64, 3, padding=1, bias=True)
            self.l2 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l3 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l4 = nn.Conv2d(64, 64, 3, padding=1, bias=True)
            self.l5 = nn.Conv2d(128, 64, 3, padding=1, bias=True)
            self.l6 = nn.Conv2d(128, 64, 3, padding=1, bias=True)
            self.l7 = nn.Conv2d(128, 64, 3, padding=1, bias=True)
            self.head = nn.Conv2d(64, 3, 1, padding=0, bias=True)

            mean = torch.zeros(1, 3, 56, 56, dtype=torch.float32)
            for c, val in enumerate(DEFAULT_MEAN_RGB):
                mean[0, c, :, :] = float(val)
            self.register_buffer("mean_map", mean)

        def _conv_q(self, x, layer: nn.Conv2d, q_shift: int, relu: bool, quantize: bool):
            if quantize:
                wq = FakeQInt16.apply(layer.weight, q_shift)
                bq = FakeQInt16.apply(layer.bias, 0)
                # Integer MAC right-shift with round-to-nearest + post-shift int16 bias
                y = F.conv2d(x, wq, None, stride=1, padding=layer.padding)
                y = round_ste(y) + bq.view(1, -1, 1, 1)
                if relu:
                    y = F.relu(y)
                y = torch.clamp(y, -32768.0, 32767.0)
                return y
            y = layer(x)
            return F.relu(y) if relu else y

        def forward(self, x_u8, quantize: bool = True):
            """
            Forward pass.
            x_u8: (B, 3, 56, 56) float32 in [0..255] (auto-scaled if max <= 1.5).
            Returns raw hardware Q2 logits (B, 3, 56, 56); multiply by 0.25 for softmax/CE.
            """
            if x_u8.numel() > 0 and x_u8.detach().max().item() <= 1.5:
                x_u8 = x_u8 * 255.0
            x = x_u8 - self.mean_map

            sh = self.blob1_shifts
            s1 = self._conv_q(x, self.l1, sh[0], relu=True, quantize=quantize)
            s2 = self._conv_q(ceva_scale_down_lin_by2(s1, quantize), self.l2, sh[1], relu=True, quantize=quantize)
            s3 = self._conv_q(ceva_scale_down_lin_by2(s2, quantize), self.l3, sh[2], relu=True, quantize=quantize)
            s4 = self._conv_q(ceva_scale_down_lin_by2(s3, quantize), self.l4, sh[3], relu=True, quantize=quantize)

            d5 = self._conv_q(
                torch.cat([s3, ceva_scale_up_lin_by2(s4, quantize)], dim=1),
                self.l5, sh[4], relu=True, quantize=quantize,
            )
            d6 = self._conv_q(
                torch.cat([s2, ceva_scale_up_lin_by2(d5, quantize)], dim=1),
                self.l6, sh[5], relu=True, quantize=quantize,
            )
            d7 = self._conv_q(
                torch.cat([s1, ceva_scale_up_lin_by2(d6, quantize)], dim=1),
                self.l7, sh[6], relu=True, quantize=quantize,
            )
            logits = self._conv_q(d7, self.head, sh[7], relu=False, quantize=quantize)
            return logits

        @torch.no_grad()
        def load_from_blob1_bytes(self, blob1: bytes) -> None:
            """Load stock K-3 III Blob 1 (677,824 B) directly into this PyTorch model."""
            if len(blob1) < codec.HEAD_OFFSET:
                raise ValueError(f"Expected >= {codec.HEAD_OFFSET} bytes, got {len(blob1)}")
            mm = np.frombuffer(blob1[:codec.MAP_BYTES], dtype=np.uint8).reshape(1, 3, 56, 56).astype(np.float32)
            self.mean_map.copy_(torch.from_numpy(mm.copy()))
            w_i16 = np.frombuffer(blob1[codec.MAP_BYTES:codec.HEAD_OFFSET], dtype=np.int16).astype(np.float32)
            off = 0
            for attr, _wname, _bname, shape, b_len, q_sh in BLOB1_LAYER_SPECS:
                n = int(np.prod(shape))
                w_arr = w_i16[off : off + n].reshape(shape).copy() / float(1 << q_sh)
                off += n
                b_arr = w_i16[off : off + b_len].copy()
                off += b_len
                layer = getattr(self, attr)
                layer.weight.copy_(torch.from_numpy(w_arr))
                layer.bias.copy_(torch.from_numpy(b_arr[: layer.bias.numel()]))
            assert off == len(w_i16), f"Blob1 offset mismatch: {off} != {len(w_i16)}"

        @torch.no_grad()
        def load_from_npz(self, npz_path: Path) -> None:
            """Load Blob 1 weights & mean_map from an unpacked k3_weight_codec .npz."""
            data = np.load(npz_path)
            mm = np.asarray(data["mean_map"], dtype=np.uint8).reshape(1, 3, 56, 56).astype(np.float32)
            self.mean_map.copy_(torch.from_numpy(mm.copy()))
            for attr, wname, bname, shape, _b_len, q_sh in BLOB1_LAYER_SPECS:
                w_arr = np.asarray(data[wname], dtype=np.int16).astype(np.float32).reshape(shape) / float(1 << q_sh)
                b_arr = np.asarray(data[bname], dtype=np.int16).astype(np.float32).reshape(-1)
                layer = getattr(self, attr)
                layer.weight.copy_(torch.from_numpy(w_arr))
                layer.bias.copy_(torch.from_numpy(b_arr[: layer.bias.numel()]))

    return K3SemanticBackbone(), FakeQInt16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Run NumPy export & codec verification")
    args = ap.parse_args()
    if args.smoke_test:
        smoke_test_export()
    else:
        print("Use --smoke-test to verify NumPy->INT16->codec pipeline.")


if __name__ == "__main__":
    main()
