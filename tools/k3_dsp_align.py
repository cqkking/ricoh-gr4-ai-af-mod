#!/usr/bin/env python3
"""
Golden-benchmark hardware alignment verifier for K-3 III 06_DSP.bin Blob 1 U-Net.

Loads stock K-3 III Blob 1 weights from 05_RTOS.bin directly into
`k3_qat_scaffold.build_pytorch_model()` (the exact PyTorch QAT model used for
retraining) and compares its fixed-point forward pass against real GR IV
CEVA-XM4 silicon `GRDSPDMP` v2 heatmaps embedded in real camera JPEGs.
"""
import argparse
import glob
import os
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k3_weight_codec as codec
from k3_qat_scaffold import build_pytorch_model

EXP_LUT = np.array([255, 199, 155, 121, 94, 73, 57, 44, 35, 27, 21, 16, 13, 10, 8, 6], dtype=np.float32)

DEFAULT_BENCHMARK_FRAMES = [
    "R0000167.JPG", "R0000170.JPG", "R0000178.JPG", "R0000179.JPG",
    "R0000181.JPG", "R0000197.JPG", "R0000200.JPG", "R0000202.JPG",
    "R0000188.JPG", "R0000189.JPG", "R0000190.JPG", "R0000196.JPG", "R0000199.JPG",
]


def parse_grdspdump(path: str):
    raw = Path(path).read_bytes()
    idx = raw.rfind(b"GRDSPDMP")
    if idx < 0:
        raise ValueError(f"No GRDSPDMP trailer in {path}")
    d = raw[idx:]
    ver_orient = struct.unpack_from("<I", d, 8)[0]
    orient = (ver_orient >> 16) & 0xFF
    hm = np.frombuffer(d[32 : 32 + 56 * 38 * 2], dtype=np.uint8).reshape(38, 56, 2)
    rgb28 = np.frombuffer(d[32 + 56 * 38 * 2 : 32 + 56 * 38 * 2 + 28 * 19 * 3], dtype=np.uint8).reshape(19, 28, 3)
    return orient, hm, rgb28


def resample_exact_96x64_to_56x38(jpg96: np.ndarray) -> np.ndarray:
    """Bit-exact replica of dsp_subject_net.c prepare_tensor_and_luma_var()."""
    out = np.zeros((38, 56, 3), dtype=np.float32)
    for ar in range(38):
        y0 = min(63, ((2 * ar) * 64 * 108) >> 13)
        y1 = min(63, ((2 * ar + 1) * 64 * 108) >> 13)
        for sc in range(56):
            x0 = min(95, ((2 * sc) * 96 * 73) >> 13)
            x1 = min(95, ((2 * sc + 1) * 96 * 73) >> 13)
            out[ar, sc] = (
                2
                + jpg96[y0, x0].astype(np.int32)
                + jpg96[y0, x1].astype(np.int32)
                + jpg96[y1, x0].astype(np.int32)
                + jpg96[y1, x1].astype(np.int32)
            ) >> 2
    return out


def decode_jpg_96x64(path: str) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-noautorotate", "-i", path,
        "-vf", "scale=96:64:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return np.frombuffer(subprocess.check_output(cmd), dtype=np.uint8).reshape(64, 96, 3)


def hw_softmax_p1(logits: np.ndarray) -> np.ndarray:
    """Exact dsp_subject_net.c softmax_other(v1, v0, v2) -> p1 = 255 / (255 + o1)."""
    v0, v1, v2 = logits[:, 0], logits[:, 1], logits[:, 2]
    da = (v1 - v0).astype(np.int32)
    db = (v1 - v2).astype(np.int32)
    ea = np.where(da < 0, 512.0, np.where(da >= 16, 0.0, EXP_LUT[np.clip(da, 0, 15)]))
    eb = np.where(db < 0, 512.0, np.where(db >= 16, 0.0, EXP_LUT[np.clip(db, 0, 15)]))
    o1 = np.where((da < 0) | (db < 0), 512.0, ea + eb)
    return 255.0 / (255.0 + np.where(o1 >= 255.0, 512.0, o1))


def main() -> None:
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser(description="Verify PyTorch K3SemanticBackbone against real GRDSPDMP silicon dumps")
    ap.add_argument("--rtos", type=Path, default=codec.DEFAULT_K3_RTOS)
    ap.add_argument("--assets-dir", type=Path, default=Path("/home/syz/dev/gr4-workspace/test_assets"))
    ap.add_argument("--col-off", type=int, default=4, help="06_DSP.bin stride-64 left border offset (default: 4)")
    ap.add_argument("--no-rgb28-guide", action="store_true", help="Disable smooth bilinear rgb28 LiveView exposure guide")
    args = ap.parse_args()

    torch.set_num_threads(4)
    rtos = args.rtos.read_bytes()
    blob1 = rtos[codec.W_START_VA - codec.K3_RTOS_BASE : codec.W_START_VA - codec.K3_RTOS_BASE + codec.HEAD_OFFSET]

    model, _ = build_pytorch_model()
    model.load_from_blob1_bytes(blob1)
    model.eval()

    all_jpgs = glob.glob(str(args.assets_dir / "**" / "*.JPG"), recursive=True)
    jpg_map = {os.path.basename(p): p for p in all_jpgs}

    xs, gts, masks, names, orients = [], [], [], [], []
    for name in DEFAULT_BENCHMARK_FRAMES:
        if name not in jpg_map:
            continue
        p = jpg_map[name]
        orient, hm, rgb28 = parse_grdspdump(p)
        jpg96 = decode_jpg_96x64(p)
        jpg56 = resample_exact_96x64_to_56x38(jpg96)
        if not args.no_rgb28_guide:
            jpg28 = jpg56.reshape(19, 2, 28, 2, 3).mean(axis=(1, 3))
            diff28 = torch.from_numpy((rgb28.astype(np.float32) - jpg28).transpose(2, 0, 1)[None])
            diff56 = F.interpolate(diff28, size=(38, 56), mode="bilinear", align_corners=False)[0].numpy().transpose(1, 2, 0)
            jpg56 = np.clip(jpg56 + diff56, 0.0, 255.0)

        o1 = hm[:, :, 0].astype(np.float32)
        p1_s = 255.0 / (255.0 + np.where(o1 >= 255.0, 512.0, o1))

        buf64 = np.zeros((3, 56, 64), dtype=np.float32)
        gt56 = np.zeros((56, 56), dtype=np.float32)
        m56 = np.zeros((56, 56), dtype=bool)
        if orient == 0:
            buf64[:, 9:47, :56] = jpg56.transpose(2, 0, 1)
            gt56[9:47, :] = p1_s
            m56[9:47, :] = True
        elif orient == 1:
            for ar in range(38):
                sr = 9 + ar
                for sc in range(56):
                    buf64[:, 55 - sc, sr] = jpg56[ar, sc]
                    gt56[55 - sc, sr] = p1_s[ar, sc]
                    m56[55 - sc, sr] = True
        else:
            continue

        xs.append(buf64[:, :, args.col_off : args.col_off + 56])
        gts.append(gt56)
        masks.append(m56)
        names.append(name)
        orients.append(orient)

    X = torch.from_numpy(np.stack(xs, axis=0))
    with torch.no_grad():
        logits = model(X, quantize=True).numpy()
    p1_pred = hw_softmax_p1(logits)

    yy, xx = np.mgrid[0:56, 0:56]
    rs, maes, ious, cerrs = [], [], [], []
    print(f"=== K-3 III 06_DSP.bin PyTorch vs Real Silicon GRDSPDMP v2 ({len(names)} frames, col_off={args.col_off}) ===")
    for i, name in enumerate(names):
        m = masks[i]
        a, b = p1_pred[i][m], gts[i][m]
        r = float(np.corrcoef(a, b)[0, 1])
        mae = float(np.abs(a - b).mean())
        pa, pb = (p1_pred[i] > 0.5) & m, (gts[i] > 0.5) & m
        iou = float((pa & pb).sum() / (pa | pb).sum()) if (pa | pb).sum() > 0 else 0.0
        cerr = float(np.hypot(xx[pa].mean() - xx[pb].mean(), yy[pa].mean() - yy[pb].mean())) if (pa.any() and pb.any()) else float("nan")
        rs.append(r); maes.append(mae); ious.append(iou); cerrs.append(cerr)
        print(f"  {name} (orient={orients[i]}): r={r:+.4f}  mae={mae:.4f}  iou={iou:.3f}  cnt={pa.sum():3d}/{pb.sum():3d}  centroid_err={cerr:4.2f}px")

    med_r = float(np.median(rs))
    mean_r = float(np.mean(rs))
    mean_mae = float(np.mean(maes))
    med_cerr = float(np.nanmedian(cerrs))
    top5_r = float(np.mean(sorted(rs, reverse=True)[:5]))
    print(f"\nSUMMARY: mean_r={mean_r:+.4f}  median_r={med_r:+.4f}  top5_r={top5_r:+.4f}  mean_mae={mean_mae:.4f}  median_centroid_err={med_cerr:.2f}px")
    assert med_r >= 0.85 and top5_r >= 0.90 and mean_mae <= 0.03 and med_cerr <= 1.0, "Hardware alignment regression!"
    print("PASS: PyTorch K3SemanticBackbone matches real CEVA-XM4 silicon within golden thresholds.")


if __name__ == "__main__":
    main()
