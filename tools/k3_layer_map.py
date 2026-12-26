#!/usr/bin/env python3
"""
Export and verify the reverse-engineered layer layout of the Pentax K-3 III
CEVA-XM4 56x56 CNN weight blob (0x53932548..0x53a48768, 1,139,232 bytes).
"""
import json
from pathlib import Path
import numpy as np

K3_RTOS_PATH = Path("/mnt/d/Ricoh GR4 firmware Mod/firmware/reference/k3iii_v220/unpacked/sections/05_RTOS.bin")
OUT_JSON = Path(__file__).resolve().parents[1] / "analysis" / "k3_layer_map.json"

K3_RTOS_BASE = 0x52500000
W_START_VA = 0x53932548
W_END_VA = 0x53a48768
HEAD_OFFSET = 0xA57C0  # 677,824 bytes (0x52a057c0 - 0x52960000)
MAP_BYTES = 56 * 56 * 3  # 9,408 bytes

BLOB1_LAYERS = [
    ("L1_w_3x64_k3",     0,      1728,   "conv3x3_weight"),
    ("L1_b_64",          1728,   1792,   "bias"),
    ("L2_w_64x64_k3",    1792,   38656,  "conv3x3_weight"),
    ("L2_b_64",          38656,  38720,  "bias"),
    ("L3_w_64x64_k3",    38720,  75584,  "conv3x3_weight"),
    ("L3_b_64",          75584,  75648,  "bias"),
    ("L4_w_64x64_k3",    75648,  112512, "conv3x3_weight"),
    ("L4_b_64",          112512, 112576, "bias"),
    ("L5_w_64x128_k3",   112576, 186304, "conv3x3_weight"),
    ("L5_b_64_pad",      186304, 186368, "bias_or_pad"),
    ("L6_w_128x64_k3",   186368, 260096, "conv3x3_weight"),
    ("L6_b_64_pad",      260096, 260160, "bias_or_pad"),
    ("L7_w_64x128_k3",   260160, 333888, "conv3x3_weight"),
    ("L7_b_64_pad",      333888, 333952, "bias_or_pad"),
    ("L8_w_64x3_k1",     333952, 334144, "conv1x1_head_weight"),
    ("L8_pad_64",        334144, 334208, "bias_or_pad"),
]

def summarize(arr: np.ndarray) -> dict:
    f = arr.astype(np.float64)
    return {
        "len_i16": int(len(arr)),
        "rms": round(float(np.sqrt(np.mean(f * f))), 2),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "zero_frac": round(float((arr == 0).mean()), 3),
    }

def main() -> None:
    rtos = K3_RTOS_PATH.read_bytes()
    blob = rtos[W_START_VA - K3_RTOS_BASE : W_END_VA - K3_RTOS_BASE]
    assert len(blob) == 1_139_232, f"Unexpected blob length: {len(blob)}"

    b1 = np.frombuffer(blob[MAP_BYTES:HEAD_OFFSET], dtype=np.int16)
    b2 = np.frombuffer(blob[HEAD_OFFSET + MAP_BYTES:], dtype=np.int16)
    assert len(b1) == 334_208, f"Unexpected b1 length: {len(b1)}"
    assert len(b2) == 226_000, f"Unexpected b2 length: {len(b2)}"

    covered = 0
    layers_out = []
    for name, s, e, kind in BLOB1_LAYERS:
        assert s == covered, f"Gap before {name}: {s} != {covered}"
        covered = e
        info = summarize(b1[s:e])
        info.update({"name": name, "start_i16": s, "end_i16": e, "kind": kind})
        layers_out.append(info)
    assert covered == len(b1), f"Blob1 not fully covered: {covered} != {len(b1)}"

    manifest = {
        "source_va_range": [hex(W_START_VA), hex(W_END_VA)],
        "total_bytes": len(blob),
        "q_shifts_msg_offsets_0x14_0x1f": {
            "0x14_u32": "0x00080808",
            "0x18_u32": "0x0c0c0c0a",
            "0x1c_u32": "0x0c0c0c0c",
            "bytes": [8, 8, 8, 0, 10, 12, 12, 12, 12, 12, 12, 12],
        },
        "blob1_backbone": {
            "dest_va": "0x52960000",
            "total_bytes": HEAD_OFFSET,
            "mean_map_bytes": MAP_BYTES,
            "weight_count_i16": len(b1),
            "layers": layers_out,
        },
        "blob2_head": {
            "dest_va": "0x52a057c0",
            "total_bytes": len(blob) - HEAD_OFFSET,
            "std_map_bytes": MAP_BYTES,
            "weight_count_i16": len(b2),
            "notes": [
                "Periodic 576-i16 (64*9) zero autocorrelation=0.554 in [38400:75520]",
                "Symmetric [+X,-X] classifier bias pairs at i16=125634, 175818, 225996 (spacing ~50,180)",
            ],
            "summary": summarize(b2),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} (covered {covered}/{len(b1)} Blob1 i16s, {len(b2)} Blob2 i16s)")

if __name__ == "__main__":
    main()
