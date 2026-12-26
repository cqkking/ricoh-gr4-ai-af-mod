#!/usr/bin/env python3
"""
Export and verify the reverse-engineered layer layout of the Pentax K-3 III
CEVA-XM4 56x56 CNN weight blob (0x53932548..0x53a48768, 1,139,232 bytes).
Covers both Blob 1 (334,208 int16s @ 0x52960000) and Blob 2 (226,000 int16s @ 0x52a057c0).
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
    ("B1_L1_w_3x64_k3",     0,      1728,   "conv3x3_weight"),
    ("B1_L1_b_64",          1728,   1792,   "bias"),
    ("B1_L2_w_64x64_k3",    1792,   38656,  "conv3x3_weight"),
    ("B1_L2_b_64",          38656,  38720,  "bias"),
    ("B1_L3_w_64x64_k3",    38720,  75584,  "conv3x3_weight"),
    ("B1_L3_b_64",          75584,  75648,  "bias"),
    ("B1_L4_w_64x64_k3",    75648,  112512, "conv3x3_weight"),
    ("B1_L4_b_64",          112512, 112576, "bias"),
    ("B1_L5_w_64x128_k3",   112576, 186304, "conv3x3_weight"),
    ("B1_L5_b_64_pad",      186304, 186368, "bias_or_pad"),
    ("B1_L6_w_128x64_k3",   186368, 260096, "conv3x3_weight"),
    ("B1_L6_b_64_pad",      260096, 260160, "bias_or_pad"),
    ("B1_L7_w_64x128_k3",   260160, 333888, "conv3x3_weight"),
    ("B1_L7_b_64_pad",      333888, 333952, "bias_or_pad"),
    ("B1_L8_w_64x3_k1",     333952, 334144, "conv1x1_head_weight"),
    ("B1_L8_pad_64",        334144, 334208, "bias_or_pad"),
]

# Blob 2 (226,000 i16s): proven OIHW layout in [38592:75456] via dead input ch #23/#29
BLOB2_LAYERS = [
    ("B2_L1_w_3x64_k3",        0,      1728,   "conv3x3_weight"),
    ("B2_L2_w_64x64_k3",       1728,   38592,  "conv3x3_weight"),
    ("B2_L3_w_64x64_k3_oihw",  38592,  75456,  "conv3x3_weight_oihw"),
    ("B2_H1_weights_50176",    75456,  125632, "head_weights_block"),
    ("B2_H1_meta_2",           125632, 125634, "head_pad_or_meta"),
    ("B2_H1_bias_sym_2",       125634, 125636, "symmetric_binary_bias"),
    ("B2_H2_weights_50182",    125636, 175818, "head_weights_block"),
    ("B2_H2_bias_sym_2",       175818, 175820, "symmetric_binary_bias"),
    ("B2_H3_weights_50176",    175820, 225996, "head_weights_block"),
    ("B2_H3_bias_sym_2",       225996, 225998, "symmetric_binary_bias"),
    ("B2_OUT_bias_2",          225998, 226000, "global_output_bias"),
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

def build_section(arr: np.ndarray, specs: list) -> list:
    covered = 0
    out = []
    for name, s, e, kind in specs:
        assert s == covered, f"Gap before {name}: {s} != {covered}"
        covered = e
        info = summarize(arr[s:e])
        info.update({"name": name, "start_i16": s, "end_i16": e, "kind": kind})
        out.append(info)
    assert covered == len(arr), f"Section not fully covered: {covered} != {len(arr)}"
    return out

def main() -> None:
    rtos = K3_RTOS_PATH.read_bytes()
    blob = rtos[W_START_VA - K3_RTOS_BASE : W_END_VA - K3_RTOS_BASE]
    assert len(blob) == 1_139_232, f"Unexpected blob length: {len(blob)}"

    b1 = np.frombuffer(blob[MAP_BYTES:HEAD_OFFSET], dtype=np.int16)
    b2 = np.frombuffer(blob[HEAD_OFFSET + MAP_BYTES:], dtype=np.int16)
    assert len(b1) == 334_208
    assert len(b2) == 226_000

    b1_layers = build_section(b1, BLOB1_LAYERS)
    b2_layers = build_section(b2, BLOB2_LAYERS)

    # Verify OIHW dead-channel fingerprint in B2_L3 (ch 23 = 207..215, ch 29 = 261..269)
    b2_l3 = b2[38592:75456].reshape(64, 64, 3, 3)
    ch23_zeros = int((b2_l3[:, 23] == 0).sum())
    ch29_zeros = int((b2_l3[:, 29] == 0).sum())
    assert ch23_zeros >= 64 * 9 - 2, f"Unexpected ch23 zero count: {ch23_zeros}"
    assert ch29_zeros == 64 * 9, f"Unexpected ch29 zero count: {ch29_zeros}"

    manifest = {
        "source_va_range": [hex(W_START_VA), hex(W_END_VA)],
        "total_bytes": len(blob),
        "tensor_layout_verified": "OIHW (C_out, C_in, 3, 3) INT16 little-endian",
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
            "layers": b1_layers,
        },
        "blob2_head": {
            "dest_va": "0x52a057c0",
            "total_bytes": len(blob) - HEAD_OFFSET,
            "std_map_bytes": MAP_BYTES,
            "weight_count_i16": len(b2),
            "oihw_dead_channel_proof": {
                "B2_L3_shape": [64, 64, 3, 3],
                "ch23_zeros_of_576": ch23_zeros,
                "ch29_zeros_of_576": ch29_zeros,
            },
            "layers": b2_layers,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}: Blob1={len(b1)}/{len(b1)}, Blob2={len(b2)}/{len(b2)}, OIHW ch23={ch23_zeros}/576 ch29={ch29_zeros}/576")

if __name__ == "__main__":
    main()
