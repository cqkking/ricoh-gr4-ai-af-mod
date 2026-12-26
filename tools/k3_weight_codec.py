#!/usr/bin/env python3
"""
Bit-exact unpack / repack codec for the 1,139,232-byte CEVA-XM4 56x56 CNN
weight blob (Blob 1 @ 0x52960000 + Blob 2 @ 0x52a057c0) and DF_EX.BIN builder.

Used by Milestone 2 PyTorch INT16 QAT retraining to replace stock Pentax
K-3 III saliency weights with custom semantic weights (face/eye/cat/dog heads)
without modifying any CEVA-XM4 DSP executable code in 06_DSP.bin.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "analysis" / "k3_layer_map.json"
DEFAULT_K3_RTOS = Path("/mnt/d/Ricoh GR4 firmware Mod/firmware/reference/k3iii_v220/unpacked/sections/05_RTOS.bin")
DEFAULT_K3_DSP = Path("/mnt/d/Ricoh GR4 firmware Mod/firmware/reference/k3iii_v220/unpacked/sections/06_DSP.bin")

K3_RTOS_BASE = 0x52500000
W_START_VA = 0x53932548
W_END_VA = 0x53a48768
HEAD_OFFSET = 0xA57C0   # 677,824 B
MAP_BYTES = 56 * 56 * 3 # 9,408 B
TOTAL_BYTES = 1_139_232

CHUNK0_DEST_VA = 0x52100000
SPLIT_OFF_ID_S = 0x003ec000
CHUNK1_DEST_VA = 0x52960000


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def unpack_blob_to_npz(blob: bytes, out_npz: Path) -> None:
    if len(blob) != TOTAL_BYTES:
        raise ValueError(f"Expected {TOTAL_BYTES} bytes, got {len(blob)}")
    manifest = load_manifest()
    tensors = {
        "mean_map": np.frombuffer(blob[:MAP_BYTES], dtype=np.uint8).copy(),
        "std_map": np.frombuffer(blob[HEAD_OFFSET : HEAD_OFFSET + MAP_BYTES], dtype=np.uint8).copy(),
    }
    b1 = np.frombuffer(blob[MAP_BYTES:HEAD_OFFSET], dtype=np.int16)
    b2 = np.frombuffer(blob[HEAD_OFFSET + MAP_BYTES:], dtype=np.int16)
    for layer in manifest["blob1_backbone"]["layers"]:
        tensors[layer["name"]] = b1[layer["start_i16"] : layer["end_i16"]].copy()
    for layer in manifest["blob2_head"]["layers"]:
        tensors[layer["name"]] = b2[layer["start_i16"] : layer["end_i16"]].copy()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **tensors)


def pack_npz_to_blob(in_npz: Path) -> bytes:
    manifest = load_manifest()
    data = np.load(in_npz)
    mean_map = np.asarray(data["mean_map"], dtype=np.uint8).reshape(-1)
    std_map = np.asarray(data["std_map"], dtype=np.uint8).reshape(-1)
    assert len(mean_map) == MAP_BYTES and len(std_map) == MAP_BYTES

    b1_parts = []
    for layer in manifest["blob1_backbone"]["layers"]:
        arr = np.asarray(data[layer["name"]], dtype=np.int16).reshape(-1)
        assert len(arr) == layer["len_i16"], f"{layer['name']} len mismatch"
        b1_parts.append(arr)
    b1 = np.concatenate(b1_parts)

    b2_parts = []
    for layer in manifest["blob2_head"]["layers"]:
        arr = np.asarray(data[layer["name"]], dtype=np.int16).reshape(-1)
        assert len(arr) == layer["len_i16"], f"{layer['name']} len mismatch"
        b2_parts.append(arr)
    b2 = np.concatenate(b2_parts)

    blob = mean_map.tobytes() + b1.tobytes() + std_map.tobytes() + b2.tobytes()
    assert len(blob) == TOTAL_BYTES
    return blob


def build_df_ex(dsp_bin_path: Path, weights_blob: bytes, out_path: Path) -> None:
    if len(weights_blob) != TOTAL_BYTES:
        raise ValueError(f"Expected {TOTAL_BYTES} bytes, got {len(weights_blob)}")
    dsp_bytes = dsp_bin_path.read_bytes()
    ex_payload = dsp_bytes[:SPLIT_OFF_ID_S]
    hdr = struct.pack("<IIII", 2, 0, 0, 0)
    c0_hdr = struct.pack("<II", len(ex_payload), CHUNK0_DEST_VA)
    c1_hdr = struct.pack("<II", len(weights_blob), CHUNK1_DEST_VA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + c0_hdr + ex_payload + c1_hdr + weights_blob)


def verify_roundtrip(rtos_path: Path, tmp_npz: Path) -> None:
    rtos = rtos_path.read_bytes()
    orig = rtos[W_START_VA - K3_RTOS_BASE : W_END_VA - K3_RTOS_BASE]
    unpack_blob_to_npz(orig, tmp_npz)
    rebuilt = pack_npz_to_blob(tmp_npz)
    h_orig = sha256_hex(orig)
    h_rebuilt = sha256_hex(rebuilt)
    assert h_orig == h_rebuilt, f"Roundtrip mismatch: {h_orig} != {h_rebuilt}"
    print(f"PASS: bit-exact roundtrip verified ({len(rebuilt)} B, sha256={h_rebuilt})")
    print(f"  npz size: {tmp_npz.stat().st_size} B")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 bit-exact unpack/repack roundtrip")
    ap.add_argument("--rtos", type=Path, default=DEFAULT_K3_RTOS)
    ap.add_argument("--dsp", type=Path, default=DEFAULT_K3_DSP)
    ap.add_argument("--unpack-to", type=Path, default=None)
    ap.add_argument("--pack-from", type=Path, default=None)
    ap.add_argument("--out-df-ex", type=Path, default=None)
    args = ap.parse_args()

    if args.verify:
        tmp = Path("/tmp/k3_weights_roundtrip.npz")
        verify_roundtrip(args.rtos, tmp)
        tmp.unlink(missing_ok=True)
    if args.unpack_to:
        rtos = args.rtos.read_bytes()
        blob = rtos[W_START_VA - K3_RTOS_BASE : W_END_VA - K3_RTOS_BASE]
        unpack_blob_to_npz(blob, args.unpack_to)
        print(f"Unpacked {TOTAL_BYTES} B -> {args.unpack_to}")
    if args.pack_from and args.out_df_ex:
        blob = pack_npz_to_blob(args.pack_from)
        build_df_ex(args.dsp, blob, args.out_df_ex)
        print(f"Built DF_EX.BIN -> {args.out_df_ex} ({args.out_df_ex.stat().st_size} B)")


if __name__ == "__main__":
    main()
