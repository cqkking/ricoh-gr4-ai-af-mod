#!/usr/bin/env python3
"""
One-command local builder for Ricoh GR IV CEVA-XM4 DSP AF payload files
(DF_EX.BIN, DF_ID_S.BIN, DF_IP.BIN) from official Pentax K-3 Mark III firmware.

100% Python 3 standard library (no pip packages required).
No copyrighted Ricoh/Pentax binaries are stored in this repository; users supply
their own official Pentax K-3 Mark III v2.20 firmware (`k3III_v220.zip` or
`fwdc233b.bin`), and this script extracts the DSP runtime locally and injects
our open-source retrained INT16 Blob 1 weights (`weights/*.bin.gz`).

Usage:
  python3 tools/build_dsp_card.py --list
  python3 tools/build_dsp_card.py k3III_v220.zip -o ./dsp_files
  python3 tools/build_dsp_card.py fwdc233b.bin --preset v5_x2.5 -o ./dsp_files
"""
import argparse
import gzip
import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights"
MANIFEST_PATH = WEIGHTS_DIR / "manifest.json"

HEADER_SIZE = 128
FOOTER_MAGIC = b"\xa5\x5a\x5a\xa5"

SPLIT_OFF_ID_S = 0x003EC000
SIZE_ID_S = 0x00010000
SPLIT_OFF_IP = 0x003FC000
SIZE_IP = 0x00004000
TOTAL_DSP_SIZE = 0x00400000

K3_RTOS_BASE = 0x52500000
K3_WEIGHTS_START_VA = 0x53932548
K3_WEIGHTS_END_VA = 0x53A48768
K3_WEIGHTS_SIZE = K3_WEIGHTS_END_VA - K3_WEIGHTS_START_VA  # 1,139,232 B
MAP_BYTES = 56 * 56 * 3                                    # 9,408 B
HEAD_OFFSET = 0xA57C0                                      # 677,824 B
BLOB1_BYTES = HEAD_OFFSET - MAP_BYTES                      # 668,416 B

CHUNK0_DEST_VA = 0x52100000
CHUNK1_DEST_VA = 0x52960000


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_pentax_container(data: bytes) -> bytes:
    """Decode Pentax/Ricoh LZSS-framed firmware container (e.g. K-3 III fwdc233b.bin)."""
    if len(data) < 160 or not (data.startswith(b"PENTAX\x00") or data.startswith(b"RICOH\x00")):
        raise ValueError("Not a valid PENTAX/RICOH firmware container")
    if data[-20:-16] != FOOTER_MAGIC:
        raise ValueError("Container footer magic (0xA55A5AA5) missing")

    out = bytearray()
    cursor = HEADER_SIZE
    n = len(data)
    while True:
        if cursor + 2 > n:
            raise ValueError("Container truncated before frame terminator")
        descriptor = (data[cursor] << 8) | data[cursor + 1]
        cursor += 2
        if descriptor == 0:
            break
        size = descriptor & 0x7FFF
        end = cursor + size
        if not size or end > n:
            raise ValueError(f"Invalid frame size at {cursor - 2:#x}")
        if descriptor & 0x8000:
            out += data[cursor:end]
            cursor = end
        else:
            while cursor < end:
                flags = (data[cursor] << 8) | data[cursor + 1]
                cursor += 2
                for bit in range(15, -1, -1):
                    if cursor >= end:
                        break
                    if not (flags & (1 << bit)):
                        out.append(data[cursor])
                        cursor += 1
                        continue
                    a, b = data[cursor], data[cursor + 1]
                    cursor += 2
                    distance = ((a >> 3) << 8) | b
                    length = a & 7
                    if length == 7:
                        while True:
                            ext = data[cursor]
                            cursor += 1
                            length += ext
                            if ext != 255:
                                break
                    if distance == 0:
                        break
                    count = length + 3
                    if distance >= count:
                        start = len(out) - distance
                        out += out[start : start + count]
                    else:
                        pat = bytes(out[-distance:])
                        out += (pat * ((count + distance - 1) // distance))[:count]
    enc_size, dec_size = struct.unpack_from("<II", data, n - 12)
    if enc_size != cursor - HEADER_SIZE or dec_size != len(out):
        raise ValueError(f"Decoded size mismatch (expected {dec_size}, got {len(out)})")
    return bytes(out)


def extract_rtos_and_dsp(payload: bytes) -> tuple[bytes, bytes]:
    """Locate RTOS and DSP sections inside decoded firmware payload."""
    pos = 0
    rtos = dsp = None
    while pos + 16 <= len(payload):
        tag_raw = payload[pos : pos + 8].rstrip(b"\0")
        if not tag_raw or not tag_raw.isalnum() or not tag_raw.isupper():
            break
        tag = tag_raw.decode("ascii")
        _, size = struct.unpack_from("<II", payload, pos + 8)
        if tag == "RES":
            break
        data_start = pos + 16
        data_end = data_start + size
        if tag == "RTOS":
            rtos = payload[data_start:data_end]
        elif tag == "DSP":
            dsp = payload[data_start:data_end]
        if rtos is not None and dsp is not None:
            return rtos, dsp
        pos = data_end
    raise ValueError("Could not find both RTOS and DSP sections in firmware payload")


def load_k3_sections(input_path: Path) -> tuple[bytes, bytes]:
    """Load (RTOS, DSP) from k3III_v220.zip, fwdc233b.bin, or unpacked sections directory."""
    if input_path.is_dir():
        dsp_p = input_path / "06_DSP.bin"
        rtos_p = input_path / "05_RTOS.bin"
        if not dsp_p.exists() or not rtos_p.exists():
            raise FileNotFoundError(f"Directory {input_path} must contain 05_RTOS.bin and 06_DSP.bin")
        return rtos_p.read_bytes(), dsp_p.read_bytes()

    if input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            bins = [m for m in zf.namelist() if m.lower().endswith(".bin") and "fwdc" in m.lower()]
            if not bins:
                raise ValueError(f"No fwdc*.bin found inside {input_path}")
            print(f"[1/4] Reading {bins[0]} from {input_path.name}...")
            fw_bytes = zf.read(bins[0])
    else:
        print(f"[1/4] Reading {input_path.name}...")
        fw_bytes = input_path.read_bytes()

    print("[2/4] Decoding Pentax K-3 Mark III firmware container...")
    payload = decode_pentax_container(fw_bytes)
    return extract_rtos_and_dsp(payload)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    presets = manifest["presets"]

    ap = argparse.ArgumentParser(description="Build GR IV DSP AF files (DF_EX.BIN, DF_ID_S.BIN, DF_IP.BIN) locally.")
    ap.add_argument("k3_firmware", nargs="?", type=Path, help="Official Pentax K-3 III v2.20 zip, fwdc233b.bin, or unpacked sections dir")
    ap.add_argument("--preset", default="v5_x3.0", choices=list(presets.keys()), help="Weight preset (default: v5_x3.0)")
    ap.add_argument("-o", "--out", type=Path, default=Path("dsp_card_out"), help="Output directory (default: ./dsp_card_out)")
    ap.add_argument("--list", action="store_true", help="List available open-source weight presets and exit")
    args = ap.parse_args()

    if args.list:
        print("Available DSP AF weight presets:")
        for k, v in presets.items():
            tag = " [DEFAULT]" if v.get("recommended") else ""
            print(f"  - {k:10s}{tag}: {v['label']}")
        return 0

    if not args.k3_firmware:
        ap.error("k3_firmware is required (or use --list)")

    rtos, dsp = load_k3_sections(args.k3_firmware)
    if len(dsp) != TOTAL_DSP_SIZE:
        raise ValueError(f"Unexpected 06_DSP.bin size: {len(dsp)} B (expected {TOTAL_DSP_SIZE} B)")

    w_off0 = K3_WEIGHTS_START_VA - K3_RTOS_BASE
    w_off1 = K3_WEIGHTS_END_VA - K3_RTOS_BASE
    weights_blob = bytearray(rtos[w_off0:w_off1])
    if len(weights_blob) != K3_WEIGHTS_SIZE:
        raise ValueError(f"Unexpected K-3 III weights slice size: {len(weights_blob)} B")

    pinfo = presets[args.preset]
    print(f"[3/4] Applying preset '{args.preset}': {pinfo['label']}")
    if pinfo["blob1_file"]:
        b1_path = WEIGHTS_DIR / pinfo["blob1_file"]
        with gzip.open(b1_path, "rb") as gz:
            b1 = gz.read()
        if len(b1) != BLOB1_BYTES or sha256_hex(b1) != pinfo["blob1_sha256"]:
            raise ValueError(f"Blob 1 integrity check failed for {b1_path}")
        weights_blob[MAP_BYTES:HEAD_OFFSET] = b1

    ex_payload = dsp[:SPLIT_OFF_ID_S]
    df_ex = (
        struct.pack("<IIII", 2, 0, 0, 0)
        + struct.pack("<II", len(ex_payload), CHUNK0_DEST_VA)
        + ex_payload
        + struct.pack("<II", len(weights_blob), CHUNK1_DEST_VA)
        + bytes(weights_blob)
    )
    df_id_s = dsp[SPLIT_OFF_ID_S : SPLIT_OFF_ID_S + SIZE_ID_S]
    df_ip = dsp[SPLIT_OFF_IP : SPLIT_OFF_IP + SIZE_IP]

    args.out.mkdir(parents=True, exist_ok=True)
    out_files = [("DF_EX.BIN", df_ex, pinfo["expected_df_ex_sha256"]),
                 ("DF_ID_S.BIN", df_id_s, manifest["k3_v220_expected"]["DF_ID_S.BIN"]["sha256"]),
                 ("DF_IP.BIN", df_ip, manifest["k3_v220_expected"]["DF_IP.BIN"]["sha256"])]

    print(f"[4/4] Writing 3 files to {args.out.resolve()}:")
    for fname, buf, exp_sha in out_files:
        p = args.out / fname
        p.write_bytes(buf)
        got_sha = sha256_hex(buf)
        status = "MATCH" if got_sha == exp_sha else f"MISMATCH (expected {exp_sha[:12]}...)"
        print(f"  {fname:12s} {len(buf):9,d} B  sha256={got_sha[:16]}...  [{status}]")
        if got_sha != exp_sha:
            print(f"  WARNING: {fname} SHA-256 differs from K-3 III v2.20 reference (different K-3 III firmware version?)", file=sys.stderr)

    print("\nNext step (Recommended — immune to SD card swaps & formatting):")
    print("  1. Remove the SD card from your Ricoh GR IV.")
    print("  2. Connect the camera via USB-C to your computer (opens internal storage I:\\).")
    print("  3. Copy DF_EX.BIN, DF_ID_S.BIN, and DF_IP.BIN to the ROOT of internal storage.")
    print("  (Alternatively, copy them to the root of your SD card C:\\.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
