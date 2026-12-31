# Ricoh GR IV Hardware DSP Subject Recognition AF (`CEVA-XM4`)

[English](README.md) | [简体中文](README_CN.md)

An open-source research project and firmware mod that **wakes the Ricoh GR IV's built-in CEVA-XM4 hardware DSP** (Socionext Milbeaut M10V) to run neural-network subject recognition (people, pets, and salient subjects) in **Auto-area AF**, paired with open-source retrained INT16 weights and a built-in one-click setup inside **GRMod**.

- **Latest Release**: [`v1.3.1-dsp-p35-hardened`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.1-dsp-p35-hardened) (GR IV **v1.21**)
- **Upstream GRMod PR**: [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98)
- **Copyright Policy**: **Zero copyrighted Ricoh/Pentax firmware binaries** are hosted in this repository or its Releases. Only our own retrained open-source INT16 Blob 1 weights (`weights/`) and local extraction tools are distributed.

---

## Quick Start (Recommended): All-in-One via GRMod

1. Download **`GRMod_modern_dsp_af.exe`** from [`v1.3.1-dsp-p35-hardened`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.1-dsp-p35-hardened) (or build from PR `#98`).
2. Open your official **Ricoh GR IV v1.21** firmware in GRMod and toggle **Subject Recognition (Hardware DSP)** ON (mutually exclusive with CPU Subject Recognition).
3. In the built-in setup panel inside the capsule:
   - Choose a **Detection style**:
     - **`People & Pets (Rec)`** (`v5_x3.0`) — highest recall on human/pet heads & bodies (recommended)
     - **`Balanced`** (`v5_x2.5`) — more conservative threshold
     - **`Pentax Stock`** (`stock`) — unmodified K-3 III v2.20 weights
   - Click **Download & Write 3 DSP Files** (or **From local firmware…** for offline `fwdc233b.bin`). GRMod fetches official Pentax K-3 Mark III v2.20 directly from Ricoh's site (SHA-256 verified), slices `DF_EX.BIN`, `DF_ID_S.BIN`, and `DF_IP.BIN` locally, injects the selected open-source weights, and verifies every file's SHA-256.
   - **Destination — microSD card root (via a card reader)**: insert your microSD card into a card reader and write the 3 files directly to its root directory. *(On real GR IV hardware, USB-C uses MTP/PTP and blocks writing `.BIN` files to internal storage or the card directly.)*
4. Export and flash the patched GR IV v1.21 firmware as usual.

### Quick Start (CLI Alternative)

If you prefer generating the 3 files from the command line (zero external dependencies, Python 3 stdlib only):

```bash
python3 tools/build_dsp_card.py /path/to/k3III_v220.zip --preset v5_x3.0 -o ./dsp_files
# Presets: v5_x3.0 (default) | v5_x2.5 | stock
```

Copy the resulting `DF_EX.BIN` (5,251,648 B), `DF_ID_S.BIN` (65,536 B), and `DF_IP.BIN` (16,384 B) to the **microSD card root via a card reader**.

---

## On-Camera Usage & Status Indicators

- **Camera Settings**: Set Focus Mode to **Auto-area AF** and turn **Face Detection ON**. Tracking AF (mode 5) and Continuous AF (mode 6) are intentionally left untouched.
- **Minimal LiveView OSD Badge** (top-right corner):
  - **`DSPAF`** (appears for ~4 seconds on startup, then auto-hides): DSP firmware and weights loaded cleanly.
  - **`!DSP AF`** (stays visible): `DF_*.BIN` files were not found on microSD root (or 3+ consecutive inference timeouts occurred). The runtime backs off cleanly and probes every ~5 s for hot-inserted cards — no battery pull needed.

---

## Architecture & Technical Highlights

| Component | Details |
| :--- | :--- |
| **SoC / Hardware** | Socionext Milbeaut M10V + on-chip **CEVA-XM4 DSP** (same silicon family as Pentax K-3 Mark III; dormant on stock GR IV) |
| **Memory-Pool Relocation** | Keeps `Pool[8] ImageAdjustWork` at full stock **`0x01210000` (18.06 MB)**, relocated intact to `0x7ed00000..0x7ff10000` (carved from `Heap[14] IMAGE1` tail, `551.375 MB` → `532.375 MB`, identical L1 MMU `attr=0x14c26`). `Pool[3] DspFw` sits at `0x52100000`; `Pool[9] ModifiableAdjustWork` (`0x52810000..0x52930000`) stays untouched |
| **Neural Network** | 56×38 active 3:2 window inside 56×56 tensor (~92–96 ms / ~10 FPS on DSP); 334,147-parameter INT16 Blob 1 U-Net (`668,416 B` raw / ~520 KB gzip) distilled & QAT-retrained for GR IV |
| **Target Selection (Phase 3.5)** | Spatial hysteresis + confidence-gated 1-frame fast acquire; prioritizes human/pet heads & bodies, then salient foreground subjects |
| **Safety & Reliability** | Strict `LoadDsp` `lret == 1u` check (clears stale `[svc+4]` bit 1 on failure, `C:` → `I:` fallback), periodic ~5 s SD hot-plug recovery, `DSPAF` / `!DSP AF` OSD badge (`x=458, w=78`), and `0xc7a4` MakerNote dump gated off by default. Includes `StopDsp` bounded timeout (`0x100000` polls) & `ChunkLoader` `DF_EX.BIN` chunk bounds validation |
| **Verification** | Real GR IV v1.21 hardware test passed (`d1210de`: with SD, without SD, hot-plug recovery, bursts/movie/multi-exp/long-exp); **12/12** Unicorn tests, `npm run check` & `typecheck` pass |

See [`docs/PR98_Review_Fixes_and_Hardening_2026-12-30.md`](docs/PR98_Review_Fixes_and_Hardening_2026-12-30.md), [`docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md`](docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md), and [`docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md`](docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md) for full technical reports, PR #98 review fixes, and benchmark data.

---

## Repository Structure

```text
ricoh-gr4-ai-af-mod/
├── weights/                  # Open-source retrained INT16 Blob 1 weights + manifest.json
│   ├── v5_x30_blob1.bin.gz   # People & Pets (Rec)
│   ├── v5_x25_blob1.bin.gz   # Balanced
│   └── manifest.json         # Expected SHA-256 checksums for all 3 detection styles
├── tools/
│   ├── build_dsp_card.py     # Zero-dependency Python 3 CLI builder for DF_EX/DF_ID_S/DF_IP.BIN
│   ├── read_dsp_dump.py      # MakerNote 0xc7a4 lossless DSP heatmap dump reader
│   ├── training/             # QAT / distillation training & INT16 weight codec scripts
│   ├── eval/                 # Real-scene & public benchmark evaluation scripts
│   └── re/                   # Firmware container, RTOS, and Linux rootfs reverse-engineering tools
├── notebooks/                # Google Colab QAT training notebook
├── docs/                     # Technical summaries, release notes, and archived exploration logs
│   ├── Phase35_Benchmark_and_Release_Summary_2026-12-28.md
│   ├── GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md
│   ├── release-notes/        # Release notes from v1.0.3 through v1.3.0-dsp-p35-v5x3
│   └── archive/              # Historical Step2C / Stage 3 engineering notes
├── analysis/                 # Hardware / RTOS / K-3 III layer map JSON & Markdown audits
└── archive/                  # Archived v1.20 standalone patchers, Step 1–2D probes, and legacy tests
```

---

## Release History

- **`v1.3.1-dsp-p35-hardened` (Current — GR IV v1.21, PR #98 `d1210de`)**: Hardware-verified release with intact 18.06 MB `Pool[8] ImageAdjustWork` relocated to `0x7ed00000` (`IMAGE1` tail), `LoadDsp` bit-1 fix, ~5 s microSD hot-plug recovery, `DSPAF` / `!DSP AF` OSD badge (including 3-timeout switch), `StopDsp` bounded timeout, `ChunkLoader` `DF_EX.BIN` bounds validation, microSD card-reader UI guidance, and `0xc7a4` dump gated off by default.
- **`v1.3.0-dsp-p35-v5x3` (GR IV v1.21)**: Initial GRMod-native one-click K-3 Mark III v2.20 downloader & local `DF_*.BIN` builder, Phase 3.5 CEVA-XM4 DSP runtime with open-source retrained `v5_x3.0` / `v5_x2.5` weights, and upstream PR [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98).
- **`v1.0.3` – `v1.2.5` (Archived — GR IV v1.20)**: Early standalone proof-of-concept patchers and hardware bring-up stages (now archived under `archive/legacy-v120/` and `docs/release-notes/`).

---

## Disclaimer & License

Modifying camera firmware carries inherent risk. Always keep an official Ricoh firmware file handy for recovery, ensure sufficient battery charge before flashing, and use at your own risk.

All original code, scripts, documentation, and retrained Blob 1 weights in this repository are licensed under the [MIT License](LICENSE). Ricoh and Pentax are trademarks of Ricoh Imaging Company, Ltd.; this project is an independent community effort not affiliated with Ricoh Imaging.
