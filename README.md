# Ricoh GR IV Hardware DSP Subject Recognition AF (`CEVA-XM4`)

[English](README.md) | [简体中文](README_CN.md)

An open-source research project and firmware mod that **wakes the Ricoh GR IV's built-in CEVA-XM4 hardware DSP** (Socionext Milbeaut M10V) to run neural-network subject recognition (people, pets, and salient subjects) in **Auto-area AF**, paired with open-source retrained INT16 weights and a built-in one-click setup inside **GRMod**.

- **Latest Release**: [`v1.3.0-dsp-p35-v5x3`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.0-dsp-p35-v5x3) (GR IV **v1.21**)
- **Upstream GRMod PR**: [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98)
- **Copyright Policy**: **Zero copyrighted Ricoh/Pentax firmware binaries** are hosted in this repository or its Releases. Only our own retrained open-source INT16 Blob 1 weights (`weights/`) and local extraction tools are distributed.

---

## Quick Start (Recommended): All-in-One via GRMod

1. Download **`GRMod_modern_dsp_af.exe`** from [`v1.3.0-dsp-p35-v5x3`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.0-dsp-p35-v5x3) (or build from PR `#98`).
2. Open your official **Ricoh GR IV v1.21** firmware in GRMod and toggle **Subject Recognition (Hardware DSP)** ON (mutually exclusive with CPU Subject Recognition).
3. In the built-in setup panel inside the capsule:
   - Choose a **Detection style**:
     - **`People & Pets (Rec)`** (`v5_x3.0`) — highest recall on human/pet heads & bodies (recommended)
     - **`Balanced`** (`v5_x2.5`) — more conservative threshold
     - **`Pentax Stock`** (`stock`) — unmodified K-3 III v2.20 weights
   - Click **Download & Write 3 DSP Files** (or **From local firmware…** for offline `fwdc233b.bin`). GRMod fetches official Pentax K-3 Mark III v2.20 directly from Ricoh's site (SHA-256 verified), slices `DF_EX.BIN`, `DF_ID_S.BIN`, and `DF_IP.BIN` locally, injects the selected open-source weights, and verifies every file's SHA-256.
   - **Recommended destination — GR IV Internal Storage (`I:\`)**: remove the SD card from the camera, connect the GR IV to your PC via USB-C so its built-in internal storage mounts (`I:\`), and write the 3 files to its root directory. They persist across SD card swaps and formatting. (Writing to an SD card root also works.)
4. Export and flash the patched GR IV v1.21 firmware as usual.

### Quick Start (CLI Alternative)

If you prefer generating the 3 files from the command line (zero external dependencies, Python 3 stdlib only):

```bash
python3 tools/build_dsp_card.py /path/to/k3III_v220.zip --preset v5_x3.0 -o ./dsp_files
# Presets: v5_x3.0 (default) | v5_x2.5 | stock
```

Copy the resulting `DF_EX.BIN` (5,251,648 B), `DF_ID_S.BIN` (65,536 B), and `DF_IP.BIN` (16,384 B) to the GR IV internal storage `I:\` root (recommended) or SD card root.

---

## On-Camera Usage & Status Indicators

- **Camera Settings**: Set Focus Mode to **Auto-area AF** and turn **Face Detection ON**. Tracking AF (mode 5) and Continuous AF (mode 6) are intentionally left untouched.
- **Minimal LiveView OSD Badge** (top-right corner):
  - **`DSP`** (appears for ~4 seconds on startup, then auto-hides): DSP firmware and weights loaded cleanly.
  - **`NO DSP`** (stays visible): `DF_*.BIN` files were not found on `I:\` or SD root; the built-in circuit breaker has latched off cleanly and fallen back to stock AF with no half-press freeze.

---

## Architecture & Technical Highlights

| Component | Details |
| :--- | :--- |
| **SoC / Hardware** | Socionext Milbeaut M10V + on-chip **CEVA-XM4 DSP** (same silicon family as Pentax K-3 Mark III; dormant on stock GR IV) |
| **Memory-Pool Relocation** | Relocates `Pool[3] DspFw` (`0x51200000` → `0x52100000`) and trims `Pool[8] ImageAdjustWork` (`18 MB` → `15 MB` at `0x51200000`) via 15 verified RTOS word patches on GR IV v1.21 |
| **Neural Network** | 56×38 active 3:2 window inside 56×56 tensor (~92–96 ms / ~10 FPS on DSP); 334,147-parameter INT16 Blob 1 U-Net (`668,416 B` raw / ~520 KB gzip) distilled & QAT-retrained for GR IV |
| **Target Selection (Phase 3.5)** | Spatial hysteresis + confidence-gated 1-frame fast acquire; prioritizes human/pet heads & bodies, then salient foreground subjects |
| **Safety & Reliability** | Missing-file circuit breaker (backoff 50 → 150 runs → latch-off `0xffffffffu` after 3 fails) + non-colliding `AsciiView` OSD badge (`LV_UPDATE+0x20` / `LV_FREE_VIEWS`) |
| **Verification** | 10/10 Unicorn full-RTOS tests, `vitest` bit-exact SHA-256 checks across all 3 detection styles, `go test ./...`, and GRMod `npm run check` / `typecheck` |

See [`docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md`](docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md) and [`docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md`](docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md) for full technical reports and benchmark data.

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

- **`v1.3.0-dsp-p35-v5x3` (Current — GR IV v1.21)**: GRMod-native one-click K-3 Mark III v2.20 downloader & `I:\` / SD writer, Phase 3.5 CEVA-XM4 DSP runtime with open-source retrained `v5_x3.0` / `v5_x2.5` weights, missing-file circuit breaker, minimal LiveView `DSP` / `NO DSP` OSD badge, upstream PR [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98).
- **`v1.0.3` – `v1.2.5` (Archived — GR IV v1.20)**: Early standalone proof-of-concept patchers and hardware bring-up stages (now archived under `archive/legacy-v120/` and `docs/release-notes/`).

---

## Disclaimer & License

Modifying camera firmware carries inherent risk. Always keep an official Ricoh firmware file handy for recovery, ensure sufficient battery charge before flashing, and use at your own risk.

All original code, scripts, documentation, and retrained Blob 1 weights in this repository are licensed under the [MIT License](LICENSE). Ricoh and Pentax are trademarks of Ricoh Imaging Company, Ltd.; this project is an independent community effort not affiliated with Ricoh Imaging.
