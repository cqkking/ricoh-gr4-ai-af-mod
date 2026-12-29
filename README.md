# Ricoh GR IV: CEVA-XM4 AI DSP Co-Processor Awakening & Deep Learning AF

> **[Latest Release — `v1.3.0-dsp-p35-v5x3`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.0-dsp-p35-v5x3)**  
> Phase 3.5 CEVA-XM4 DSP AI AF (spatial hysteresis + confidence-gated 1-frame fast acquire + missing-SD/missing-`DF_*.BIN` circuit breaker + minimal LiveView OSD status badge) paired with our retrained **`v5_x3.0`** / **`v5_x2.5`** open-source INT16 Blob 1 weight packs. See **[`docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md`](docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md)**.

## Quick Start A (Recommended): One-Click Download & Write Inside GRMod

In `GRMod_modern_dsp_af.exe` (built from `pr/dsp-modern-af`), toggling **Subject Recognition (Hardware DSP)** ON reveals the built-in **3-file generator** inside the feature capsule:

1. Select a detection style: **`People & Pets (Rec)`** (`v5_x3.0`) / `Balanced` (`v5_x2.5`) / `Pentax Stock` (`stock`);
2. Click **Download & Write 3 DSP Files** (reuses GRMod's native `/api/firmware/download` proxy straight from Ricoh's site with SHA-256 verification, extracts locally, and injects our open-source INT16 Blob 1 weights — zero copyrighted binaries in the repo);
3. Choose the **GR IV internal storage `I:\` root** (remove SD card and connect via USB-C — persists across SD swaps) or SD card root to write & verify `DF_EX.BIN`, `DF_ID_S.BIN`, and `DF_IP.BIN`;
4. Offline fallback: click **From local firmware…** to build from a local `fwdc233b.bin`. On camera, LiveView shows a minimal corner OSD badge (`DSP` for ~4 s when ready, persistent `NO DSP` if tripped).

## Quick Start: One-Command DSP Payload Builder (`weights/` + `tools/build_dsp_card.py`)

For copyright compliance, this repository stores **zero Ricoh/Pentax binaries** — only our own retrained INT16 Blob 1 neural weights (`weights/*.bin.gz`, 652.6 KB raw). You supply the official Pentax K-3 Mark III v2.20 firmware (`k3III_v220.zip` or `fwdc233b.bin`), and `tools/build_dsp_card.py` (Python 3 stdlib, zero pip dependencies) generates all 3 camera files locally with SHA-256 verification:

```bash
# List available open-source weight presets
python3 tools/build_dsp_card.py --list

# Build the 3 files (DF_EX.BIN, DF_ID_S.BIN, DF_IP.BIN) using default v5_x3.0
python3 tools/build_dsp_card.py k3III_v220.zip --preset v5_x3.0 -o ./dsp_files

# Or build the lower false-positive balanced preset (v5_x2.5)
python3 tools/build_dsp_card.py k3III_v220.zip --preset v5_x2.5 -o ./dsp_files
```

| Preset | Profile | 79-Shot TP | 600 Hard-Neg FP | WIDER Face (`w≥8%`) | COCO Head / Cat / Dog |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v5_x3.0`** *(Default)* | High recall (best for side-profile & downward-gaze) | **84.8%** | 14.8% | **92.5%** | 61.9% / 45.1% / 39.8% |
| **`v5_x2.5`** | Balanced (lower background false-positive rate) | 81.0% | **9.7%** | 91.1% | 53.3% / 31.5% / 28.4% |
| **`stock`** | Unmodified Pentax K-3 III v2.20 saliency weights | — | — | — | Baseline |

### Recommended Deployment: Camera Internal Storage (`I:\`)
`DspService::LoadDsp` checks `C:\` (SD card) and `I:\` (GR IV internal storage). **Copying the 3 files to internal storage `I:\` is strongly recommended** so swapping or formatting SD cards never removes DSP AF:
1. Remove the SD card from your GR IV and connect the camera to your computer via USB-C.
2. Copy `DF_EX.BIN`, `DF_ID_S.BIN`, and `DF_IP.BIN` to the **root** of the internal storage drive (`I:\`).
3. Flash GR IV v1.21 patched with **DSP Subject AF** (`GRMod_modern_dsp_af.exe` from Releases).
*(If files are missing or removed, the built-in circuit breaker safely latches off after 3 checks and falls back cleanly to stock AF + FotoNation with zero hang.)*

[English](README.md) | [简体中文](README_CN.md)

[![Platform: Socionext Milbeaut M10V](https://img.shields.io/badge/Platform-Socionext%20Milbeaut%20M10V-007acc.svg)](#)
[![Target Firmware: GR IV v1.21 (GRMod) / v1.20 (Legacy)](https://img.shields.io/badge/Target%20Firmware-GR%20IV%20v1.21%20(GRMod)%20%7C%20v1.20%20(Legacy)-green.svg)](#)
[![Architecture: ARM Cortex-A7 + CEVA-XM4 DSP](https://img.shields.io/badge/Architecture-ARMv7%20%2B%20CEVA--XM4%20DSP-orange.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#)

### Repository Structure

- `src/dsp_ai/` — K-3 III `06_DSP.bin` slicer (`dsp_splitter.py`), verified 728-byte descriptor (`k3_desc.bin`), mean/std tensors, and legacy standalone v1.0.0–v1.2.19 ARM code-cave patchers.
- `docs/` & `docs/release-notes/` — Architecture notes, root-cause investigations, and chronological release notes (`v1.0.3`–`v1.2.18`).
- `tests/` — Offline Unicorn / static verification tests for the legacy patchers.
- `tools/`, `analysis/`, `archive/` — Reverse-engineering scripts, manifests, and early stage-1/2 archives.
- **Required SD Card Root Files (for both legacy builds and `GRMod-0.9.10-ceva`)**: `DF_EX.BIN` (`5,251,648` B), `DF_ID_S.BIN` (`65,536` B), `DF_IP.BIN` (`16,384` B).

Unofficial firmware research for the **Ricoh GR IV (GR4)** digital camera that unlocks the dormant on-die **CEVA-XM4 vector AI DSP co-processor** (`0x41000000`) and ports **Pentax K-3 Mark III's deep learning subject recognition neural network** onto GR IV.
---

## 1. Breakthrough: The Hardware Reality

Both the **Ricoh GR IV** and **Pentax K-3 Mark III** share the same heterogeneous imaging SoC: the **Socionext Milbeaut M10V**.

Through deep static disassembly, memory map reconstruction, and hardware peripheral auditing of production firmware binaries, we uncovered an astonishing, undocumented fact:

> **Ricoh GR IV’s physical SoC silicon contains the exact same hardware-level CEVA-CV AI DSP co-processor (physical address `0x41000000`) as the Pentax K-3 Mark III.**
>
> In fact, the Ricoh GR IV operating system (`05_RTOS.bin` @ `0x53000000`) boots up with a fully implemented DSP driver subsystem (`DspService` singleton @ `0x5398d97c` in v1.20), complete with multi-core IPC mailboxes (`DspExc`, `DspReq`, `DspSF`, `DspMtx`) and factory debug routines (`DSP_load`, `DSP_start`, `DSP_test`).
>
> However, because commercial GR IV firmware packages omitted the DSP binary partition (`06_DSP.bin`), this powerful vector neural engine was left **100% dormant and unpowered in factory firmware**.

```text
Socionext Milbeaut M10V Heterogeneous SoC
┌────────────────────────────────────────────────────────────────────────┐
│  ARM Cortex-A7 Dual-Core Host CPU (32-bit ARMv7-A @ 1.0 GHz)           │
│  ├── eSOL T-Kernel RTOS [0x53000000] (ISP / LiveView / AF / UI)        │
│  └── Linux 4.9 Kernel   [0x013ea7e0] (Networking / PTP / Storage)      │
├────────────────────────────────────────────────────────────────────────┤
│  CEVA-CV Vector AI DSP Co-Processor [0x41000000] (512-bit SIMD / VLIW) │
│  ├── Physical MMU Window: 0x41000000 (8 MB Strong-Order Shared)       │
│  ├── DF_EX.BIN   (0x52100000, 5,251,648 B) — CEVA-CV Core + 1.14MB CNN│
│  │   ├── Chunk 0 (0x52100000, 4,112,384 B) — CEVA-CV Vector Math Core  │
│  │   └── Chunk 1 (0x52960000, 1,139,232 B) — K-3 III Deep CNN Weights │
│  ├── DF_ID_S.BIN (0x524ec000,    65,536 B) — CNN Model Weights Table   │
│  └── DF_IP.BIN   (0x524fc000,    16,384 B) — Reset & Boot Vectors      │
└────────────────────────────────────────────────────────────────────────┘
```

The mathematical proof:
$$0x3EC000\text{ (DF\_EX Core)} + 0x116220\text{ (DF\_EX Weights)} = 0x502220\text{ (5,251,648 bytes)}$$
$$\text{Total DSP Footprint: } 0x502220 + 0x10000\text{ (DF\_ID\_S)} + 0x4000\text{ (DF\_IP)} = 5,333,568\text{ bytes}$$
This matches the exact byte allocation reconstructed and validated against the Pentax K-3 Mark III DSP firmware sections and weights.

---

## 2. Project Architecture & Stages

```text
                  ┌──────────────────────────────────────────────┐
                  │ Stage 1: DSP Slicing & Chunk Extraction      │
                  │   06_DSP.bin -> DF_EX / DF_ID_S / DF_IP      │
                  │   Embeds 1.14 MB K-3 III CNN weights         │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ Stage 2: Autonomous Boot-Time Awakening      │
                  │   Hook @ 0x53676ab8 -> Code Cave 0x53000d60  │
                  │   LoadDsp('C') -> Start()                    │
                  │   Output: fwdc248b_stage2_dsp_wake.bin       │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ Stage 3: True Hybrid AI AF & Memory Guard    │
                  │   • Native FotoNation LibAHFD (60fps Face/Eye)│
                  │   • CEVA-XM4 CNN Deep Learning Fallback      │
                  │   • Zero-Collision DDR Buffer @ 0x52b00000   │
                  │   • Fix 2s Boot Freeze & Top-Left False Box  │
                  │   • Output: fwdc248b_stage3_ai_track.bin     │
                  └──────────────────────────────────────────────┘
```

### Stage 1: Payload Slicing & Chunk Formatting (`dsp_splitter.py`)
- Slices K-3 III's `06_DSP.bin` and deep learning neural weights into the 3-file structure expected by GR4's `DspService::LoadDsp`:
  - `DF_EX.BIN` (5,251,648 bytes): Chunk 0 (CEVA-CV core, 4,112,384 B @ `0x52100000`) + Chunk 1 (1,139,232 B K-3 III CNN weights: 677,824 B backbone weights @ `0x52960000` + 461,408 B head weights @ `0x52a057c0`).
  - `DF_ID_S.BIN` (65,536 bytes): 64 KB constant neural weights loaded to `0x524ec000`.
  - `DF_IP.BIN` (16,384 bytes): 16 KB instruction reset entry vectors loaded to `0x524fc000`.
- Passes 100% byte-perfect reconstruction test verified by [`verify_dsp_payload.py`](src/dsp_ai/verify_dsp_payload.py).

### Stage 2: Autonomous Boot-Time Awakening (`k3_gr4_dsp_patcher.py`, Archived)
- **Zero-UART Design**: Designed for consumer camera bodies without debug serial headers.
- Installs a trampoline at `LiveViewProcess3aContoller` (`0x53676ab8` $\to$ `b #0x53000d60`).
- Non-blocking early boot state zeroing without hanging on SD card I/O.
- Calls `DspService::LoadDsp(m_dspService, 'C', 0, 0)` and `Start()`, verified 100% stable on real hardware.

### Stage 3: True Hybrid AI Autofocus Pipeline & Memory Guard (`stage3_ai_patcher.py`, v1.2.2)
- **True Hybrid AF Architecture**:
  - **Level 1 (FotoNation Hardware Acceleration)**: Stock `LibAHFD::DetectFace` (`0x53866594`) executes first on every frame, followed by `GetResults` (`0x5386666c`). When frontal human faces/eyes are detected (`face_count > 0`), execution branches immediately to `0x538963ac` (resumes stock OSD/PDAF pipeline at 60 fps with zero latency).
  - **Level 2 (CEVA-XM4 CNN Intelligent Fallback)**: When no frontal face is detected (`face_count == 0`), execution falls through to Level 2 where CEVA-XM4 deep learning CNN automatically steps in as an intelligent fallback to identify profile faces, turned heads, distant persons, cats, dogs, or birds and guide AF tracking.
- **Zero-Collision DDR Memory Allocation**:
  - Relocated tensor working buffer `TENSOR_IN_VA` to **`0x52b00000`** (`0xbde40` = 777,792 B), situated safely >564 KB above Chunk 2 in unmanaged DDR space.
  - Preserved static CNN model weights at `MEAN_WEIGHTS_VA = 0x52960000` and `HEAD_WEIGHTS_VA = 0x52a057c0`, completely eliminating DMA memory overwrite and maintaining 100% backward compatibility with existing SD card files.
- **Elimination of Boot Freeze & Hang**:
  - Removed blocking `DspService::Test` call that hung on `tk_wai_flg(0x3f0000, 0)`. The hook safely yields the remainder of the load frame (`b .ai_done`), allowing the DSP hardware to complete its CRT0 sequence cleanly.
- **Elimination of False Boot-Time Top-Left 1/4 Box**:
  - Correctly populates both `eye1` (`+0x10`) and `eye2` (`+0x20`) bounding boxes relative to detected subjects. Unregistered cold-boot frames leave `face_count = 0`, entirely preventing transient `(0, 0)` false box artifacts.
- **Completed AHIP Ring Frame Dequeue**:
  - Reads active completed YUV420 frame from `*(*(0x55081350 + 0x424))` (Y @ `+0x04`, U @ `+0x08`, V @ `+0x0c`, fallback `*(*(0x55081350 + 0x434))`).
- **ARM D-Cache Invalidation & Flush**:
  - Calls `InvalidateDataCache` (`0x538f0454`) on the completed DMA slot before CPU downsampling, and `FlushDataCache` (`0x538f04c4`) before DSP DMA read.
- **Aspect-Ratio-Aware Downsampler**:
  - Resamples any aspect ratio (3:2, 4:3, 16:9, 1:1) using `[r4, #0xfc]` (`fd_w`) and `[r4, #0xfe]` (`fd_h`).
- **$C^0$-Continuous $2.0\times$ Backlit Shadow Recovery**:
  - Smooth contrast curve ($Y < 48 \to 2Y$, $48 \le Y < 144 \to 72 + Y/2$, $Y \ge 144 \to Y$) preventing crushed backlit faces from disappearing.

---

## 3. Quick Start: Flashing & Usage

> [!IMPORTANT]
> **No disassembly, no soldering, and no UART debug cable required.**
> The entire modification runs 100% autonomously on camera power-on and is flashable via Ricoh's official SD card firmware updater.

### Step 1: Prepare SD Card Files
1. Format an SD Card with **FAT32**.
2. Copy the three DSP runtime binaries to the **SD card root (`C:\`)**:
   - `DF_EX.BIN` (5,251,648 bytes)
   - `DF_ID_S.BIN` (65,536 bytes)
   - `DF_IP.BIN` (16,384 bytes)
3. Copy the patched firmware image to the **SD card root** as `fwdc248b.bin`:
   - Flash Stage 3 full AI tracking firmware `output/fwdc248b_stage3_ai_track.bin` (or `output/fwdc248b.bin`).

Your SD card root directory will look like:
```text
SD Card Root (C:\)
├── fwdc248b.bin       (39,109,096 B [Stage 3 v1.2.1 Hybrid AF])
├── DF_EX.BIN          ( 5,251,648 B - CEVA-CV Execution partition + 1.14MB CNN weights)
├── DF_ID_S.BIN        (    65,536 B - Neural Network configuration table)
└── DF_IP.BIN          (    16,384 B - Reset vector table)
```

> [!NOTE]
> If you previously installed v1.2.0, the three `DF_*.BIN` files on your SD card are **identical and 100% compatible**. You only need to copy the new `fwdc248b.bin` to update!

### Step 2: Flashing Firmware
1. Insert the SD card into your Ricoh GR IV with a fully charged battery (at least 80%).
2. While holding down the **`DISP`** (or **`MENU`**) button, turn the camera **ON**.
3. The official firmware update screen will appear, showing the current version and target version (`v1.20`).
4. Select **Yes** to execute the update. Wait for the progress bar to reach 100% and restart.

### Step 3: Experience Hybrid AI Autofocus
- Turn on the camera:
  - When shooting human subjects facing forward, the official FotoNation engine locks onto faces and eyes with 60 fps zero-latency hardware tracking.
  - When the subject turns around, looks down, wears a mask, or moves into profile—or when tracking birds, cats, or dogs—the CEVA-XM4 CNN instantly engages to maintain autofocus lock across the scene.

---

## 4. Safety, Brick-Prevention & Emergency Recovery Guide

### Emergency Recovery (If Camera Fails to Boot Normally)
> [!TIP]
> **Your camera is NOT permanently bricked!**
> This project **never touches** the bootloader partitions (`00_BOOTPARA.bin` through `04_BOOT.bin` / IPL).
> The camera's built-in emergency recovery mode runs from the boot ROM / IPL before RTOS executes. Even if the RTOS image hangs, the bootloader update mode remains 100% operational.

**Unbricking Steps:**
1. **Power Off**: If the camera is unresponsive, remove the battery for 10 seconds and reinsert.
2. **Prepare SD Card**: Place the official unmodified `fwdc248b.bin` (v1.20 stock firmware) or `fwdc248b_stage2_dsp_wake.bin` on the root of your SD card (named `fwdc248b.bin`).
3. **Trigger Hardware Update Mode**:
   - Make sure the camera is completely OFF.
   - **Press and hold the `MENU` (or `DISP`) button**.
   - While continuing to hold `MENU` / `DISP`, press the **Power** button.
   - The camera will bypass RTOS and launch the official `Firmware Update` screen directly.
   - Select **Yes** to flash back clean firmware and restore normal operation!

---

## 5. Repository Layout

```text
.
├── analysis/
│   ├── dsp_stage3_manifest.json     # Release manifest for AI-AF build
│   ├── rtos_decompilation_audit.md  # Comprehensive GR4 RTOS reverse engineering audit
│   └── shellcmd_symbols.csv         # Verified RTOS shell symbols
├── archive/
│   └── stage2/                      # Archived Stage 2 early boot-wake proof-of-concept
│       ├── build_dsp_firmware.py
│       ├── dsp_wake_manifest.json
│       ├── FEAT_DSP_AI_WAKE.md
│       ├── k3_gr4_dsp_patcher.py
│       └── verify_dsp_patch.py
├── docs/
│   ├── GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md  # Final Batch v6-v8 hardware report & termination verdict
│   ├── FEAT_DSP_STAGE3_AI_TRACK.md  # Detailed AI-AF technical whitepaper
│   ├── FEAT_K3_AF_PORT.md           # Pentax K-3 III to GR4 AF porting audit
│   └── release-notes/               # Chronological release notes (v1.0.3-v1.2.18)
├── src/
│   └── dsp_ai/
│       ├── build_firmware.py        # Master firmware packager & container rebuilder
│       ├── build_stage3_firmware.py # Core Stage 3 container builder
│       ├── stage3_ai_patcher.py     # Hybrid AF ARM assembly code cave generator
│       ├── dsp_splitter.py          # 06_DSP.bin -> DF_EX / DF_ID_S / DF_IP extractor
│       ├── verify_dsp_payload.py    # Byte-perfect payload reconstruction verifier
│       ├── k3_desc.bin              # Extracted DeepLearningService descriptor (728 B)
│       ├── k3_mean.bin              # Extracted channel mean normalization table (9,408 B)
│       └── k3_std.bin               # Extracted channel std normalization table (9,408 B)
├── tools/
│   ├── fw_container.py              # LZSS container unpacker, repacker & word-sum solver
│   ├── rtos_analyzer.py             # RTOS xref & symbol parser
│   └── linux_analyzer.py            # Linux rootfs analyzer
└── README.md
```

---

## 6. Building from Source

### Prerequisites
- Python 3.10+
- `capstone` (`pip install capstone`)
- Official Ricoh GR IV v1.20 firmware (`fwdc248b.bin`) placed in `firmware/official/v1.20/` (or `C:\Users\SYZ\Downloads\gr4_v120\`)
- Official Pentax K-3 Mark III v2.20 section `06_DSP.bin` placed in `firmware/reference/k3iii_v220/unpacked/sections/`

### Build Command
```bash
# Slices DSP partitions, embeds AI model tables, compiles code cave, and builds flashable container:
python src/dsp_ai/build_firmware.py
```

Output:
```text
======================================================================
Ricoh GR IV Hybrid AI Live View Tracking Firmware Rebuilder (v1.2.1)
Baseline: Official Ricoh GR IV Firmware v1.20
======================================================================

[Step 1/4] Verifying staged SD card DSP binaries...
[1/3] Reading source 06_DSP.bin, 05_RTOS.bin, and generated binaries...
[2/3] Validating DF_EX.BIN chunk parser conformity against 0x53965ff8...
[3/3] Reconstructing DSP memory 0x52100000..0x52500000 & CNN Weights 0x52960000..0x52a76220...
[+] PASS: 100% byte-perfect reconstruction verified across all 5,333,536 bytes.
    - DF_EX.BIN Chunk 0 matches 06_DSP.bin[0x000000..0x3ec000] -> 0x52100000
    - DF_EX.BIN Chunk 1 matches K-3 III CNN Weights (1,139,232 B) -> 0x52960000
    - DF_ID_S.BIN       matches 06_DSP.bin[0x3ec000..0x3fc000] -> 0x524ec000
    - DF_IP.BIN         matches 06_DSP.bin[0x3fc000..0x400000] -> 0x524fc000
  [+] All 3 SD card binaries verified in output/sd_card

[Step 2/4] Decoding official firmware container baseline: d:\Ricoh GR4 firmware Mod\firmware\official\v1.20\fwdc248b.bin...
  -> Official v1.20 payload decoded: 69,632,740 bytes

[Step 3/4] Splicing Stage 3 Dual Caves, Trampolines & AI Tables...
  [+] Hook 1 (Boot Wakeup): 84 B Cave @ VA 0x53000d60, Hook @ VA 0x53676ab8
  [+] Hook 2 (LiveView AI): 1604 B Cave @ VA 0x53000e00, Hook @ VA 0x5389639c
  [+] Embedded Desc Table (728 B) @ VA 0x53001600
  [+] Embedded Mean Table (9408 B) @ VA 0x54212890
  [+] Embedded Std Table  (9408 B) @ VA 0x5424e9d0
[*] Rezeroing 32-bit payload checksum word...
  [+] Payload word_sum == 0 validated successfully.

[Step 4/4] Rebuilding flashable container with LZSS framing...
  -> Modified payload bytes: 20461
  [+] Written Stage 3 preserved binary: output/fwdc248b_stage3_ai_track.bin (39,109,096 bytes)
  [+] Written active flashable binary:  output/fwdc248b.bin (39,109,096 bytes)

[*] Executing round-trip container verification...
  [+] Round-trip container verification PASSED! Dual word-sums == 0.
```

---

## 7. Technical Cross-Reference (GR IV v1.20 Baseline)

| Function / Component | Virtual Address (VA) | Purpose |
| :--- | :--- | :--- |
| `LiveViewProcess3aContoller` | `0x53676ab8` | Hook 1 entry for one-time boot status initialization (`b #0x53000d60`) |
| Cave 1 (Boot Init) | `0x53000d60` | 84-byte non-blocking APCS frame reconstruction + status zeroing |
| `FaceDetectionService::Task` | `0x5389639c` | Hook 2 site for continuous per-frame LiveView Hybrid AI AF (`b #0x53000e00`) |
| Cave 2 (Hybrid AI AF) | `0x53000e00` | 1,604-byte execution engine (Native FotoNation + CEVA-XM4 CNN fallback) |
| Embedded Desc Table | `0x53001600` | 728-byte neural descriptor table relocated safely to `0x53001600` (444 B margin from Cave 2) |
| Native `LibAHFD::DetectFace` | `0x53866594` | Camera-native FotoNation hardware face detection (called first on every frame) |
| `FdLibraryService::GetResults` | `0x5386666c` | Converts FotoNation detected faces and updates `[FdLibraryService, #0x30]` (`face_count`) |
| Stock OSD/PDAF Resume | `0x538963ac` | Resume address after `face_count > 0` or AI detection (`UpdateFaceDetectionResult` @ 60 fps) |
| Completed AHIP Ring | `*(*(0x55081350 + 0x424))` | Descriptor dequeued by `AhipService::WaitFrame` (`+0x04` Y, `+0x08` U, `+0x0c` V) |
| `InvalidateDataCache` | `0x538f0454` | Invalidates CPU L1/L2 data cache before reading frame buffer |
| `FlushDataCache` | `0x538f04c4` | Flushes CPU data cache after writing RGB tensor before DSP DMA |
| `DspFactory::GetDspService()` | `0x5398d97c` | Retrieves CEVA-CV `DspService` singleton pointer |
| `DspService::LoadDsp` | `0x5398ee0c` | Loads `DF_EX.BIN`, `DF_ID_S.BIN`, `DF_IP.BIN` from SD card root (Drive `C:\`) |
| `DspService::Start` | `0x5398e2b0` | Deasserts DSP reset, starts execution at `0x52100000` |
| `DspService::SendMessage` | `0x5398e45c` | Dispatches Message ID 4 (Inference request) |
| `DspService::WaitMessage` | `0x5398e778` | Awaits tensor inference completion (timeout 5000 ms Watchdog) |
| `m_DetectedFaceResult` | `[FaceDetectionService, #0x78]` | Array of 100-byte face structures (`x, y, w, h, eye1, eye2, mouth, score`) |
| `FdLibraryService` | `[FaceDetectionService, #0x38]` | Subsystem holding detected face count @ `+0x30` |
| `UpdateFaceDetectionResult` | `0x53895af4` | Submits face/eye coordinates to LCD OSD display task & AF engine |
| `TENSOR_IN_VA` (`work_buf`) | `0x52b00000` | Relocated input tensor buffer (777,792 B), 0 byte collision with static weights |
| `TENSOR_OUT_VA` | `0x52b02a00` | Heatmap output buffer (`work_buf + 0x2a00`, 3-channel int16 56x56, stride 64) with D-Cache invalidate |
| `MEAN_WEIGHTS_VA` | `0x52960000` | Chunk 1 static CNN backbone weights (677,824 B) |
| `HEAD_WEIGHTS_VA` | `0x52a057c0` | Chunk 2 static CNN head classification weights (461,408 B) |

---

## 8. Release Changelog

### v1.2.5 (Current Release)
- **TENSOR_OUT_VA Heatmap Offset Alignment (Face/Cat Recognition Fix)**:
  - Corrected output heatmap address to `0x52b02a00` (`work_buf + 0x2a00`). In v1.2.4, an erroneous offset of `0x52b09a00` (+28 KB) caused the peak finder to scan uninitialized zero memory, permanently suppressing detections.
- **5000 ms IPC Watchdog Timeout (Queue Slot Leak Fix)**:
  - Aligned IPC timeout with Pentax K-3 III official watchdog standard (`movw r3, #0x1388` / `movw r2, #0x1388`, 5000 ms). Eliminates transient 100 ms timeouts that leaked `DspService` slots and locked the queue after 6 frames.
- **Binary Checksum**: `fwdc248b.bin` (39,109,096 bytes, SHA-256: `91603cfdb046c9377136f905bdd71ded756e98b46801aa9f02fcc975c4e81a64`).

### v1.2.4
- **On-Demand `DspService` Instantiation (Root Cause Fix)**:
  - Discovered that Ricoh commercial firmware omits DSP partition initialization, leaving `[0x553a3164]` permanently NULL (`0`). In Cave 2, instruction 4 tested `m_dspService == 0` and unconditionally jumped to `clear_and_exit` on frame 1 to infinity!
  - Cave 2 now dynamically calls `DspFactory::CreateDspService(this, 0)` (`0x5398d8fc`) on frame 1, instantiating `DspService`, constructing `DspMtx`, `DspSF`, `DspReq`, `DspExc`, and mounting queues.
- **Persistent Dual-Box Visual Telemetry**:
  - **Top-Left Box (`x=40, y=40, score=88`)**: Persistent indicator signaling that `DspService` is alive, but `LoadDsp` failed to read `DF_*.BIN` from SD card or internal flash (prompts user to check FAT32 formatting and root directory placement).
  - **Lower-Right Heartbeat Box (`x=240, y=140, score=99`)**: Confirms DSP loaded, AHIP frames dequeue, and IPC `WaitMessage` succeeds.
  - **Dynamic AI Tracking Box**: Neural network detects human faces, cat faces, dog faces, and profile poses.
- **Binary Checksum**: `fwdc248b.bin` (39,109,096 bytes, SHA-256: `3bfb04641408c8da788665719528572b6ce78a2486ae6f948c23ff47dc139c1a`).

### v1.2.3
- **Pure K-3 III Deep Learning Exclusive AF (FotoNation Bypass)**:
  - Bypassed stock `LibAHFD::DetectFace` (`0x53866594`) to eliminate false-positive confusion.
  - Added diagnostic lower-right heartbeat box.

### v1.2.2
- **Deep Firmware Audit & Cave Boundary Hardening**:
  - Relocated `Embedded Desc Table` from `0x53001440` to **`0x53001600`**, expanding Cave 2 safety headroom from 32 bytes to **444 clean zero bytes** (`0x53000e00 + 1604 B = 0x53001444 .. 0x53001600`), completely eliminating any risk of descriptor collision or literal pool corruption.
- **Level 1 $\to$ Level 2 Hybrid Fallback Logic Hardening**:
  - Resolved the `LibAHFD::DetectFace` return code short-circuit bug: `DetectFace` (`0x53866594`) returns `r0 == 0` on every normal frame (`AHFD_OK`), regardless of whether faces are present.
  - Cave 2 now calls `FdLibraryService::GetResults` (`0x5386666c`) and explicitly tests converted `[FdLibraryService, #0x30]` (`face_count > 0`). Only when genuine frontal faces are detected does it branch to stock tracking; when `face_count == 0`, it deterministically falls through to Level 2 (CEVA-XM4 CNN).
- **Binary Checksum**: `fwdc248b.bin` (39,109,096 bytes, SHA-256: `49ea52a5620c89a59f03cbd79e38bc70dda0a281bdc1dad59c0621d5e1ce8cbf`).

### v1.2.1
- **True Pentax K-3 III Hybrid AF Architecture**:
  - Integrated native FotoNation `LibAHFD::DetectFace` (`0x53866594`) with CEVA-XM4 CNN deep learning fallback.
- **Elimination of DDR Weight Clobber (`work_buf` Relocation)**:
  - Relocated `TENSOR_IN_VA` to `0x52b00000`, eliminating the 646 KB memory overlap that previously overwrote static model weights at `0x52960000`.
- **Elimination of Fatal 2-Second Boot Hang in `DspService::Test`**:
  - Removed infinite blocking call `tk_wai_flg(0x3f0000, 0)` from Cave 2.
- **Elimination of False Boot-Time Top-Left 1/4 Box**:
  - Populates both `eye1` (`+0x10`) and `eye2` (`+0x20`) within the face bounding box.
- **Ahip Driver Base Correction**: Corrected `AHIP_DRV_BASE_VA` to `0x55081350`.
- **Binary Checksum**: `fwdc248b.bin` (39,109,096 bytes, SHA-256: `15bcb7fb254f6c42f5d50c33b6505f7887d422b0f6c1d65c70577363edf1d1c3`).

### v1.2.0
- **Official Ricoh GR IV v1.20 Firmware Baseline Rebase**:
  - Rebased onto official v1.20 `fwdc248b.bin` (`7563d7e462f0c53b6ab2fbab7cdfbbb57151a41192ee82f4f3a2108f9d77650d`).
  - Accommodated expanded `.data` section (+0x1080 bytes) and adjusted symbol tables.
- **DSP Loader Return Value Fix**: Corrected success condition from `beq` to `bne` for `DspService::LoadDsp`.

### v1.0.9
- **Completed AHIP Ring Frame Extraction & D-Cache Invalidation**: Reads active completed frame descriptor `*(*(0x55080350 + 0x424))` dequeued by `AhipService::WaitFrame`.
- **Aspect-Ratio-Aware Downsampler (3:2, 4:3, 16:9, 1:1)**: Dynamically scales based on `[r4, #0xfc]` and `[r4, #0xfe]`.
- **$C^0$-Continuous $2.0\times$ Backlit Shadow Recovery**: Smooth contrast curve doubling shadow face contrast.
- **Head-Priority Scanning & Dynamic Box Sizing**: Prioritizes Head ($Ch1$) over Body ($Ch2$).

---

## 9. Disclaimer & License

- **Disclaimer**: This is an independent reverse engineering research project for educational and technical exploration. Firmware modification carries inherent risks. While extensive safeguards (dual word-sum verification, memory range bounds checks, safe fallback branches) have been implemented, the authors assume no liability for camera malfunctions.
- **Copyright Notice**: This repository contains original disassembly tools, patch scripts, and mathematical specifications. It does not distribute proprietary binary firmware copyrighted by Ricoh Imaging Company, Ltd. Users must provide their own legally acquired firmware files.
- **License**: MIT License. See [LICENSE](LICENSE) for details.
