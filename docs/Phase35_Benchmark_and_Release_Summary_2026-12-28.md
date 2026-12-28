# Ricoh GR IV v1.21 CEVA-XM4 DSP Subject AF — Phase 3.5 & QAT Training Archive (2026-12-28)

## 1. Deployed Release (`v1.3.0-dsp-p35-v5x3`)
- **Firmware Patcher**: `GRMod_modern_dsp_af.exe` (`Ricoh-GRMod` commit `a022dc4`, SHA-256: `dcdf751546af6b6786cf335d9683f9797fae301c7ad6c902b35c796f190ccef9`).
- **Weight Pack**: `v5_x3.0` (`DF_EX_v5_x3_fallback.BIN`, SHA-256: `39fb5f37abf828f2467372da749990367a692046dad23f7dba5ccdc9fcdb8e17`).
  - Alternative low-FP pack: `v5_x2.5` (`DF_EX_v5_x25.BIN`, SHA-256: `0c0bec6861e789b07311539f16be07d594cef4e9342c66d08bf7c7a013a67f82`).
- **Release URL**: https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.0-dsp-p35-v5x3

## 2. Phase 3.5 Runtime Decision Pipeline
1. **Level 1 (Built-in FotoNation)**: `LibAHFD-(Socionext M9M)-11-6-88-102` (built Oct 3, 2017, offset `0xd2c806`) on `IPU 1.1 driver v.0.7.0` (`0xd2aeb3`). Runs at 60 FPS hardware acceleration for frontal/slight-angle faces & eyes.
2. **Level 2 (CEVA-XM4 DSP Fallback)**: Only runs when `face_count == 0` in Auto-Area AF + Face Detection (~92–96ms / ~10 FPS on `56×38` active 3:2 window, 334,147 params / 652.6 KB INT16 Blob 1).
   - Single-frame gate: `b1 <= 85` (`CH1_PEAK_OTHER_MAX`) and `lcnt130 >= 3` inside `11×11` local window.
   - **Spatial Hysteresis (`scan_heatmap_k3`)**: When `LOCKED`/`COASTING`, prefers peaks within predicted lock window (`±8` rows × `±10` cols, relaxed maintain cap `b1 <= 95`), only switching to a distant peak if `best1_other <= 45` and `best1_other + 25 < loc1_other`.
3. **Level 3 (Temporal State Machine)**:
   - **Confidence-Gated Fast Acquire**: `det.score = ((256 - b1) * 1000) >> 8`. High-confidence targets (`b1 <= 35`, `score >= 860`) lock in **1 frame (~95ms)**; borderline targets (`35 < b1 <= 85`) require **2-frame confirmation (~190ms)** to block 320ms coasting ghost boxes.
   - One-Euro EMA smoothing + `coast_max_ms = 320ms`.

## 3. QAT Training Exploration & Stop-Loss (79 Real GR IV Shots + 600 Hard Negatives)
| Model | Front (17) | Side/Back (27) | Pet (35) | Total TP (79) | WrongLoc | 600 Hard-Neg FP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `k3_stock` | 6/17 | 3/27 | 10/35 | 24.1% (19/79) | 3 | 2.8% (17/600) |
| **`v5_x2.5`** | **17/17** | 23/27 | 24/35 | 81.0% (64/79) | **1** | **9.7% (58/600)** |
| **`v5_x3.0` (Released)** | **17/17** | **24/27** | **26/35** | **84.8% (67/79)** | 3 | 14.8% (89/600) |
| `v6.1` | — | — | — | 83.5% | — | 15.8% |
| `v6.2` | — | — | — | 64.6%–75.9% | — | 7.8%–10.0% |
| `v7` (best @ `3.0x`) | — | — | — | 78.5% (62/79) | 7 | 12.5% |

## 4. Public Dataset Benchmark vs. Panasonic Lumix S5 (`lumix-s5-ai-af-models` v1.2.0-beta)
| Dataset (n) | `k3_stock` (56×38) | `v5_x2.5` (56×38) | `v5_x3.0` (56×38) | Lumix S5 Specialist (384×256) |
| :--- | :--- | :--- | :--- | :--- |
| WIDER FACE val (600) | 22.5% | 74.7% | **78.8%** | 74.7% (`HUMAN_EYE`) / 58.5% (`ALL`) |
| WIDER FACE `w≥8%` (280) | 40.4% | 91.1% | **92.5%** | — |
| COCO val2017 Head (1000) | 11.6% | 53.3% | **61.9%** | 61.3% (`HUMAN_EYE`, clear) |
| COCO val2017 Person (1000) | 12.6% | 45.2% | **53.3%** | 70.2% (`HUMAN_EYE`) / 75.6% (`ALL` VOC) |
| COCO val2017 Cat (184) | 4.3% | 31.5% | **45.1%** | 84.6% (`WILDLIFE`, clear) |
| COCO val2017 Dog (176) | 3.4% | 28.4% | **39.8%** | 80.3% (`WILDLIFE`, VOC clear) |
| COCO val2017 Pure Neg FP (1000) | 1.9% | 10.0% | 17.0% | Prec 71.1%–98.6% |
