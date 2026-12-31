# PR #98 Review Fixes, Hardware Verification & Hardening Log (2026-12-30)

This note tracks all changes made in response to upstream review feedback on [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98) and real **Ricoh GR IV (v1.21)** hardware testing.

---

## 1. Pushed to PR #98 — Commit `d2dc3cc` (Hardware Verified on GR IV v1.21)

### Blocking Fixes
1. **`Pool[8] ImageAdjustWork` relocated intact (no size reduction)**
   - Previous builds trimmed `Pool[8]` from ~18.06 MB to 15 MB, causing `AdjustManager` to reject flash partition `0xc` (`PxDfctEx.bin` + 7× `SnPlanNN.bin`, required length `0x1201c24`) and retry endlessly in `HwDpc::SetupCorrectDefectPixelsEx`.
   - Fixed by keeping `Pool[8]` at its full stock size **`0x01210000` (18.06 MB)** (`0x543cf6ac`) and relocating its base from `0x51600000` to **`0x7ed00000`** (`0x7ed00000..0x7ff10000`, 960 KB margin below `0x80000000`).
   - Carved cleanly from the tail of `Heap[14] IMAGE1` (`0x5390c3bc: movt r3, #0x2276` → `#0x2146`, `551.375 MB` → `532.375 MB`, ~3.4% reduction).
   - Verified identical L1 MMU page-table attributes (`0x14c26`, identity-mapped Normal Cacheable), indirect access via `GetPoolBase(8)`/`GetPoolSize(8)`, stock pool precedent (`Pool[2] IconBinaryData`), and untouched `Pool[9] ModifiableAdjustWork` (`0x52810000..0x52930000`).
   - `06_DSP.bin` stays at `0x52100000` to avoid relocating thousands of embedded 16-bit halfword address literals across `0x521x`–`0x523x`.

2. **`LoadDsp` failure handling & `[svc+4]` bit 1 bug**
   - Stock `LoadDsp` (`0x539903f4`) unconditionally sets `[svc+4]` bit 1 (`0x2`) at `0x539904fc–0x53990508` even when loading fails.
   - `dsp_subject_net.c` now gates strictly on `lret == 1u`, explicitly clears `[svc+4]` bit 1 on failure so `StartDsp` is never invoked on unloaded RAM, and falls back `C:` → `I:` cleanly.
   - Mirrored stock unconditional bit-1 behavior in `dsp_mock.py` and added Test 11 regression coverage.

### Real-Hardware & UX Fixes
- **Hot-plug recovery (no battery pull needed)**: Replaced permanent `0xffffffffu` failure latch with periodic ~5 s (`50` runs) hot-plug probing + one-shot `DSP_STATUS_VA` reset in `runtime.c:state_or_create()` while keeping `subj_check()` pure/read-only.
- **OSD badge update**: Renamed `DSP` / `NO DSP` → **`DSPAF`** (auto-hides after ~4 s) / **`!DSP AF`** (persistent on failure; widened box `x=458, y=10, w=78, h=20`).
- **MakerNote privacy/size**: Gated the 5,884-byte diagnostic dump (tag `0xc7a4`) **off by default** behind `AFT19_ENABLE_DSP_DUMP`.
- **microSD card-reader guidance**: On real GR IV hardware over USB-C (MTP/PTP), `.BIN` files cannot be written directly to internal storage or the SD card. Updated GRMod UI and all 8 locales to instruct users to copy the 3 `DF_*.BIN` files to the **microSD card root via a card reader**.

### Real GR IV (v1.21) Test Results (`d2dc3cc`)
- **Before fix (`7d0343f`)**: Booting without SD falsely showed `DSP`, then half-press / touch-AF froze LiveView, playback broke, and power-off required pulling the battery.
- **After fix (`d2dc3cc`)**:
  - *With microSD (`DF_EX.BIN`, `DF_ID_S.BIN`, `DF_IP.BIN`)*: `DSPAF` appears and auto-hides after ~4 s; DSP subject AF, LiveView, still capture, playback, and shutdown work cleanly.
  - *Without microSD*: `!DSP AF` displays cleanly without hangs or broken playback; hot-inserting the microSD recovers automatically on the next ~5 s probe without pulling the battery.

---

## 2. Pushed to PR #98 — Commit `d1210de` (Hardware Verified & Released as `v1.3.1-dsp-p35-hardened`)

Three additional defensive fixes requested by Maxwooow after re-checking `d2dc3cc` are implemented, verified in Unicorn, tested on real GR IV v1.21 hardware, and pushed to PR #98 (`d1210de`) (`dspaf-code.ts`: `33,408` bytes, `sha256: 2e1eaaa681133d1988f92311e0a416a85babcfc42020cde54a162726551c566c`):

1. **Bounded timeout around `StopDsp` (`0x53990344`)**: `bne 0x53990330` jumps to a small stub counting iterations in `r4` (initialized to `0` at `0x53990304`, unused until `0x539903b8`) and exits to `0x53990348` after `0x100000` polls so a crashed DSP cannot hang the camera. Normal `r3 == 0xc` exit has zero overhead.
2. **`DF_EX.BIN` chunk bounds check in `ChunkLoader` (`0x5398f7d0`)**: Before any chunk payload is read into RAM, validates `r4 != 0`, `n_chunks <= 2`, `size != 0`, chunk 0 at `0x52100000` with `size <= 0x00400000` (4 MB `Pool[3]`), and chunk >= 1 within `0x52960000..0x52b00000` using overflow-free subtraction (`size <= 0x52b00000 - addr`). Rejections clear `r4 = 0` and exit via `0x5398f860` (close & return `0`).
3. **`!DSP AF` on consecutive inference timeouts (`runtime.c`)**: `lv_badge_update()` now switches to persistent `!DSP AF` when `fail_streak >= 3` even if `loaded == 1`, and recovers back to `DSPAF` (auto-hide ~4 s) once inference succeeds again.

### Local Automated Verification
- `test_dsp_subjectaf.py`: **12/12 Unicorn tests passed** (added Test 10d for `loaded == 1` timeout-to-`!DSP AF` recovery + Test 12 for 15 `stopStub`/`chunkStub` boundary & corruption cases).
- `npm run check` (`gr3-p2`, `gr3-p3`, `gr4-120`, `gr4-121`, address tables): **pass**.
- `npm run typecheck` & GR IV v1.21 `dspModernAf` firmware build (`sha256: 3e1d7155fee1391b2bc5da9214dc443ef7d79163d54c2a4f3ef9865634dd787b`): **pass**.

---

## 3. On-Camera Test Checklist (Completed on GR IV v1.21)

To confirm peak `Heap[14] IMAGE1` headroom (-19 MB) and image adjustment data integrity at `0x7ed00000`:
- [x] Long continuous burst shooting (RAW + JPEG)
- [x] Highest movie recording mode
- [x] Multi-exposure shooting
- [x] Long exposure shooting (with dark-frame NR on/off)
- [x] Side-by-side comparison vs. stock v1.21: hot pixels and corner shading
- [x] Confirm `DSPAF` / `!DSP AF` badge behavior on card boot, card removal, and hot-plug
