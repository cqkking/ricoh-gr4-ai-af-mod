# v1.3.0-dsp-p35-v5x3 — GR IV v1.21 CEVA-XM4 Hardware DSP Subject Recognition AF

- **Upstream PR**: [Maxwooow/Ricoh-GRMod#98](https://github.com/Maxwooow/Ricoh-GRMod/pull/98)
- **Target Camera / Firmware**: Ricoh GR IV (v1.21)
- **Detection Styles**: `People & Pets (Rec)` (`v5_x3.0`), `Balanced` (`v5_x2.5`), `Pentax Stock` (`stock`)

## Highlights

1. **GRMod-Native One-Click Setup (`GRMod_modern_dsp_af.exe`)**:
   - Toggle **Subject Recognition (Hardware DSP)** ON to reveal the built-in 3-file generator inside the feature capsule.
   - Downloads official Pentax K-3 Mark III v2.20 directly from Ricoh's site (SHA-256 verified), slices `DF_EX.BIN`, `DF_ID_S.BIN`, and `DF_IP.BIN` locally, injects open-source retrained INT16 Blob 1 weights, and writes directly to **GR IV internal storage `I:\` root** (recommended — remove SD card, connect USB-C) or SD card root.
2. **Phase 3.5 CEVA-XM4 Hardware DSP Runtime**:
   - Wakes the GR IV's built-in CEVA-XM4 DSP on Socionext Milbeaut M10V to run 56×38 subject detection in Auto-area AF (without hijacking Tracking AF or Continuous AF).
   - Spatial hysteresis + confidence-gated 1-frame fast acquire (`v5_x3.0` / `v5_x2.5` retrained INT16 Blob 1 U-Net, 334,147 params).
3. **Missing-File / Removed-SD Circuit Breaker**:
   - Exponential backoff (50 → 150 runs) and clean latch-off (`0xffffffffu`) after 3 consecutive `DF_*.BIN` load failures, automatically falling back to stock AF with zero half-press hangs.
4. **Minimal LiveView OSD Status Badge**:
   - Native `AsciiView` corner badge (`x=468, y=10`): briefly shows `DSP` (~4 s) when loaded and ready, or persistently shows `NO DSP` when tripped.
5. **Zero Copyrighted Binaries in Repo**:
   - Only open-source retrained weights (`weights/`) and the zero-dependency Python 3 builder (`tools/build_dsp_card.py`) are hosted in this repository.
