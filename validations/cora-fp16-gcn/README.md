# Packed-Wavelet FP16 Full-Cora GCN Inference (`cora-fp16-gcn`)

Two-layer full-Cora GCN (`1433 -> 16 -> 7`, output padded to `O = 8`) compiled to WSE-3 native CSL using packed-wavelet FP16 (`2 × f16` per 32-bit fabric wavelet, `@fmach`/`@fmulh`/`@faddh` in 1 tile pass per layer) across 4 PE grid geometries (`c8r16` 128 PE, `c16r16` 256 PE, `c16r32` 512 PE swap, `c16r64` 1024 PE swap).

## Verification Contract
- Inputs and independent E233 FP64 references are SHA-256 pinned in each `cases/<case>/meta.json`.
- Hardware execution runs `1` warmup invocation followed by `5` timed invocations of `f_run()` on a resident wafer image.
- Pass criteria on all `2,708` vertices:
  - `stats[:, 0] == 0x600d`
  - padded class column 7 is identically `0.0`
  - `argmax_mismatches_vs_fp64 == 0`
  - `validation_correct == 402`
