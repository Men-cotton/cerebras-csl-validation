# 2D Column-Sharded Resident Full-Cora GCN Training (`cora-sharded-training`)

Full-Cora (`2,708` nodes, `13,264` edges, `1433 -> 16 -> 7`, `50` resident full-batch SGD epochs with `lr = 100.0`) implemented in native CSL with 2D column-sharded sparse features/weights (`FW = 90` at `C = 16`), 1D column-only Allreduce for `G0`, and 2D Allreduce for `G1 + loss`:

- **T1 (`A(XW0) + X^T(A^T D0)`)**: general symmetric-graph formulation reusing `A^T = A` across all four forward/backward graph propagations.
- **T2 (Factor-Collapsed `(AX)W0 + (AX)^T D0`)**: transductive sparse factor collapse precomputing `AX_c`, eliminating Layer-1 forward and backward `mp` exchanges and CSR aggregations.

## SRAM Boundaries (44 KiB = `45,056 B` ceiling)
- `c16r16` (`256 PE`): overflows PE `.bss` at link time (not admitted).
- `c16r32` (`512 PE`): `45,472 B` (T1) / `45,312 B` (T2), slightly above `45,056 B` (not admitted unaliased).
- `c16r48` (`768 PE`): `43,376 B` (T1) / `42,688 B` (T2) (admitted).
- `c16r64` (`1,024 PE`): `39,280 B` (T1) / `38,368 B` (T2) (admitted).

## Numerical Contract
- `stats[:, 0] == 0x600d`, `stats[:, 3] == 50`
- Bitwise-identical `w1` and `loss_hist` replicas across all PEs, and bitwise-identical `w0` across rows in each column
- `max_abs_loss_err < 1e-4`, `max_abs_w0_err < 1e-4`, `max_abs_w1_err < 1e-4`, `max_abs_last_p1_err < 1e-4`
