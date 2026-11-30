# Per-layer cycles for the resident full-Cora Tungsten kernel

One CS-3 runtime uses the 16 × 32 placement and original features from request
`tungsten-cora-all-pe-completion-c16r32-20261125-r001`. The model, eight-lane
tiles, exchanged vertex owners, split hub, entry barrier and completion
protocol are identical. Each PE snapshots its local 48-bit counter at entry
after the barrier, after all first-layer tiles have stored their pre-activations,
and after the second layer has stored its logits. The ReLU guard in the
second-layer projection belongs to the second interval. Each interval includes
the communication and waits within that layer.

The worker issues one warmup followed by five original-input calls. Every call
checks all 512 epoch/coordinate witnesses, FP32 outputs and work counters
against the original reference. Diagnostics are transferred after completion.
`layers.csv` contains one row per epoch and coordinate, with the two durations
and the independently subtracted start-to-stop duration. `audit.json` gives
each layer's maximum and the layer split on the PE with the largest total.
Ties in that summary select the first PE in row-major order.
