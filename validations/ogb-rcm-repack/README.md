# Source delivery with balanced encoded lengths

This test uses the trained **final layer only** of products RCM window 4789. The frozen input supplies GPU-computed hidden features, 384 destinations, 3,170 distinct neighbors and 46,117 ordered edges. The original study chose this window for an unusually large estimated benefit from caching. One positive result here would warrant testing typical windows. It would provide no estimate of whole-graph or two-layer latency.

## What changes

The shared table holds the same 75 vectors and serves the same 15,447 edge occurrences in all three indexed modes. Each miss costs 16 FP32 words and two hit descriptors fit in one word. Sending all 32 PE prefixes together charges the longest prefix to every PE. For bank edge count `n` and hits `h`, that prefix has `16*(n-h) + ceil(h/2)` words. Balancing only edge counts left 364–537 hits per PE on the original assignment.

The planner exchanges whole destinations between PEs, then selects independent row prefixes for each of 12 banks. This leaves 481–484 hits and 1,440–1,442 edges on each PE. Each bank takes at most 128 edges and 1,314 of the available 2,048 payload words per PE. The shared table uses the existing 4,800-byte raw input buffer. No additional device arrays, instructions or routing resources are needed. The [local physical build](../ogb-graphsage-resident/window-cache/base/capacity.json) ends at byte 47,296. The [original launcher](../ogb-graphsage-resident/window-cache/rcm-final/appliance.py) checks the separate system archive, application load segments, known memcpy helper difference and earlier two-frame SDK capture.

| Mode | Source words | Source DMA calls | What it tests |
| --- | ---: | ---: | --- |
| dense | 739,200 | 14 | Original uncompressed control |
| hot75 | 525,182 | 130 | Original table and rectangle cost model |
| flat75 | 646,384 | 13 | Original table, assignment and selectors, one padded rectangle per bank |
| balanced | 502,416 | 13 | Reassigned rows and interleaved prefixes, one padded rectangle per bank |

These are **host-verified transfer counts**, including the table broadcast once. The balanced plan carries 499,736 live words and 2,680 padding words. All modes upload an additional 13,600 control, ID, inverse, root and target words across 28 calls per frame. The first warmup alone uploads 4,800 weight words. All modes prepack the features and rectangles outside the timed region. Reusing this plan requires stable graph structure.

## Checks and replay

From the repository root, use an unused scratch directory for outputs.

```sh
unset UV_PROJECT_ENVIRONMENT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=validations/ogb-rcm-repack
pin=$(sha256sum "$d/release-repack.json" | cut -d ' ' -f 1)
uv run --locked --group dev -m csl_validation check --family ogb-rcm-repack
uv run --locked --group dev python -B "$d/launch.py" check --release "$pin"
scratch=$(mktemp -d)
uv run --locked --group dev python -B "$d/planner.py" "$scratch/plan.json"
cmp "$d/plan.json" "$scratch/plan.json"
```

The mock test reads the H2D buffers, decodes hit descriptors and accumulates ordered rows on CPU. It compares original-ID logits against the FP64 reference, compares all original-scale output bits to the archived SDK digest, and rejects a modified plan, changed feature call count, missing stop and single-bit error. Mock clocks have no performance meaning.

With the site SDK and a full checkout containing the original simulator image, run a local SDK comparison using the same plan.

```sh
cs_python -B "$d/launch.py" simulate --release "$pin" --out "$scratch/sim"
```

The [request](../../requests/ogb-rcm-repack/ogb-products-rcm4789-repack-p32-20261211-r001.json) stages the verified system archive for one physical launch. For independent replay set `returned` to the collected `output/run` directory.

```sh
uv run --locked --group dev python -B "$d/launch.py" replay --release "$pin" \
    --out "$returned" --result "$scratch/replay.json"
cmp "$returned/replay.json" "$scratch/replay.json"
```

## How to interpret the run

One image processes a four-mode warmup, four counterbalanced blocks at full scale, four half-scale controls and four restored blocks. Within each set of four blocks, each mode occupies each position once and every directed pair of different modes occurs once as adjacent trials within a block. The summary reports medians over eight full-scale observations per mode within this single session. All 40 raw replies are retained. A new launch is required to estimate between-session variability.

Compare the blocking host interval from first upload through full readback, paired by block. The PE first-to-last interval starts after the table upload and ends before readback. Source DMA sums blocking feature and table calls. These clocks overlap. The active and edge cycles measure work on the longest individual PE and can have different maximizing PEs.

If flat75 wins over hot75, fewer calls compensated for additional padding. Comparing balanced to flat75 isolates the effect of reassigning rows and bank boundaries at fixed call count. Compare balanced against dense for net benefit. A smaller source DMA time with unchanged host time calls for checking the selector loop, per-bank synchronization and other transfers before widening the table. A gain confined to this window calls for a dispatch rule using the transfer frontier on held-out windows.
