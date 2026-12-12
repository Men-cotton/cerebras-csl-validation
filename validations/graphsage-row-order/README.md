# Row placement and packet order on the same full-Cora GraphSAGE image

Can changing the physical rows of owners reduce the longest post-entry PE interval while retaining the reduction order of each vertex? Does the order in which senders issue packets matter even at fixed routes? This study uses the original [512-PE native split](../graphsage-native-hub-pair/cases/r32-dual-entry/) with 2,708 nodes and 10,556 directed occurrences. Its trained mean GraphSAGE has two layers with ReLU and L2 normalization between them. The source, flags, 16×32 grid, entry barrier, two-hop split of node 163 (105 occurrences), counters and readback ABI are unchanged. The prior physical-size link reached byte 43,712. The existing launcher admits the new ELF inventory only below 45,056 bytes. Dynamic stack occupancy remains unmeasured.

## The intervention

An owner keeps all six slots (including padding), stays in the same column and moves as a unit. Each of the 16 columns has its own row permutation. The hub, relay and helper at column 0, rows 0–2 stay fixed. Each physical row rebuilds the 16 column-sharded feature CSR blocks for its new vertices. Every vertex retains its feature order, feature column, reduction endpoint column, incoming edge order and local or remote source indices. MP headers encode the new physical destination with offsets (4,1). Preserving the tag preserves the receive slot. No re-sorting of the graph CSR by new source row is allowed.

The offline search swaps pairs in a single column. It penalizes peak horizontal and vertical loads, vertical distance, concentrated traffic and peak local feature entries. The search rejects any shard over 215 entries. Among 12 trials with seeds 41–52 and 250,000 proposals each, choose the smallest peak X link, then peak Y link, then vertical packet-hops. Seed 43 moves 486 owner groups. The eastbound output of (0,0) must carry 85 of its 92 packets under any such permutation. This is a lower bound for horizontal peak traffic for this packet contract. The selected plan attains it. The secondary order intervention rotates each group of at most eight outgoing packets by a deterministic logical-sender offset. It moves 4,391 send positions and preserves the destinations, tags and payloads as a multiset.

| Mode | X peak | Y peak | Y packet-hops | X nonzeros per busiest PE | Peak first-four Y | Peak first-four X |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 236 | 160 | 57,710 | 215 | 127 | 26 |
| rotate | 236 | 160 | 57,710 | 215 | 90 | 26 |
| place | 85 | 63 | 24,148 | 156 | 52 | 36 |
| both | 85 | 63 | 24,148 | 156 | 37 | 26 |

These counts describe one addressed exchange tile. Every tile uses 5,232 packets and 28,892 horizontal packet-hops. Each packet has 10 words, even on the seven-channel output. All three tiles together therefore cost 2,598,060 or 1,591,200 MP word-hops. Row reduce-scatter, 46 helper word-hops per inference and barrier traffic are separate. X/Y peaks count packets on a single directed link with X-first routing. The first-four columns count only positions 0–3 of each sender. They describe logical issue ranks. Sender clocks and queue waits can differ. All plans have peak fan-in 111 packets and peak fan-out 92. Lower link counts may simply expose the same receiving PE or row synchronization bottleneck.

## Reproduce and audit

From the repository root, use a clean output directory. The release gate first replays the original SDK witnesses. The host probe independently decodes the new feature blocks, MP tags and split partial, then checks both input scales against FP64. The synthetic test uses archived and constructed arrays to exercise the return audit. It supplies no new clocks.

```sh
unset UV_PROJECT_ENVIRONMENT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=validations/graphsage-row-order
scratch=$(mktemp -d)
c++ -std=c++17 -O3 "$d/optimize.cpp" -o "$scratch/opt"
uv run --locked --group dev python "$d/plan.py" "$scratch/opt" --seed 43 > "$scratch/plan.json"
cmp "$d/selected.json" "$scratch/plan.json"
uv run --locked --group dev python "$d/host_probe.py"
uv run --locked --group dev -m csl_validation check --family graphsage-row-order
uv run --locked --group dev python "$d/validate_rows.py" "$scratch/placement"
```

For a local SDK run use the source directory at `validations/graphsage-native-hub-pair/cases/r32-dual-entry/src`. Compile layout.csl with the sdk_flags array in its case.json, replacing the historical first element with the current layout path and setting an empty build output path. Run the original paired_worker.py with that build, the new placement/case.json and an unused capture directory. Run validate_rows.py with the placement directory, --capture, --backend simulator and --output. On hardware the two steps in the [manifest](../../requests/graphsage-row-order/graphsage-row-order-c16r32-20261212-r001.json) compile once and launch once. For a collected hardware run set returned to its output/run directory.

```sh
pin=$(sha256sum "$d/selected.json" | cut -d' ' -f 1)
uv run --locked --group dev python "$d/launch.py" replay --plan "$pin" --out "$returned" --result "$scratch/replay.json"
cmp "$returned/audit.json" "$scratch/replay.json"
```

A single runtime visits base, rotate, both, place and the reverse order. Each visit uses A, half A and restored A. All 24 frames require exact counters, readbacks, ordered packet checks, agreement with the FP64 predictions and bitwise logical layer equivalence to the corresponding base frame. Base A must also match the archived simulator outputs except clocks. The primary endpoint is the maximum over local post-entry TSC differences per frame. Report first and restored A separately in each half, including the interval at the helper and the peak coordinate. Use rotate minus base and both minus place for order at fixed routes. Placement also changes sparse feature balance and assignment to barrier positions. A mixed result calls for a matched follow-up. These are within-session comparisons, with no inference of inter-session variance, host latency or isolated NoC stall cycles.
