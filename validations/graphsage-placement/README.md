# GraphSAGE placement

Each request compiles a WSE-3 layout and starts a single physical runtime.
The launcher checks the release digest and compiler archive before staging,
inventories linked ELF sections below 44 KiB before launch, and replays raw
outputs on the controller. The static check leaves the dynamic stack unmeasured.
The watcher records the two remote jobs separately.

The products case holds 32 contiguous source dictionaries for RCM window 4789.
Each frame sends 71,680 feature words including self, launches one forward
and reads 18,720 words including clocks. Initial row offsets, indices, degree
reciprocals and classifier uploads are recorded separately. Compare the full
blocking interval with the repack experiment only after identifying the
change in setup and the high-reuse window. Four blocks each contain original,
half and restored inputs. Predictions must match FP64. Original logits must
match the archived simulator digest for all 47 classes.

Use the manifest at its trigger revision. From the root, run the offline
checks and use the same case and release arguments as the run step for
replay. Set RESULT to the extracted output directory.

```sh
unset UV_PROJECT_ENVIRONMENT
uv run --locked --group dev -m csl_validation check --family graphsage-placement
uv run --locked --group dev python validations/graphsage-placement/launch.py replay "$CASE" \
    --release "$PIN" --build "$RESULT/compile/build.json" --out "$RESULT/run"
```

For Cora the full checkpoint and node map are the ones used by the 512 PE
row-order control. Cases a and b preserve seed 43 and the 105-edge helper.
They replace the row collective with per-owner sparse dictionaries. A sends
8, 8 and 8 lanes. B sends 16 and 7. Each takes three original, half,
restored blocks. The first projection also changes vector width and how
often it traverses the sparse inputs. The readback checks every layer,
traffic, zero collective counts, split volume and predicted class.

The cut planner assigns at most 12 neighbors per copy. Copies occupy
contiguous horizontal chains. Cases p512 and p256 have an internal barrier.
Case d512 uses distinct receive counters, buffers and asynchronous dispatch
for the two generations. Each cut case runs three blocks of original,
half and independently rescaled nonzero values. Compare the original and
half samples with the earlier arms, and use the third input to check support
reuse. The planner reuses the supplied seed 7 layouts with compacted local slots.
No cycle result here measures training, host service for Cora, or a full
products graph. The primary Cora endpoint is the maximum PE interval from
entry-barrier release to completion. A new image uses a separate runtime.

For products prod4, a 64-word input FIFO and a loopback route decouple
arriving sums from the row loop. Compare the complete path with direct
reception. The route, queues and microthread scheduling also differ.

## Strong scaling and whole-graph inference

Use scale_launch.py and scale_cases.json for the new requests in
requests/graphsage-placement/scale. Replay with the same arguments as
launch.py above. The release binds the two launchers, staged files and CSL.
The unchanged cut/src handles p1024 and p3072. The other cases share
scale/src. Cases b3072, r3072 and s3072 use one grid to compare ordered
block reception, arrival-order block reception and accumulation from
fabric. Case t3072 changes the grid and the reduction tree together.
All six Cora cases check three blocks of three inputs. The arrival-order
variants record differences between repeats and require FP64 tolerances
and exact classes on every invocation. The ordered cases additionally
require identical repeats.

The a256 and a512 definitions use the pinned arxiv-whole-p32 input.
Both layers run in one launch with nine active hidden components.
Input verification uses bounded rectangular transfers. Readback includes
the hidden states and all 40 logits, checked on every original vertex,
as well as completion counters and clocks on every PE. The maximum PE
interval excludes setup, entry synchronization and host transfers.
A case definition does not imply that a request ran.
