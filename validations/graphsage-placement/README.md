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
