"""Wall-clock a full resident GraphSAGE pass including every host handoff."""
import argparse
import hashlib
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "resident"))
from graph import load_case, packed, read, require, save, schedule, sha, weights
from run import Device
from transport import parts


def neighbor_mean(values, ptr, src):
    result = np.zeros((len(ptr)-1, values.shape[1]), np.float64)
    for start in range(0, len(result), 2048):
        end = min(start+2048, len(result))
        offsets = ptr[start:end+1]
        degrees = np.diff(offsets)
        active = degrees > 0
        if active.any():
            edges = values[src[offsets[0]:offsets[-1]]]
            sums = np.add.reduceat(edges, offsets[:-1][active]-offsets[0], axis=0)
            result[start:end][active] = sums / degrees[active, None]
    return result


def reference(g, checkpoint):
    with np.load(checkpoint, allow_pickle=False) as w:
        x = g["x"].astype(np.float64)
        h = np.maximum(x[g["a_root"]] @ w["root0.weight"].T + w["neigh0.bias"] +
                       neighbor_mean(x @ w["neigh0.weight"].T, g["a_ptr"], g["a_src"]), 0)
        logits = (h[g["b_root"]] @ w["root1.weight"].T + w["neigh1.bias"] +
                  neighbor_mean(h, g["b_ptr"], g["b_src"]) @ w["neigh1.weight"].T)
    return h, logits


def errors(actual, expected):
    diff = actual.astype(np.float64) - expected
    max_abs = float(np.abs(diff).max())
    rel = float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12))
    require(np.all(np.abs(diff) <= 2e-5 + 2e-4*np.abs(expected)) and rel <= 3e-5,
            f"FP64 numerical discrepancy max={max_abs} relative_l2={rel}")
    return dict(max_abs=max_abs, relative_l2=rel)


def make_plan(g, cfg):
    plan = [s for s in schedule(g, cfg) if s["trial"] == 1]
    for mode, ids in enumerate(("raw_ids", "a_ids", "b_ids")):
        steps = [s for s in plan if s["mode"] == mode]
        np.testing.assert_array_equal(np.concatenate([s['rows'] for s in steps]), np.arange(len(g[ids])))
        if mode:
            require(sum(s["edges"] for s in steps) == len(g[("a_src", "b_src")[mode-1]]), "edge coverage")
        for s in steps:
            ns = np.array(list(map(len, s["groups"])))
            s["lanes"] = np.arange(cfg["R"])[None, :] < ns[:, None]
            s["destinations"] = np.concatenate(s["groups"])
            s["expected_ids"] = g[ids][s["destinations"]]
    return plan


def inference(device, g, plan, cfg, output, epoch, boot):
    # Each synchronous exchange returns all owners' replies for one window.
    start = perf_counter_ns()
    for idx, original in enumerate(plan):
        step = dict(original, tag=epoch*len(plan)+idx+1)
        mode = step["mode"]
        batch = packed(g, step, cfg, output[mode-1] if mode else None, 1.)
        raw, _, _ = device.exchange(batch, step, boot if idx == 0 else None)
        if idx == len(plan)-1:
            received = perf_counter_ns()
        header = 4 + 6*(step["parts"]+2)
        r = cfg["R"]
        ids = raw[:, header:header+r][step["lanes"]]
        require(np.all(raw[:, 0] == step["tag"]) and np.array_equal(ids, step["expected_ids"])
                and np.array_equal(raw[:, 2], batch["n"]), "unexpected tag, count or original ID")
        fields = (2*cfg["F"], cfg["F"], cfg["Q"])[mode]
        values = raw[:, header+r:].view(np.float32).reshape(cfg["P"], r, fields)
        output[mode][step["destinations"]] = values[step["lanes"]][:, :output[mode].shape[1]]
    assembled = perf_counter_ns()
    return dict(start_ns=start, last_receive_ns=received, assembled_ns=assembled,
                host_completion_ns=received-start, host_assembled_ns=assembled-start)


def measure(build, case, checkpoint, artifact, out, cmaddr=None, warmup=10, repeats=30):
    role = "hardware" if cmaddr else "simulator"
    desc = read(build/"build.json")
    cfg = desc["params"]
    info, g = load_case(case)
    require(sha(checkpoint) == info["original_checkpoint_sha256"], "checkpoint")
    if cmaddr:
        require((info["dataset"], info["scope"], info["destinations"], warmup, repeats) ==
                ("arxiv", "whole", 169343, 10, 30), "physical measurement contract")
    plan = make_plan(g, cfg)
    ref_hidden, ref_logits = reference(g, checkpoint)
    pred = ref_logits.argmax(axis=1)
    np.testing.assert_array_equal(pred, g["gpu_prediction"])
    if cmaddr:
        require(len(plan) == 1323 and len(g["a_src"]) == len(g["b_src"]) == 2315598, "physical workload")
    sizes = [len(g[k]) for k in ("raw_ids","a_ids","b_ids")]
    widths = [2*cfg["F"], cfg["F"], len(g["b1"])]
    buffers = [np.empty((n,w), np.float32) for n,w in zip(sizes,widths)]
    boot = (len(plan)*(warmup+repeats), weights(g, cfg))
    if desc["language"] == "tungsten":
        require(boot[0] < 32768 or desc.get("frame_count_bits") == 32, "frame counter overflow")
    out.mkdir(parents=True, exist_ok=False)
    device = Device(build, desc, role, cmaddr, artifact)
    samples = []
    try:
        for epoch in range(warmup+repeats):
            # Poison all predecessor buffers between calls. Fill them from this pass's replies.
            for buf in buffers:
                buf.fill(np.nan)
            sample = inference(device, g, plan, cfg, buffers, epoch, boot if epoch == 0 else None)
            h = np.zeros(ref_hidden.shape, np.float32)
            h[:, g["live"]] = buffers[1]
            logits = buffers[2]
            sample.update(epoch=epoch+1, warmup=epoch<warmup, hidden=errors(h,ref_hidden),
                          logits=errors(logits,ref_logits))
            np.testing.assert_array_equal(logits.argmax(axis=1), pred)
            sample["tensor_sha256"] = [hashlib.sha256(v).hexdigest() for v in (h, logits)]
            samples.append(sample)
            print(role, desc["language"], epoch+1, warmup+repeats, flush=True)
    finally:
        device.stop()
    np.savez(out/"outputs.npz", hidden=h, logits=logits)
    test = g["split"] == 2
    correct = int(np.sum(pred[test] == g["labels"][test]))
    if cmaddr:
        require((correct,int(test.sum())) == (31544,48603), "test split")
    save(out/"result.json", dict(role=role, language=desc["language"], platform=device.platform,
         image=device.image, case_sha256=sha(case/"case.json"), build_sha256=sha(build/"build.json"),
         checkpoint_sha256=sha(checkpoint), source_sha256=sha(Path(__file__)), samples=samples,
         warmup=warmup, repeats=repeats, frames_per_inference=len(plan), vertices=sizes, widths=widths,
         median_completion_ns=statistics.median(s["host_completion_ns"] for s in samples[warmup:]),
         median_assembled_ns=statistics.median(s["host_assembled_ns"] for s in samples[warmup:]),
         test_correct=correct, test_count=int(test.sum()), outputs_sha256=sha(out/"outputs.npz")))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "case", "checkpoint", "artifact", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cmaddr")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    a = parser.parse_args()
    measure(a.build, a.case, a.checkpoint, a.artifact, a.out, a.cmaddr, a.warmup, a.repeats)
    if a.cmaddr:
        with zipfile.ZipFile("capture.zip", "w", compression=zipfile.ZIP_STORED) as z:
            for name in ("result.json", "outputs.npz"):
                z.write(a.out/name, name)
        parts(Path("capture.zip"), Path.cwd())
