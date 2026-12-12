"""One resident 32-PE image, four delivery modes and independent capture replay."""
import argparse
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
from inventory import read, require, save, sha
from session import verify

ARMS = ("dense", "hot75", "flat75", "balanced")
EXPECTED = dict(zip(ARMS, ((739200, 14), (525182, 130), (646384, 13), (502416, 13))))
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
WORKER = ROOT / "runtime/host-device-transfer/ogb-traffic/hot-window/rcm-final"


def schedule():
    # Each arm appears once per position. Each within-block predecessor appears once.
    blocks = [("warmup", 1., range(4))] + [("original", 1., order) for order in ORDERS]
    blocks += [("half", .5, range(3, -1, -1))] + [("restored", 1., order) for order in reversed(ORDERS)]
    return [(idx, trial, scale, ARMS[i]) for idx, (trial, scale, order) in enumerate(blocks) for i in order]


def repack(z, plan):
    """Rebuild independent row prefixes, preserving every input occurrence and FP32 bit."""
    owner, count = np.asarray(plan["owners"]), np.asarray(plan["counts"])
    require(owner.dtype.kind == "i" and owner.shape == (32, 12)
            and np.array_equal(np.sort(owner.ravel()), np.arange(384)), "owner permutation")
    require(count.dtype.kind == "i" and count.shape == (12, 32, 12)
            and np.all((0 <= count) & (count <= 128)) and np.all(count.sum(2) <= 128), "bank bounds")
    # Recover rows from the original bank-local end offsets, independent of the planner.
    def chunks(x, p, r):
        return np.concatenate([x["sources"][b, p, row[r-1] if r else 0:row[r]]
                               for b, row in enumerate(x["ends"][:, p])])
    rows = [chunks(z, p, r) for p in range(32) for r in range(12)]
    require(np.array_equal(count.sum(0), np.array(list(map(len, rows)))[owner]), "CSR extents")
    new = z.copy()
    for name in ("ids", "inv", "root"):
        new[name] = z[name].reshape(384, *z[name].shape[2:])[owner]
    new["ends"] = count.cumsum(2).astype(np.uint32)
    new["counts"] = new["ends"][:, :, -1].copy()
    new["sources"] = np.full_like(z["sources"], -1)
    new["bank"] = np.zeros_like(z["bank"])
    for p, assigned in enumerate(owner):
        offset = np.zeros(12, int)
        for b, size in enumerate(count[:, p]):
            seq = np.concatenate([rows[v][i:i+n] for v, i, n in zip(assigned, offset, size)])
            offset += size
            new["sources"][b, p, :len(seq)] = seq
        for r, v in enumerate(assigned):
            np.testing.assert_array_equal(chunks(new, p, r), rows[v])
    for x in (z, new):
        live = x["sources"] >= 0
        ids = x["sources"][live]
        loc = np.searchsorted(z["original_nodes"], ids)
        require(len(ids) == 46117 and np.array_equal(z["original_nodes"][loc], ids), "source identities")
        if x is new:
            x["bank"][live] = z["feature_table"][loc]
        np.testing.assert_array_equal(x["bank"][live].view("u4"), z["feature_table"][loc].view("u4"))
    return new


def packed_inputs():
    sys.path.insert(0, str(WORKER))
    from contract import base, raw_output, rectangles
    meta, z = base.inputs(ROOT)
    require(meta["params"] == dict(P=32, R=12, F=16, E=128, D=100, K=160, Q=48)
            and meta["parts"] == 12 and np.all(z["n"] == 12), "resident geometry")
    new = repack(z, read(ROOT / "plan.json"))
    cache = {}
    for scale in (1., .5):
        for arm in ARMS:
            x = new if arm == "balanced" else z
            hot, table, wire, payload, hits = base.pack(x, scale, arm != "dense", 75)
            if arm != "dense":
                np.testing.assert_array_equal(hot, z["hot"])
                require(table.size == 1200 and hits.sum() == 15447, "unchanged table and hit count")
            require(np.array_equal(wire, 16 * (x["counts"] - hits) + (hits + 1) // 2)
                    and np.all(wire <= 2048), "encoded extents")
            cuts = [rectangles(w, 1) if arm in ARMS[:2] else [(0, 32, int(w.max()))] for w in wire]
            blocks = [[(a, b, np.ascontiguousarray(payload[k, a:b, :n])) for a, b, n in group]
                      for k, group in enumerate(cuts)]
            total = table.size + sum(v.size for bank in blocks for _, _, v in bank)
            calls = int(table.size > 0) + sum(map(len, blocks))
            require((total, calls) == EXPECTED[arm], "source transfer contract " + arm)
            cache[arm, scale] = (x, x["root"] * np.float32(scale), table, hits, blocks)
    return base, raw_output, meta, cache


def check_binding(pin):
    require(sha(ROOT / "release-repack.json") == pin, "request release")
    record = read(ROOT / "release-repack.json")
    require(sha(ROOT / "release.json") == record["base"], "upstream release")
    source = read(ROOT / "release.json")
    for name, digest in {**source["runtime"], **record["runtime"]}.items():
        require(sha(ROOT / name) == digest, "source " + name)
    for name in ("build.json", "fixture.json"):
        require(sha(ROOT / name) == source["files"]["physical/" + name], name)
    require(sha(ROOT / "fixture.npz") == source["files"]["fixture.npz"], "frozen fixture")
    return record


def frame(base, target, pack, arm, tag):
    x, roots, table, hits, blocks = pack
    tx = base.Transfers(target)
    ctl = np.zeros((32, 5), np.uint32)
    ctl[:, :4] = [tag, 2, 12, 12]
    encoded = arm != "dense"
    raw = np.empty((32, 4 + 14 * 6 + 12 * 49), np.uint32)
    dev = target.dev
    start = time.perf_counter_ns()
    if tag == 1:
        tx.copy("weights", x["weights"], 0, 32, broadcast=True)
    tx.copy("control", ctl, 0, 32)
    for name, values in [("indices", x["ids"]), ("inverse", x["inv"]), ("roots", roots)]:
        tx.copy(name, values, 0, 32)
    if encoded:
        tx.copy("rawx", table, 0, 32, broadcast=True)
    dev.launch("begin_frame", nonblock=False)
    for k, block in enumerate(blocks):
        ctl[:, 4] = x["counts"][k] | (hits[k] << 16)
        tx.copy("control", ctl, 0, 32)
        tx.copy("targets", x["ends"][k], 0, 32)
        for a, b, packet in block:
            tx.copy("features", packet, a, b - a)
        dev.launch("accumulate_cached" if encoded else "accumulate", nonblock=False)
    dev.launch("finish", nonblock=False)
    dev.memcpy_d2h(raw.ravel(), dev.get_id("reply"), 0, 0, 32, 1, raw.shape[1],
                   streaming=False, nonblock=False, data_type=target.dtype, order=target.order)
    return raw, dict(by_symbol=dict(tx.amount), host_ns=time.perf_counter_ns() - start)


def execute(pin, artifact, cmaddr, capture, simulator=None):
    release = check_binding(pin)
    if simulator is None:
        save(ROOT / "loaded.json", verify(ROOT, artifact, release["base"]) | {"repack": pin})
    else:
        require(sha(simulator / "build.json") == read(ROOT / "fixture.json")["simulator_sha256"], "simulator build")
    base, raw_output, meta, cache = packed_inputs()
    capture.mkdir(exist_ok=False)
    build = simulator or ROOT
    desc = read(build / "build.json")
    role = "simulator" if simulator else "hardware"
    state = dict(repack=pin, role=role, frames=[], stopped=False)
    replies = []
    target = base.Device(build, desc, role, cmaddr, artifact)
    try:
        state.update(image=target.image, platform=target.platform)
        seen = {}
        for tag, (block, phase, scale, arm) in enumerate(schedule(), 1):
            pack = cache[arm, scale]
            reply, data = frame(base, target, pack, arm, tag)
            replies.append(reply)
            data.update(tag=tag, block=block, phase=phase, scale=scale, arm=arm)
            state["frames"].append(data)
            y, _ = raw_output(reply, pack[0], meta, tag, scale)
            np.testing.assert_array_equal(y.view("u4"), seen.setdefault(scale, y.view("u4")))
    finally:
        try:
            target.stop()
            state["stopped"] = len(replies) == len(schedule())
        finally:
            np.save(capture / "raw.npy", np.asarray(replies), allow_pickle=False)
            state["raw_sha256"] = sha(capture / "raw.npy")
            save(capture / "result.json", state)


def replay(pin, capture, build):
    release = check_binding(pin)
    _, raw_output, meta, cache = packed_inputs()
    state = read(capture / "result.json")
    desc = read(build / "build.json")
    role = desc["role"]
    require(state["stopped"] and state["repack"] == pin and state["role"] == role
            and state["image"] == desc["elf"] and role in ("hardware", "simulator")
            and state["platform"] == {"simulation": role == "simulator", "system": role == "hardware"}
            and sha(capture / "raw.npy") == state["raw_sha256"], "capture identity and stop")
    raw = np.load(capture / "raw.npy", allow_pickle=False)
    require(len(raw) == len(state["frames"]) == len(schedule()), "complete schedule")
    rows, seen = [], {}
    for tag, (block, phase, scale, arm) in enumerate(schedule(), 1):
        rec = state["frames"][tag - 1]
        require([rec[k] for k in ("tag", "block", "phase", "scale", "arm")] == [tag, block, phase, scale, arm],
                "counterbalanced frame order")
        expected = {"control": [2080, 13], "indices": [384, 1], "inverse": [384, 1],
                    "roots": [6144, 1], "targets": [4608, 12]}
        words, calls = EXPECTED[arm]
        expected["features"] = [words, calls] if arm == "dense" else [words - 1200, calls - 1]
        if arm != "dense":
            expected["rawx"] = [1200, 1]
        if tag == 1:
            expected["weights"] = [4800, 1]
        by = rec["by_symbol"]
        require({k: v[:2] for k, v in by.items()} == expected and all(len(v) == 3 and v[2] >= 0 for v in by.values())
                and 0 < sum(v[2] for v in by.values()) <= rec["host_ns"], "upload counts and clocks")
        _, metrics = raw_output(raw[tag - 1], cache[arm, scale][0], meta, tag, scale)
        digest = metrics["ordered_logits_sha256"]
        require(digest == seen.setdefault(scale, digest) and (scale != 1 or digest == release["sdk_logits"]),
                "bitwise original-ID logits")
        rows.append(dict(tag=tag, arm=arm, phase=phase, block=block, host_ns=rec["host_ns"],
                         source_words=words, source_calls=calls,
                         source_dma_ns=sum(by[k][2] for k in ("features", "rawx") if k in by), **metrics))
    keys = ["host_ns", "source_dma_ns", "peak_elapsed_cycles", "peak_active_cycles", "peak_edge_cycles"]
    timed = [r for r in rows if r["phase"] in ("original", "restored")]
    medians = {a: {k: median(r[k] for r in timed if r["arm"] == a) for k in keys} for a in ARMS}
    return dict(role=role, repack=pin, raw_sha256=state["raw_sha256"], medians=medians, frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "replay", "simulate"))
    parser.add_argument("pin")
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--simulator", type=Path)
    parser.add_argument("--cmaddr")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check_binding(args.pin)
    if args.action == "check":
        packed_inputs()
    elif args.action == "replay":
        save(args.output, replay(args.pin, args.capture, args.simulator or ROOT))
    elif args.action == "simulate":
        require(args.simulator is not None, "simulator image")
        execute(args.pin, None, None, args.capture, args.simulator)
    else:
        require(args.artifact is not None and args.cmaddr, "physical target")
        execute(args.pin, args.artifact.resolve(), args.cmaddr, ROOT / "capture")
