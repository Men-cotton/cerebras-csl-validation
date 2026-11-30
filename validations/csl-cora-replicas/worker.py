"""One stream command and one tagged receipt per resident, complete graph inference."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def run(build, case, output, cmaddr, samples, warmup):
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime

    cfg = json.loads((case/"config.json").read_text())
    p = cfg["params"]
    if p != {k: int(v) for k, v in json.loads((build/"out.json").read_text())["params"].items()}:
        raise ValueError("compiled layout does not match payload")
    if hashlib.sha256((case/"payload.npz").read_bytes()).hexdigest() != cfg["payload_sha256"]:
        raise ValueError("payload identity")
    arrays = dict(np.load(case/"payload.npz"))
    n = p["NX"] * p["NY"]
    if samples < 1 or warmup < 1 or n > 65535 or (warmup+samples)*2 > 65535:
        raise ValueError("request tag range")
    epoch = [0] * n
    backend = "hardware" if cmaddr else "simulator"
    options = dict(cmaddr=cmaddr) if cmaddr else dict(simfab_numthreads=1, suppress_simfab_trace=True)
    runtime = SdkRuntime(str(build), **options)
    word = dict(order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT)
    def origin(rid):
        return (rid % p["NX"]) * p["C"], (rid // p["NX"]) * p["R"]

    def send_command(rid):
        epoch[rid] += 1
        x, y = origin(rid)
        tx = np.array([epoch[rid]], np.uint32)
        rx = np.array([0xFFFFFFFF], np.uint32)
        start = time.monotonic_ns()
        send = runtime.memcpy_h2d(6, tx, x, y, 1, 1, 1, streaming=True, nonblock=True, **word)
        return tx, rx, start, send

    def post_receipt(rid, command):
        tx, rx, start, send = command
        recv = runtime.memcpy_d2h(rx, 7, *origin(rid), 1, 1, 1, streaming=True, nonblock=True, **word)
        return tx, rx, start, send, recv

    def drive(active, count):
        remaining = {rid: count for rid in active}
        commands = {rid: send_command(rid) for rid in active}
        pending = {rid: post_receipt(rid, command) for rid, command in commands.items()}
        events = []
        while pending:
            for rid in tuple(pending):
                tx, rx, start, send, recv = pending[rid]
                if not runtime.is_task_done(recv):
                    continue
                runtime.task_wait(recv)
                stop = time.monotonic_ns()
                runtime.task_wait(send)
                if int(rx[0]) != (rid << 16) | int(tx[0]):
                    raise RuntimeError(f"receipt {int(rx[0]):#x} for replica {rid} epoch {int(tx[0])}")
                events.append((rid, int(tx[0]), start, stop, int(rx[0])))
                remaining[rid] -= 1
                if remaining[rid]:
                    pending[rid] = post_receipt(rid, send_command(rid))
                else:
                    del pending[rid]
        return events

    output.mkdir(parents=True, exist_ok=False)
    report = dict(backend=backend, params=p, payload_sha256=cfg["payload_sha256"], windows=[],
                  boundary="host monotonic command submission through tagged receiver observation; resident X and logits; one outstanding per active replica")
    raw = {}
    runtime.load()
    runtime.run()
    try:
        for name, (size, dtype) in cfg["inputs"].items():
            symbol = runtime.get_id(name)
            opts = dict(word, streaming=False, nonblock=False)
            if dtype == "uint16":
                opts["data_type"] = MemcpyDataType.MEMCPY_16BIT
            for rid in range(n):
                data = arrays[f"x_val_{rid}" if name == "x_val" else name]
                if dtype == "uint16":
                    data = data.astype(np.uint32)
                runtime.memcpy_h2d(symbol, np.ascontiguousarray(data).ravel(), *origin(rid), p["C"], p["R"], size, **opts)
        runtime.launch("f_arm", nonblock=False)
        symbol = runtime.get_id("logits")
        for active_n in sorted({1, n}):
            active = range(active_n)
            warm = drive(active, warmup)
            events = drive(active, samples)
            rates = {}
            elapsed = max(e[3] for e in events) - min(e[2] for e in events)
            for rid in active:
                us = [(stop-start)/1e3 for r, _, start, stop, _ in events if r == rid]
                rates[str(rid)] = dict(n=len(us), p50_us=float(np.percentile(us, 50)), p95_us=float(np.percentile(us, 95)))
            record = dict(active=active_n, warmup_events=warm, events=events, per_replica=rates,
                          elapsed_ns=elapsed, pooled_p95_us=float(np.percentile([(e[3]-e[2])/1e3 for e in events], 95)),
                          throughput_per_sec=len(events)*1e9/elapsed, numerics={})
            for rid in range(n):
                ref = arrays[f"logits_{rid}"]
                buf = np.full(ref.shape, np.nan, np.float32)
                runtime.memcpy_d2h(buf.ravel(), symbol, *origin(rid), p["C"], p["R"], ref.shape[1],
                                   streaming=False, nonblock=False, **word)
                raw[f"active{active_n}_r{rid}"] = buf
                want = ref if rid < active_n else np.zeros_like(ref)
                np.testing.assert_allclose(buf, want, atol=cfg["atol"], rtol=cfg["rtol"])
                nodes = arrays["node_ids"]
                actual = buf.reshape(*nodes.shape, p["O"])[nodes>=0]
                expected = want.reshape(*nodes.shape, p["O"])[nodes>=0]
                mismatch = np.count_nonzero(actual.argmax(1) != expected.argmax(1))
                if mismatch:
                    raise AssertionError(f"{mismatch} FP64 prediction mismatches")
                record["numerics"][str(rid)] = dict(nodes=len(actual), max_abs=float(np.max(np.abs(buf-want))),
                                                     argmax_mismatches=int(mismatch))
            report["windows"].append(record)
            np.savez_compressed(output/"logits.npz", **raw)
            (output/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    finally:
        runtime.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cmaddr")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    a = parser.parse_args()
    run(a.build, a.case, a.output, a.cmaddr, a.samples, a.warmup)
