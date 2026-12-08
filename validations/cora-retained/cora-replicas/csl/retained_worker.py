"""Run one bounded batch, then copy every keyed logit row from all replicas."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic_ns

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(build, case, output, cmaddr=None, clock_hz=None, sim_threads=1):
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime
    from batch_timing import window_metrics

    cfg = json.loads((case/"config.json").read_text())
    p = {k: int(v) for k, v in json.loads((build/"out.json").read_text())["params"].items()}
    depth = p.pop("DEPTH")
    n = p["NX"] * p["NY"]
    if p != cfg["params"] or not depth or sha(case/"payload.npz") != cfg["payload_sha256"]:
        raise ValueError("retained firmware or payload configuration mismatch")
    if not 0 < cfg["nodes"] <= 4096 or n*depth >= 1 << 20:
        raise ValueError("request/vertex key range")
    if sim_threads < 1 or (cmaddr and sim_threads != 1):
        raise ValueError("sim_threads must be positive and is only configurable on the simulator")
    output.mkdir(parents=True, exist_ok=False)
    word = dict(order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT)
    half = dict(word, data_type=MemcpyDataType.MEMCPY_16BIT)
    options = dict(cmaddr=cmaddr) if cmaddr else dict(simfab_numthreads=sim_threads, suppress_simfab_trace=True)
    rt = SdkRuntime(str(build), **options)
    def origin(rid):
        return (rid % p["NX"])*p["C"], (rid // p["NX"])*p["R"]

    files = {}
    try:
        rt.load()
        rt.run()
        with np.load(case/"payload.npz", allow_pickle=False) as data:
            nodes = data["node_ids"]
            np.testing.assert_array_equal(np.sort(nodes[nodes >= 0]), np.arange(cfg["nodes"]))
            inputs = dict(cfg["inputs"], vertex_ids=(p["L"], "uint16"))
            for name, (width, dtype) in inputs.items():
                if name == "vertex_ids":
                    values = np.where(nodes >= 0, nodes, 65535)
                else:
                    values = data["x_val_0" if name == "x_val" else name]
                kind = word
                if dtype == "uint16":
                    kind = half
                    values = values.astype(np.uint32)
                host = np.ascontiguousarray(values).ravel()
                symbol = rt.get_id(name)
                for rid in range(n):
                    rt.memcpy_h2d(symbol, host, *origin(rid), p["C"], p["R"], width,
                                  streaming=False, nonblock=False, **kind)
        rt.launch("f_arm", nonblock=False)
        command = np.array([1], np.uint32)
        reply = np.full(1, 0xffffffff, np.uint32)
        start = monotonic_ns()
        send = rt.memcpy_h2d(6, command, 0, 0, 1, 1, 1, streaming=True, nonblock=True, **word)
        recv = rt.memcpy_d2h(reply, 7, 0, 0, 1, 1, 1, streaming=True, nonblock=True, **word)
        rt.task_wait(recv)
        stop = monotonic_ns()
        rt.task_wait(send)
        if int(reply[0]) != 1:
            raise RuntimeError(f"unexpected batch receipt {int(reply[0]):#x}")
        clocks = np.zeros(6, np.uint32)
        rt.memcpy_d2h(clocks, rt.get_id("batch_clock"), 0, 0, 1, 1, 6,
                      streaming=False, nonblock=False, **half)
        timing = window_metrics(clocks, n*depth, clock_hz=clock_hz)
        width = depth*p["L"]*(p["O"]+1)
        for rid in range(n):
            frames = np.full(p["C"]*p["R"]*width, 0xdeadbeef, dtype="<u4")
            rt.memcpy_d2h(frames, rt.get_id("retained"), *origin(rid), p["C"], p["R"], width,
                          streaming=False, nonblock=False, **word)
            path = output/f"frames-{rid}.npy"
            np.save(path, frames.reshape(-1, p["O"]+1))
            files[path.name] = sha(path)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            rt.stop()
        except RuntimeError:
            if not failed:
                raise
    record = dict(status="awaiting_full_output_audit", frames_per_region=p["C"]*p["R"]*p["L"]*depth, backend="CSL CS-3" if cmaddr else "CSL simulator",
                  replicas=n, depth=depth, nodes=cfg["nodes"], classes=p["O"], frame_files=files,
                  payload_sha256=cfg["payload_sha256"], host_release_to_receipt_ns=stop-start,
                  worker_sha256=sha(Path(__file__)), device_window={k: v for k, v in timing.items() if k in ("start_tsc", "end_tsc", "clock_hz")})
    (output/"window.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cmaddr")
    parser.add_argument("--clock-hz", type=float, help="verified TSC frequency for this execution")
    parser.add_argument("--sim-threads", type=int, default=1)
    a = parser.parse_args()
    run(a.build, a.case, a.output, a.cmaddr, a.clock_hz, a.sim_threads)
