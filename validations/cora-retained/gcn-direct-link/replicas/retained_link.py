"""Read every tagged vertex result from independent Tungsten inference regions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic_ns

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent.parent/"cora-replicas/csl"))
from request_range import validate_request_base


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(build, artifact, out, cmaddr=None, clock_hz=None, sim_threads=1, request_base=None):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        SdkCompileArtifacts, SdkRuntime, SdkTarget, SimfabConfig, get_platform)

    desc = json.loads(build.read_text())
    if desc.get("retained_clock") != "origin_start_join_v1":
        raise ValueError("retained firmware must use the global launch and join protocol")
    validate_request_base(desc, request_base)
    depth = desc["retained_depth"]
    n = desc["replicas"]
    p = desc["params"]
    role = "hardware" if cmaddr else "simulator"
    if (sha(artifact/"program.elf") != desc["roles"][role]["elf_sha256"]
            or sha(artifact/"out_port_map.json") != desc["ports_sha256"] or depth != desc["calls"]):
        raise ValueError("retained firmware identity mismatch")
    if sim_threads < 1 or (cmaddr and sim_threads != 1):
        raise ValueError("sim_threads must be positive and is only configurable on the simulator")
    platform = get_platform(cmaddr, SimfabConfig(num_threads=sim_threads, suppress_trace=True), SdkTarget.WSE3)
    if platform.is_system() != bool(cmaddr):
        raise ValueError("runtime platform mismatch")
    image = SdkCompileArtifacts(str(artifact)).add_port_mapping(str(artifact/"out_port_map.json"))
    rt = SdkRuntime(image, platform, memcpy_required=False, msg_level="INFO")
    for ox, oy in desc["origins"]:
        for y in range(oy, oy+p["R"]):
            for x in range(ox, ox+p["C"]):
                if tuple(rt.coord_logical_to_physical((x, y))) != (x, y):
                    raise ValueError("wrong packet-coordinate allocation")
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    try:
        rt.load()
        rt.run()
        ports = [(rt.get_port_id(f"rx{rid}_port"), rt.get_port_id(f"tx{rid}_port")) for rid in range(n)]
        for rid, (_, tx) in enumerate(ports):
            notice = np.full(2, 0xffffffff, "<u4")
            rt.receive(tx, notice, 2, nonblock=False)
            if notice.tolist() != [rid << 16, p["C"]*p["R"]]:
                raise ValueError("incorrect startup tag or contributor count")
        # The origin starts and closes one wafer-wide on-device window.
        response = np.full(8, 0xffffffff, "<u4")
        rx, tx = ports[desc.get("retained_clock_root", 0)]
        pending = rt.receive(tx, response, len(response), nonblock=True)
        start = monotonic_ns()
        token = 1 if request_base is None else (request_base << 16) | 1
        rt.send(rx, np.array([token], "<u4"), 1, nonblock=False)
        rt.task_wait(pending)
        stop = monotonic_ns()
        if response[:2].tolist() != [1, n]:
            raise ValueError("incorrect global completion or contributor count")
        from batch_timing import window_metrics
        timing = window_metrics(response[2:], n*depth, clock_hz)
        width = p["C"]*p["R"]*p["L"]*(p["O"]+1)*depth
        for rid, (rx, tx) in enumerate(ports):
            raw = np.full(width, 0xdeadbeef, dtype="<u4")
            task = rt.receive(tx, raw, width, nonblock=True)
            rt.send(rx, np.array([0xfffffffe], "<u4"), 1, nonblock=False)
            rt.task_wait(task)
            path = out/f"frames-{rid}.npy"
            np.save(path, raw.reshape(-1, p["O"]+1))
            files[path.name] = sha(path)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            rt.stop()
        except RuntimeError:
            if not failed:
                raise
    record = dict(status="awaiting_full_output_audit", frames_per_region=p["C"]*p["R"]*p["L"]*depth, backend=f"Tungsten {role}", replicas=n, depth=depth, nodes=desc["vertices"],
                  classes=p["O"], build_sha256=sha(build), frame_files=files,
                  worker_sha256=sha(Path(__file__)), host_release_to_receipt_ns=stop-start,
                  device_window={k: v for k, v in timing.items() if k in ("start_tsc", "end_tsc", "clock_hz")})
    if request_base is not None:
        record["request_base"] = request_base
    (out/"window.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "artifact", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cmaddr")
    parser.add_argument("--request-base", type=int)
    parser.add_argument("--clock-hz", type=float, help="verified TSC frequency for this execution")
    parser.add_argument("--sim-threads", type=int, default=1)
    args = parser.parse_args()
    run(args.build, args.artifact, args.output, args.cmaddr, args.clock_hz, args.sim_threads, args.request_base)
