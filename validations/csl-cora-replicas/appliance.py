"""Compile, run and replay the registered CSL replica service."""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def verify(case, pin):
    if digest(case/"manifest.json") != pin:
        raise ValueError("case manifest digest")
    manifest = read(case/"manifest.json")
    for name, expected in manifest["files"].items():
        if digest(case/name) != expected:
            raise ValueError(f"case digest mismatch for {name}")
    for name, expected in manifest["programs"].items():
        if digest(HERE/name) != expected:
            raise ValueError(f"program digest mismatch for {name}")
    return manifest


def replay(config, payload, result, raw, backend, samples, warmup):
    p = config["params"]
    n = p["NX"] * p["NY"]
    epochs = [0]*n
    if (result["backend"] != backend or result["payload_sha256"] != config["payload_sha256"]
            or result["params"] != p or [v["active"] for v in result["windows"]] != sorted({1,n})):
        raise ValueError("capture identity")
    for window in result["windows"]:
        active = window["active"]
        for phase, count in (("warmup_events", warmup), ("events", samples)):
            events = window[phase]
            prev_stop = [0]*active
            observed = [0]*active
            for r, epoch, start, stop, receipt in events:
                if not (0 <= r < active and 0 < start < stop and start >= prev_stop[r]):
                    raise ValueError("invalid request interval")
                epochs[r] += 1
                if epoch != epochs[r] or receipt != (r << 16) | epoch:
                    raise ValueError("receipt identity or sequence")
                prev_stop[r] = stop
                observed[r] += 1
            if observed != [count]*active:
                raise ValueError("completed count")
            if active > 1 and min(e[3] for e in events) <= max(next(e[2] for e in events if e[0] == r) for r in range(active)):
                raise ValueError("initial requests were not concurrently in flight")
        measured = window["events"]
        elapsed = max(e[3] for e in measured) - min(e[2] for e in measured)
        if elapsed != window["elapsed_ns"] or window["throughput_per_sec"] != len(measured)*1e9/elapsed:
            raise ValueError("aggregate completion window")
        lat = np.array([(e[3]-e[2])/1e3 for e in measured])
        np.testing.assert_allclose(window["pooled_p95_us"], np.percentile(lat, 95))
        for rid in range(n):
            if rid < active:
                by_id = lat[[e[0] == rid for e in measured]]
                item = window["per_replica"][str(rid)]
                if item["n"] != samples:
                    raise ValueError("per-replica samples")
                np.testing.assert_allclose([item["p50_us"],item["p95_us"]], np.percentile(by_id,[50,95]))
            logits = raw[f"active{active}_r{rid}"]
            expected = payload[f"logits_{rid}"]
            if rid >= active:
                np.testing.assert_array_equal(logits, np.zeros_like(logits))
            else:
                np.testing.assert_allclose(logits, expected, rtol=config["rtol"], atol=config["atol"])
                mask = payload["node_ids"] >= 0
                if mask.sum() != config["nodes"]:
                    raise ValueError("owner map extent")
                np.testing.assert_array_equal(logits.reshape(*mask.shape, p["O"])[mask].argmax(axis=1),
                                              expected.reshape(*mask.shape, p["O"])[mask].argmax(axis=1))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compile", "run"))
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--namespace", default="job-operator")
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    from cerebras.appliance import logger  # noqa: F401 registers SDK logging
    from cerebras.sdk.client import SdkCompiler, SdkLauncher

    case = a.case.resolve()
    manifest = verify(case, a.pin)
    cfg = read(case/"config.json")
    opts = dict(mgmt_namespace=a.namespace, resource_cpu=1000, resource_mem=8 << 30, disable_version_check=False)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.action == "compile":
        p = cfg["params"]
        params = ",".join(f"{k}:{v}" for k,v in sorted(p.items()))
        flags = (f"--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --params={params} "
                 "--memcpy --channels=1 --width-west-buf=0 --width-east-buf=0 --max-parallelism=1 -o out")
        with SdkCompiler(**opts) as compiler:
            artifact = Path(compiler.compile(str(case/"src"), "layout.csl", flags, str(out))).resolve()
        if artifact.parent != out or not artifact.is_file():
            raise ValueError("unexpected compiler artifact")
        write(out/"build.json", dict(case_sha256=a.pin, flags=flags, artifact=artifact.name,
                                     sha256=digest(artifact), namespace=a.namespace))
        return

    build = read(a.build)
    artifact = (a.build.parent/build["artifact"]).resolve()
    if artifact.parent != a.build.resolve().parent or build["case_sha256"] != a.pin or build["namespace"] != a.namespace or digest(artifact) != build["sha256"]:
        raise ValueError("compiled image does not match request")
    samples, warmup = manifest["samples"], manifest["warmup"]
    command = (f"cs_python worker.py out . capture --cmaddr %CMADDR% "
               f"--samples {samples} --warmup {warmup} > worker.log 2>&1; code=$?; echo \"$code\" > worker-exit.txt; exit \"$code\"")
    (out/"capture").mkdir()
    collected = {}
    with SdkLauncher(str(artifact), simulator=False, **opts) as launcher:
        for path in (HERE/"worker.py", case/"payload.npz", case/"config.json"):
            launcher.stage(str(path))
        try:
            (out/"launcher-response.txt").write_text(str(launcher.run(command)))
        finally:
            for name in ("worker.log", "worker-exit.txt", "capture/result.json", "capture/logits.npz"):
                try:
                    launcher.download_artifact(name, str(out/name))
                    collected[name] = {"sha256": digest(out/name)}
                except Exception as error:
                    collected[name] = {"error": repr(error)}
                write(out/"collection.json", collected)
    if any("error" in v for v in collected.values()) or (out/"worker-exit.txt").read_text().strip() != "0":
        raise RuntimeError("worker or capture download failed")
    with np.load(case/"payload.npz") as payload, np.load(out/"capture/logits.npz") as raw:
        replay(cfg, payload, read(out/"capture/result.json"), raw, "hardware", samples, warmup)
    write(out/"audit.json", dict(status="PASS", case_sha256=a.pin, artifact_sha256=build["sha256"], downloads=collected))


if __name__ == "__main__":
    cli()
