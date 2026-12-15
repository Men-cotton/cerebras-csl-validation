"""One registered compile or run, or an offline replay of a returned capture."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NS = "job-operator"
WINDOW = HERE.parent / "ogb-graphsage-resident/window-cache/rcm-final/fixture.npz"
CORA = HERE.parent / "graphsage-resident-templates/cases/cluster-c16r32-t8-owner-tiles/input_model.npz"
PORTABLE = HERE.parent / "graphsage-resident-templates/portable.py"
DOWNLOADS = ["worker.log", "worker-exit.txt", "capture.npz", "linked.json", "staged.sha256"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load(p):
    return json.loads(p.read_text())


def case(name):
    record = load(HERE / "cases.json")[name]
    base = HERE / record["family"]
    flags = ["--arch=wse3", "--fabric-dims=762,1172", "--fabric-offsets=4,1",
             "--params=" + record["params"], "--memcpy", "--channels=1",
             "--width-west-buf=0", "--width-east-buf=0"]
    src = base / "src"
    files = [PORTABLE, HERE / "admit.py", *sorted(base.glob("*.py"))]
    if record["family"] == "cut":
        files.append(base / "seed7.npz")
    fixture = WINDOW if record["family"] == "products" else CORA
    files += [fixture]
    identity = {p.name: sha(p) for p in [*files, *sorted(src.glob("*.csl")), Path(__file__)]}
    if record['family'] == 'cora':
        for p in [HERE.parent / 'graphsage-row-order/selected.json',
                  HERE.parent / 'graphsage-native-hub-pair/cases/r32-dual-entry/split.npz',
                  CORA.with_name('node_ids.npy')]:
            identity[p.name] = sha(p)
    spec = dict(name=name, namespace=NS, flags=flags, files=identity, worker=record["worker"])
    return spec, src, files


def release(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def compile_one(spec, src, out):
    from cerebras.sdk.client import SdkCompiler
    out.mkdir(parents=True, exist_ok=False)
    with SdkCompiler(mgmt_namespace=NS, resource_cpu=1000, resource_mem=8 << 30,
                     disable_version_check=False) as compiler:
        archive = Path(compiler.compile(str(src), "layout.csl", " ".join(spec["flags"]), str(out))).resolve()
    require(archive.parent == out and archive.is_file(), "compiler artifact")
    save(out / "build.json", dict(spec=spec, artifact=archive.name, sha256=sha(archive)))


def verify(build, spec):
    doc = load(build)
    archive = (build.parent / doc["artifact"]).resolve()
    require(archive.parent == build.parent and doc["spec"] == spec
            and sha(archive) == doc["sha256"], "compile to run binding")
    return archive


def replay(out, spec, files, archive):
    state = load(out / "collection.json")
    require(state["archive"] == sha(archive) and state["spec"] == spec and
            state["downloads"] == {k: sha(out / k) for k in DOWNLOADS}
            and (out / "worker-exit.txt").read_text().strip() == "0", "return binding")
    pins = {n: h for h, n in (line.split() for line in (out / "staged.sha256").read_text().splitlines())}
    require(pins == {p.name: sha(p) for p in files}, "staged bytes")
    sys.path.insert(0, str(PORTABLE.parent))
    from portable import admit_compiled_inventory
    linked = load(out / "linked.json")
    admit_compiled_inventory(linked)
    with np.load(out / "capture.npz", allow_pickle=False) as z:
        image = json.loads(str(z["image"]))
        require(str(z["role"]) == "hardware" and image["elf"] ==
                {Path(k).name: v["sha256"] for k, v in linked["files"].items()
                 if Path(k).parent == Path("bin")}, "loaded ELF bytes")
    args = spec["worker"]
    worker = next(p for p in files if p.name == args[0])
    result = subprocess.check_output([sys.executable, "-B", str(worker), *args[1:],
                                      "--fixture", str(files[-1]), "--output", str(out / "capture.npz"),
                                      "--replay"], timeout=300)
    report = json.loads(result)
    require(report["role"] == "hardware", "platform")
    params = dict(v.split(":") for v in spec["flags"][3].split("=")[1].split(","))
    if "DEPTH" in params:
        require(int(params["DEPTH"]) == report["depth"], "FIFO depth")
    else:
        require(all(int(image["params"][k]) == int(v) for k, v in params.items()), "CSL params")
    return report


def payload(spec, files, out, create):
    if spec["name"] not in ("a", "b"):
        return files
    # Keep the checkpoint in the frozen clone. The appliance needs just the
    # remapped ABI and its reference for this tile width.
    # Retain exact submitted NPZ files. Another BLAS or compressor can give
    # different byte streams on replay.
    folder = out / "placement"
    if create:
        subprocess.run([sys.executable, "-B", str(HERE / "cora/localize.py"),
                        str(HERE.parents[1]), str(folder), spec["worker"][2]],
                       check=True, timeout=120, stdout=sys.stderr)
    require((folder / "params").read_text() == spec["flags"][3].split("=")[1], "case extents")
    return [*files[:-1], folder / "refs.npz", folder / "inputs.npz"]


def run_one(out, spec, files, archive):
    from cerebras.sdk.client import SdkLauncher
    state = dict(spec=spec, archive=sha(archive), downloads={}, status="pending")
    save(out / "collection.json", state)
    cmd = shlex.join(["timeout", "--signal=INT", "--kill-after=15s", "3600s",
                      "cs_python", "-B", *spec["worker"], "--fixture", files[-1].name,
                      "--artifact", "out", "--output", "capture.npz", "--cmaddr", "%CMADDR%"])
    stage = shlex.join(["sha256sum", *[p.name for p in files]])
    command = (f"({stage} > staged.sha256 && cs_python -B admit.py && {cmd}) >worker.log 2>&1; "
               'rc=$?; echo "$rc" >worker-exit.txt; exit "$rc"')
    with SdkLauncher(str(archive), simulator=False, mgmt_namespace=NS, resource_cpu=1000,
                     resource_mem=8 << 30, disable_version_check=False) as launcher:
        for path in files:
            launcher.stage(str(path))
        try:
            (out / "launcher-response.txt").write_text(str(launcher.run(command)))
        finally:
            for key in DOWNLOADS:
                try:
                    launcher.download_artifact(key, str(out / key))
                    state["downloads"][key] = sha(out / key)
                except Exception as exc:
                    state["downloads"][key] = dict(error=repr(exc))
                save(out / "collection.json", state)
    save(out / "audit.json", replay(out, spec, files, archive))
    state["status"] = "passed"
    save(out / "collection.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compile", "run", "replay"])
    parser.add_argument("name", choices=list(load(HERE / "cases.json")))
    parser.add_argument("--release", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    spec, src, files = case(args.name)
    require(args.release == release(spec), "release changed")
    out = args.out.resolve()
    if args.action == "compile":
        compile_one(spec, src, out)
    else:
        archive = verify(args.build.resolve(), spec)
        if args.action == "run":
            out.mkdir(parents=True, exist_ok=False)
            run_one(out, spec, payload(spec, files, out, True), archive)
        else:
            print(json.dumps(replay(out, spec, payload(spec, files, out, False), archive)))
