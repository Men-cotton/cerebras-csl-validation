"""Launch one physical implementation, then independently check its downloaded return."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
import statistics
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "resident"))
from graph import load_case, read, require, save, sha
from physical import checked_case, images_in_archive
from measure import reference, errors
from transport import fetch

CASE = "arxiv-whole-p32"


def verify_return(out, folder, desc):
    with zipfile.ZipFile(out/"capture.zip") as z:
        require(sorted(z.namelist()) == ["outputs.npz", "result.json"], "return inventory")
        for name in z.namelist():
            with z.open(name) as src, (out/name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
    report = read(out/"result.json")
    expected_image = desc["roles"]["hardware"]["elf"] if desc["language"] == "tungsten" else desc["elf"]
    require(report["image"] == expected_image and report["language"] == desc["language"]
            and report["role"] == "hardware" and report["platform"] == {"system":True, "simulation":False},
            "loaded hardware identity")
    require(report["build_sha256"] == sha(out/"build.json") and report["source_sha256"] == sha(HERE/"measure.py")
            and report["case_sha256"] == sha(folder/"input/case.json")
            and report["checkpoint_sha256"] == sha(folder/"provenance/weights.npz")
            and report["outputs_sha256"] == sha(out/"outputs.npz"), "source or output identity")
    require((report["warmup"], report["repeats"], report["frames_per_inference"], report["test_correct"],
             report["test_count"]) == (10,30,1323,31544,48603), "physical dimensions, schedule or accuracy")
    _, g = load_case(folder/"input")
    refs = reference(g, folder/"provenance/weights.npz")
    with np.load(out/"outputs.npz", allow_pickle=False) as z:
        hashes = []
        for name, expected in zip(("hidden","logits"), refs):
            actual = z[name]
            require(actual.shape == expected.shape and actual.dtype == np.float32, "full output shape/type")
            errors(actual, expected)
            hashes.append(hashlib.sha256(actual).hexdigest())
        pred = z["logits"].argmax(axis=1)
        np.testing.assert_array_equal(pred, refs[1].argmax(axis=1))
        np.testing.assert_array_equal(pred, g["gpu_prediction"])
    samples = report["samples"]
    require(len(samples) == 40, "complete repetitions")
    previous = -1
    for i,s in enumerate(samples):
        start, received, assembled = (s[k] for k in ("start_ns","last_receive_ns","assembled_ns"))
        require(s["epoch"] == i+1 and s["warmup"] == (i < 10) and s["tensor_sha256"] == hashes and
                previous < start < received <= assembled and
                (received-start, assembled-start) == (s["host_completion_ns"], s["host_assembled_ns"]),
                "sample clocks or output hashes")
        previous = assembled
    for k,field in (("median_completion_ns","host_completion_ns"),("median_assembled_ns","host_assembled_ns")):
        require(statistics.median(s[field] for s in samples[10:]) == report[k], "median")


def launch(language, output, compiled):
    from cerebras.appliance import logger  # Enable SDK job-ID logging.
    from cerebras.sdk.client import SdkLauncher
    logging.basicConfig(level=logging.INFO)
    folder, _, native, original = checked_case(CASE)
    output.mkdir(parents=True, exist_ok=False)
    if language == "csl":
        r = read(compiled)
        artifact = compiled.parent/r["artifact"]
        flags = ["--fabric-dims=762,1172" if arg.startswith("--fabric-dims=") else arg for arg in native["flags"]]
        require(artifact.parent == compiled.parent and sha(artifact) == r["sha256"]
                and images_in_archive(artifact) == r["elf"] and flags == r["flags"]
                and sha(folder/"release.json") == r["release_sha256"], "compiled native artifact")
        desc = dict(native, role="hardware", elf=r["elf"], flags=flags)
    else:
        desc = read(HERE/"tungsten/build.json")
        require(desc["params"] == original["params"] and desc["frame_count_bits"] == 32,
                "unchanged compute geometry, wide loop")
        artifact = output/"bundle"
        shutil.copytree(HERE/"tungsten/hardware/out", artifact/"out")
        require(sha(artifact/"out/program.elf") == desc["roles"]["hardware"]["elf"]
                and sha(artifact/"out/out_port_map.json") == desc["port_map_sha256"], "Direct Link artifact")
    save(output/"build.json", desc)
    inputs = folder/"input"
    files = [HERE/"measure.py", ROOT/"resident/run.py", ROOT/"resident/graph.py", ROOT/"resident/transport.py",
             ROOT/"transfer/rectangles.py", folder/"provenance/weights.npz", output/"build.json",
             inputs/"case.json", inputs/"graph.npz", *[inputs/c["file"] for c in read(inputs/"case.json")["chunks"]]]
    command = ('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cs_python -B measure.py . . weights.npz out measured '
               '--cmaddr %CMADDR% > worker.log 2>&1; rc=$?; echo "$rc" > worker-exit.txt; exit "$rc"')
    with SdkLauncher(str(artifact), simulator=False, mgmt_namespace="job-operator", resource_cpu=1000,
                     resource_mem=8 << 30, disable_version_check=False) as launcher:
        for f in files:
            launcher.stage(str(f))
        try:
            (output/"response.txt").write_text(str(launcher.run(command)))
        finally:
            launcher.download_artifact("worker.log", str(output/"worker.log"))
            launcher.download_artifact("worker-exit.txt", str(output/"worker-exit.txt"))
        require((output/"worker-exit.txt").read_text().strip() == "0", "device worker failed")
        save(output/"collection.json", fetch(launcher,output))
    verify_return(output, folder, desc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["csl","tungsten"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiled", type=Path)
    a = parser.parse_args()
    if (a.language == "csl") != (a.compiled is not None):
        parser.error("the native launcher requires its compile receipt")
    launch(a.language, a.output.resolve(), a.compiled.resolve() if a.compiled else None)
