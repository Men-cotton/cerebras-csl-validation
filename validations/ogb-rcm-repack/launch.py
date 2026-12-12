"""Stage one application from the retained CS-3 compiler archive. No compilation or retry."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ogb-graphsage-resident/window-cache/rcm-final"
SIM = BASE.parent / "base/sim"
sys.path.insert(0, str(BASE))
import appliance
from inventory import read, save, sha, require

DOWNLOADS = ("worker.log", "worker-exit.txt", "loaded.json", "capture/result.json", "capture/raw.npy")


def worker(stage, pin, action, *args):
    subprocess.run([sys.executable, "-B", str(stage / "experiment.py"), action, pin, *map(str, args)],
                   cwd=stage, check=True)


def prepare(stage, pin):
    stage.mkdir()
    release = HERE / "release-repack.json"
    require(sha(release) == pin, "repack manifest")
    record = read(release)
    require(sha(HERE / "launch.py") == record["launcher"]
            and sha(HERE / "planner.py") == record["planner"]
            and {p: sha(BASE / p) for p in record["upstream"]} == record["upstream"], "launcher provenance")
    archive, sdk = appliance.prepare(stage, record["base"])
    require(all(frame["ordered_logits_sha256"] == record["sdk_logits"] for frame in sdk["frames"]),
            "original SDK logits")
    for name in ("experiment.py", "plan.json", "release-repack.json"):
        shutil.copyfile(HERE / name, stage / name)
    worker(stage, pin, "check")
    return archive


def run(stage, archive, pin, out, namespace):
    from cerebras.sdk.client import SdkLauncher
    out.mkdir(parents=True, exist_ok=False)
    (out / "capture").mkdir()
    state = dict(repack=pin, archive_sha256=sha(archive), downloads={}, numerical_status="pending")
    save(out / "collection.json", state)
    for name in ("build.json", "fixture.json", "release-repack.json", "plan.json"):
        shutil.copyfile(stage / name, out / name)
    payload = Path(shutil.make_archive(str(stage.parent / "repack-payload"), "zip", stage))
    unpack = shlex.join(["cs_python", "-m", "zipfile", "-e", payload.name, stage.name])
    command = shlex.join(["timeout", "--signal=INT", "--kill-after=30s", "3600s",
                          "cs_python", "-B", stage.name + "/experiment.py", "run", pin,
                          "--artifact", "out", "--cmaddr", "%CMADDR%"])
    with SdkLauncher(str(archive), simulator=False, mgmt_namespace=namespace,
                     resource_cpu=1000, resource_mem=8 << 30, disable_version_check=False) as launcher:
        try:
            launcher.stage(str(payload))
            reply = launcher.run(f"({unpack} && {command}) >worker.log 2>&1; "
                                 'rc=$?; echo "$rc" >worker-exit.txt; exit "$rc"')
            (out / "launcher-response.txt").write_text(str(reply))
        finally:
            for name in DOWNLOADS:
                try:
                    remote = name if name.startswith("worker") else stage.name + "/" + name
                    launcher.download_artifact(remote, str(out / name))
                    state["downloads"][name] = {"sha256": sha(out / name)}
                except Exception as exc:
                    state["downloads"][name] = {"error": repr(exc)}
                save(out / "collection.json", state)
    replay(stage, pin, out, out / "replay.json")
    state["numerical_status"] = "passed"
    save(out / "collection.json", state)


def replay(stage, pin, out, destination):
    state = read(out / "collection.json")
    desc = read(stage / "build.json")
    require(state["repack"] == pin and state["archive_sha256"] == desc["archive_sha256"]
            and state["downloads"] == {n: {"sha256": sha(out / n)} for n in DOWNLOADS}
            and (out / "worker-exit.txt").read_text().strip() == "0", "complete successful collection")
    for name in ("build.json", "fixture.json", "release-repack.json", "plan.json"):
        require(sha(stage / name) == sha(out / name), "returned " + name)
    require(read(out / "loaded.json") == dict(repack=pin, release_sha256=sha(stage / "release.json"),
            build_sha256=sha(stage / "build.json"), fixture_sha256=sha(stage / "fixture.json"),
            inventory=desc["inventory"]), "loaded CS-3 application and memcpy helpers")
    worker(stage, pin, "replay", "--capture", out / "capture", "--output", destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "simulate", "run", "replay"))
    p.add_argument("--release", required=True)
    p.add_argument("--namespace", default="job-operator")
    p.add_argument("--out", type=Path)
    p.add_argument("--result", type=Path)
    a = p.parse_args()
    if a.action != "check" and not a.out:
        p.error("--out required")
    if a.action == "replay" and not a.result:
        p.error("--result required")
    with tempfile.TemporaryDirectory(prefix="repack-") as tmp:
        stage = Path(tmp) / "repack-case"
        archive = prepare(stage, a.release)
        if a.action == "check":
            return
        out = a.out.resolve()
        if a.action == "simulate":
            out.mkdir(parents=True, exist_ok=False)
            extra = ["--simulator", SIM, "--capture", out / "capture"]
            worker(stage, a.release, "simulate", *extra)
            worker(stage, a.release, "replay", *extra, "--output", out / "replay.json")
        elif a.action == "replay":
            replay(stage, a.release, out, a.result.resolve())
        else:
            run(stage, archive, a.release, out, a.namespace)


if __name__ == "__main__":
    main()
