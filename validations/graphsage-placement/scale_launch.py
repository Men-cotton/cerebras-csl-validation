"""Compile, run or replay one resident GraphSAGE placement."""
import argparse
import json
from pathlib import Path

import launch


HERE = Path(__file__).resolve().parent
CASES = HERE / "scale_cases.json"
ARXIV = HERE.parent / "ogb-graphsage-resident/cases/arxiv-whole-p32/input"


def case(name):
    record = launch.load(CASES)[name]
    family = record["family"]
    launch.require(family in ("baseline", "burst", "arxiv"), "scale family")
    base = HERE / "scale"
    src = (HERE / "cut" if family == "baseline" else base) / "src"
    worker = record["worker"]
    params = dict(field.split(":") for field in record["params"].split(","))
    cols, rows = int(params["C"]), int(params["R"])
    files = [launch.PORTABLE, HERE / "admit.py"]
    # launch.run_one stages flat basenames and passes the last as --fixture.
    if family == "arxiv":
        launch.require(cols == rows and cols in (256, 512), "arxiv grid")
        launch.require(worker[:3] == ["dense.py", "--width", str(cols)], "arxiv worker")
        files.extend([base / "arxiv.py", base / "dense.py", base / f"spatial{cols}.npz",
                      ARXIV / "graph.npz", *sorted(ARXIV.glob("x-*.npz")), ARXIV / "case.json"])
    else:
        launch.require(worker[:3] == ["run.py", "--pes", str(cols * rows)], "Cora worker")
        mode = worker[worker.index("--mode") + 1] if "--mode" in worker else "0"
        launch.require((family == "burst") == (mode != "0") and
                       params.get("MODE", "0") == mode and
                       int(params.get("TREE", "0")) == int("--tree" in worker), "Cora receiver")
        files.extend([base / "plan.py", base / "run.py", base / "grids.npz",
                      base / "seed7.npz", launch.CORA])
    sources = sorted(src.iterdir())
    launch.require(src / "layout.csl" in sources and
                   all(p.suffix == ".csl" and p.is_file() for p in sources), "CSL source set")
    inputs = [*files, *sources, HERE / "launch.py", Path(__file__)]
    identity = {p.name: launch.sha(p) for p in inputs}
    launch.require(len(inputs) == len(identity), "duplicate basename")
    if family == "arxiv":
        config = launch.load(ARXIV / "case.json")
        expected = {chunk["file"]: chunk["sha256"] for chunk in config["chunks"]}
        staged = {p.name: identity[p.name] for p in files if p.name.startswith("x-")}
        launch.require(staged == expected and identity["graph.npz"] == config["graph_sha256"],
                       "arxiv feature chunks or graph")
    flags = ["--arch=wse3", "--fabric-dims=762,1172", "--fabric-offsets=4,1",
             "--params=" + record["params"], "--memcpy", "--channels=1",
             "--width-west-buf=0", "--width-east-buf=0"]
    spec = dict(name=name, family=family, namespace=launch.NS, flags=flags,
                files=identity, worker=worker)
    return spec, src, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compile", "run", "replay"])
    parser.add_argument("name", choices=list(launch.load(CASES)))
    parser.add_argument("--release", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    if (args.action == "compile") != (args.build is None):
        parser.error("--build is required only for run and replay")
    spec, src, files = case(args.name)
    launch.require(args.release == launch.release(spec), "release changed")
    out = args.out.resolve()
    if args.action == "compile":
        launch.compile_one(spec, src, out)
        return
    archive = launch.verify(args.build.resolve(), spec)
    if args.action == "run":
        out.mkdir(parents=True, exist_ok=False)
        launch.run_one(out, spec, files, archive)
    else:
        print(json.dumps(launch.replay(out, spec, files, archive)))


if __name__ == "__main__":
    main()
