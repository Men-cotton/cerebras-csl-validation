"""Compile or stage a retained-batch image, return all frames, then admit its rate."""
import argparse
import json
import logging
import math
from pathlib import Path
import shutil

from retained import audit, sha
from request_range import validate_request_base

HERE = Path(__file__).resolve().parent
TUNGSTEN = HERE.parents[1]/"gcn-direct-link/replicas"


def expected_capture(backend, case, depth, request_base=None):
    if backend == "csl":
        if request_base is not None:
            raise ValueError("CSL does not support a request base")
        cfg = json.loads((case/"config.json").read_text())
        p = cfg["params"]
        data_digest = sha(case/"payload.npz")
        if data_digest != cfg["payload_sha256"]:
            raise ValueError("prepared CSL input digest mismatch")
        n = p["NX"] * p["NY"]
        nodes = cfg["nodes"]
        details = dict(backend="CSL CS-3", payload_sha256=data_digest,
                       worker_sha256=sha(HERE/"retained_worker.py"))
    else:
        desc = json.loads((case/"build.json").read_text())
        validate_request_base(desc, request_base)
        p = desc["params"]
        if (sha(case/"hardware/out/program.elf") != desc["roles"]["hardware"]["elf_sha256"]
                or sha(case/"hardware/out/out_port_map.json") != desc["ports_sha256"]):
            raise ValueError("Tungsten ELF/port map digest mismatch")
        depth = desc["retained_depth"]
        n, nodes = desc["replicas"], desc["vertices"]
        details = dict(backend="Tungsten hardware", build_sha256=sha(case/"build.json"),
                       worker_sha256=sha(TUNGSTEN/"retained_link.py"))
    if request_base is not None:
        details["request_base"] = request_base
    return dict(**details, replicas=n, depth=depth, nodes=nodes, classes=p["O"],
                frames_per_region=depth*p["C"]*p["R"]*p["L"])


def verify_return(capture, expected, clock_hz):
    record = json.loads((capture/"window.json").read_text())
    for name, value in expected.items():
        if record.get(name) != value:
            raise ValueError(f"returned {name} disagrees with submitted case or source")
    if record["device_window"].get("clock_hz") != clock_hz:
        raise ValueError("returned TSC frequency disagrees with submission")


def compiled_image(directory, contract):
    build = json.loads((directory/"compile.json").read_text())
    image = (directory/build["artifact"]).resolve()
    if (image.parent != directory.resolve() or build["contract"] != contract
            or sha(image) != build["sha256"]):
        raise ValueError("compiled CSL image does not match the requested case")
    return image


def run(args):
    from cerebras.appliance import logger  # registers appliance logging
    from cerebras.sdk.client import SdkCompiler, SdkLauncher

    if args.clock_hz is not None and (not math.isfinite(args.clock_hz) or args.clock_hz <= 0):
        raise ValueError("clock frequency must be positive and finite")
    if args.backend != "csl" and (args.compile_only or args.compiled):
        raise ValueError("compile steps apply only to CSL")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = dict(mgmt_namespace=args.namespace, resource_cpu=1000,
                   resource_mem=8 << 30, disable_version_check=False)
    contract = expected_capture(args.backend, args.input.resolve(), args.depth, args.request_base)
    if args.backend == "csl":
        if args.depth is None or args.depth < 1:
            raise ValueError("give --depth for a CSL compile")
        case = args.input.resolve()
        p = json.loads((case/"config.json").read_text())["params"]
        n = p["NX"] * p["NY"]
        params = ",".join(f"{key}:{value}" for key, value in sorted(dict(p, DEPTH=args.depth).items()))
        flags = (f"--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --params={params} "
                 "--memcpy --channels=1 --width-west-buf=0 --width-east-buf=0 --max-parallelism=1 -o out")
        sources = [HERE/"layout.csl", HERE/"pe.csl"]
        compile_contract = dict(flags=flags, namespace=args.namespace, case_sha256=sha(case/"config.json"),
                                sources={path.name: sha(path) for path in sources})
        if args.compiled:
            image = compiled_image(args.compiled, compile_contract)
        else:
            source = out/"src"
            source.mkdir()
            for path in sources:
                shutil.copyfile(path, source/path.name)
            with SdkCompiler(**options) as compiler:
                image = Path(compiler.compile(str(source), "layout.csl", flags, str(out))).resolve()
            if image.parent != out or not image.is_file():
                raise ValueError("unexpected compiler artifact")
            record = dict(artifact=image.name, sha256=sha(image), contract=compile_contract)
            (out/"compile.json").write_text(json.dumps(record, indent=2)+"\n")
            if args.compile_only:
                return
        image_hash = sha(image)
        inputs = [HERE/"retained_worker.py", case/"config.json", case/"payload.npz"]
        command = "cs_python retained_worker.py out . capture --cmaddr %CMADDR%"
    else:
        if args.depth is not None:
            raise ValueError("Tungsten batch depth is fixed in its initialized ELF")
        build = args.input.resolve()
        desc = json.loads((build/"build.json").read_text())
        if desc.get("retained_clock") != "origin_start_join_v1":
            raise ValueError("expected retained batch firmware")
        n = desc["replicas"]
        image = out/"bundle"
        (image/"out").mkdir(parents=True)
        for name in ("program.elf", "out_port_map.json"):
            shutil.copyfile(build/"hardware/out"/name, image/"out"/name)
        image_hash = sha(image/"out/program.elf")
        inputs = [TUNGSTEN/"retained_link.py", build/"build.json", HERE/"request_range.py"]
        command = "cs_python retained_link.py build.json out capture --cmaddr %CMADDR%"
        if args.request_base is not None:
            command += f" --request-base {args.request_base}"
    (out/"submitted-contract.json").write_text(json.dumps(dict(**contract, image_sha256=image_hash,
                                                 clock_hz=args.clock_hz), indent=2)+"\n")
    if args.clock_hz:
        command += f" --clock-hz {args.clock_hz}"
    command += ' > worker.log 2>&1; rc=$?; echo "$rc" > worker-exit.txt; exit "$rc"'
    (out/"capture").mkdir()
    errors = {}
    with SdkLauncher(str(image), simulator=False, **options) as launcher:
        for path in [*inputs, HERE/"batch_timing.py"]:
            launcher.stage(str(path))
        try:
            (out/"launcher-response.txt").write_text(str(launcher.run(command)))
        finally:
            names = ["worker.log", "worker-exit.txt", "capture/window.json"]
            for name in [*names, *(f"capture/frames-{i}.npy" for i in range(n))]:
                try:
                    launcher.download_artifact(name, str(out/name))
                except Exception as exc:
                    errors[name] = str(exc)
            (out/"collection-errors.json").write_text(json.dumps(errors, indent=2)+"\n")
    if errors or (out/"worker-exit.txt").read_text().strip() != "0":
        raise RuntimeError("incomplete worker or frame return")
    verify_return(out/"capture", contract, args.clock_hz)
    result = audit(out/"capture", args.oracle)
    result["image_sha256"] = image_hash
    (out/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["csl", "tungsten"])
    parser.add_argument("input", type=Path, help="prepared CSL case or Tungsten build directory")
    parser.add_argument("oracle", type=Path, help="original E233 tensor archive")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--request-base", type=int)
    compile_mode = parser.add_mutually_exclusive_group()
    compile_mode.add_argument("--compile-only", action="store_true", help="return after saving the CSL compile artifact")
    compile_mode.add_argument("--compiled", type=Path, help="launch a previous --compile-only artifact")
    parser.add_argument("--namespace", default="job-operator")
    parser.add_argument("--clock-hz", type=float, help="verified device TSC rate for this execution")
    logging.basicConfig(level=logging.INFO)
    run(parser.parse_args())
