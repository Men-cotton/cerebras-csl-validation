"""Compile or launch a 2D column-sharded full-Cora GCN training case (T1 or T2) on CS-3."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_compile_contract(case: Path, namespace: str) -> tuple[str, dict, list[Path]]:
    meta = json.loads((case / "meta.json").read_text())
    mode = meta["mode"]
    if mode not in ("t1", "t2"):
        raise ValueError(f"unsupported training mode: {mode}")
    p = meta["params"]
    params = ",".join(f"{key}:{value}" for key, value in sorted(p.items()))
    flags = (
        f"--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1 --params={params} "
        "--memcpy --channels=1 --width-west-buf=0 --width-east-buf=0 --max-parallelism=1 -o out"
    )
    sources = [HERE / f"csl/layout_{mode}.csl", HERE / f"csl/pe_{mode}.csl"]
    contract = dict(
        mode=mode,
        flags=flags,
        namespace=namespace,
        case_sha256=sha(case / "meta.json"),
        sources={path.name: sha(path) for path in sources},
    )
    return flags, contract, sources


def compiled_image(directory: Path, contract: dict) -> Path:
    build = json.loads((directory / "compile.json").read_text())
    image = (directory / build["artifact"]).resolve()
    if (
        image.parent != directory.resolve()
        or build["contract"] != contract
        or sha(image) != build["sha256"]
    ):
        raise ValueError("compiled CSL image does not match the requested case")
    return image


def run(args, compiler_cls=None, launcher_cls=None):
    if compiler_cls is None or launcher_cls is None:
        from cerebras.appliance import logger  # noqa: F401
        from cerebras.sdk.client import SdkCompiler, SdkLauncher
        compiler_cls = compiler_cls or SdkCompiler
        launcher_cls = launcher_cls or SdkLauncher

    case = args.input.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = dict(
        mgmt_namespace=args.namespace,
        resource_cpu=1000,
        resource_mem=8 << 30,
        disable_version_check=False,
    )
    flags, compile_contract, sources = build_compile_contract(case, args.namespace)

    if args.compiled:
        image = compiled_image(args.compiled, compile_contract)
    else:
        source = out / "src"
        source.mkdir()
        for path in sources:
            shutil.copyfile(path, source / path.name)
        with compiler_cls(**options) as compiler:
            image = Path(compiler.compile(str(source), sources[0].name, flags, str(out))).resolve()
        if image.parent != out or not image.is_file():
            raise ValueError("unexpected compiler artifact")
        record = dict(artifact=image.name, sha256=sha(image), contract=compile_contract)
        (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
        if args.compile_only:
            return

    image_hash = sha(image)
    inputs = [
        HERE / "worker.py",
        case / "meta.json",
        case / "inputs.npz",
        case / "reference.npz",
        case / "nodes.npy",
    ]
    command = (
        "cs_python worker.py out . capture --cmaddr %CMADDR% "
        '> worker.log 2>&1; rc=$?; echo "$rc" > worker-exit.txt; exit "$rc"'
    )
    (out / "capture").mkdir()
    errors = {}
    with launcher_cls(str(image), simulator=False, **options) as launcher:
        for path in inputs:
            launcher.stage(str(path))
        try:
            (out / "launcher-response.txt").write_text(str(launcher.run(command)))
        finally:
            for name in ("worker.log", "worker-exit.txt", "capture/audit.json", "capture/capture.npz"):
                try:
                    launcher.download_artifact(name, str(out / name))
                except Exception as exc:
                    errors[name] = str(exc)
            (out / "collection-errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    if errors or (out / "worker-exit.txt").read_text().strip() != "0":
        raise RuntimeError("incomplete worker or capture return")

    result = json.loads((out / "capture/audit.json").read_text())
    if (
        not result.get("replicas_bitwise_equal")
        or result.get("steps") != 50
        or result.get("nodes") != 2708
    ):
        raise ValueError("unexpected replica equality, epoch count, or node count")
    for key in ("max_abs_loss_err", "max_abs_w0_err", "max_abs_w1_err", "max_abs_last_p1_err"):
        if not (result[key] < 1e-4):
            raise ValueError(f"{key} exceeded tolerance: {result[key]}")
    result["image_sha256"] = image_hash
    result["case"] = case.name
    (out / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="prepared case directory")
    parser.add_argument("output", type=Path, help="new output directory")
    compile_mode = parser.add_mutually_exclusive_group()
    compile_mode.add_argument("--compile-only", action="store_true", help="return after saving compile artifact")
    compile_mode.add_argument("--compiled", type=Path, help="launch a previous --compile-only artifact")
    parser.add_argument("--namespace", default="job-operator")
    logging.basicConfig(level=logging.INFO)
    run(parser.parse_args())
