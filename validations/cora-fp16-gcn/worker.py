"""Run packed-wavelet FP16 GCN inference on CS-3 or SDK simulator and audit against FP64."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(build_dir: Path, case_dir: Path, out_dir: Path, cmaddr: str | None = None,
        warmup: int = 1, runs: int = 5):
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime

    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be >= 0 and runs must be >= 1")
    meta = json.loads((case_dir / "meta.json").read_text())
    if sha(case_dir / "inputs.npz") != meta["inputs_sha256"]:
        raise ValueError("inputs.npz sha256 mismatch")
    if sha(case_dir / "reference.npz") != meta["reference_sha256"]:
        raise ValueError("reference.npz sha256 mismatch")

    p = meta["params"]
    c, r, pes = p["C"], p["R"], p["C"] * p["R"]
    arrays = dict(np.load(case_dir / "inputs.npz", allow_pickle=False))
    refs = dict(np.load(case_dir / "reference.npz", allow_pickle=False))
    nodes = np.load(case_dir / "nodes.npy")

    options = dict(cmaddr=cmaddr) if cmaddr else dict(simfab_numthreads=1, suppress_simfab_trace=True)
    runtime = SdkRuntime(str(build_dir), **options)
    base = dict(order=MemcpyOrder.ROW_MAJOR, streaming=False, nonblock=False)

    def h2d(name, arr):
        sym = runtime.get_id(name)
        flat = np.ascontiguousarray(arr).ravel()
        if arr.dtype == np.float16:
            u32 = flat.view(np.uint16).astype(np.uint32)
            dt = MemcpyDataType.MEMCPY_16BIT
        elif arr.dtype == np.uint16:
            u32 = flat.astype(np.uint32)
            dt = MemcpyDataType.MEMCPY_16BIT
        else:
            u32 = flat.view(np.uint32)
            dt = MemcpyDataType.MEMCPY_32BIT
        runtime.memcpy_h2d(sym, u32, 0, 0, c, r, arr.shape[1], **base, data_type=dt)

    def d2h(name, count, dtype):
        sym = runtime.get_id(name)
        buf = np.zeros(pes * count, dtype=np.uint32)
        dt = MemcpyDataType.MEMCPY_16BIT if dtype in (np.float16, np.uint16) else MemcpyDataType.MEMCPY_32BIT
        runtime.memcpy_d2h(buf, sym, 0, 0, c, r, count, **base, data_type=dt)
        if dtype == np.float16:
            return buf.astype(np.uint16).view(np.float16).reshape(pes, count)
        if dtype == np.uint16:
            return buf.astype(np.uint16).reshape(pes, count)
        return buf.view(dtype).reshape(pes, count)

    weights = np.array([1, 65536, 1 << 32], dtype=np.int64)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_records = []
    runtime.load()
    runtime.run()
    try:
        for name, arr in arrays.items():
            h2d(name, arr)
        for _ in range(warmup):
            runtime.launch("f_run", nonblock=False)
        for idx in range(runs):
            runtime.launch("f_run", nonblock=False)
            clocks = d2h("clocks", 9, np.uint16)
            ts = clocks.reshape(pes, 3, 3).astype(np.int64) @ weights
            post_barrier = (ts[:, 1] - ts[:, 0]) % (1 << 48)
            inclusive = (ts[:, 1] - ts[:, 2]) % (1 << 48)
            slowest = int(post_barrier.argmax())
            run_records.append(dict(
                run=idx,
                max_pe_cycles_post_barrier=int(post_barrier.max()),
                median_pe_cycles_post_barrier=float(np.median(post_barrier)),
                max_pe_cycles_inclusive=int(inclusive.max()),
                slowest_pe_xy=[slowest % c, slowest // c],
            ))
        pre_pe = d2h("pre", p["L"] * p["H"], np.float16)
        logits_pe = d2h("logits", p["L"] * p["O"], np.float16)
        stats = d2h("stats", 8, np.uint32)
        traffic = d2h("traffic", 4, np.uint32)
    finally:
        runtime.stop()

    assert np.all(stats[:, 0] == 0x600d), f"unexpected stats[0]: {stats[:, 0]}"
    n = meta["nodes"]
    pre_out = np.zeros((n, p["H"]), dtype=np.float16)
    logits_out = np.zeros((n, p["O"]), dtype=np.float16)
    valid = nodes >= 0
    pre_out[nodes[valid]] = pre_pe.reshape(pes, p["L"], p["H"])[valid]
    logits_out[nodes[valid]] = logits_pe.reshape(pes, p["L"], p["O"])[valid]
    assert np.all(logits_out[:, 7] == 0.0), "non-zero padding column in logits"

    logits_7 = logits_out[:, :7].astype(np.float64)
    ref_logits = refs["logits_fp64"]
    ref_pre = refs["pre_fp64"]
    pred_dev = logits_7.argmax(1)
    pred_ref = ref_logits.argmax(1)
    mismatches = int(np.count_nonzero(pred_dev != pred_ref))
    labels = refs["labels"]
    va = refs["validation_indices"]
    tr = refs["train_indices"]
    val_correct = int(np.count_nonzero(pred_dev[va] == labels[va]))
    assert mismatches == 0, f"argmax mismatches vs fp64: {mismatches}"
    if n == 2708:
        assert val_correct == 402, f"unexpected val_correct {val_correct} != 402"

    max_cycles_list = [r["max_pe_cycles_post_barrier"] for r in run_records]
    report = dict(
        backend="hardware" if cmaddr else "simulator",
        params=p,
        nodes=n,
        warmup=warmup,
        runs=runs,
        min_cycles_post_barrier=int(min(max_cycles_list)),
        median_cycles_post_barrier=float(np.median(max_cycles_list)),
        max_cycles_post_barrier=int(max(max_cycles_list)),
        max_pe_cycles_post_barrier=run_records[-1]["max_pe_cycles_post_barrier"],
        median_pe_cycles_post_barrier=run_records[-1]["median_pe_cycles_post_barrier"],
        max_pe_cycles_inclusive=run_records[-1]["max_pe_cycles_inclusive"],
        slowest_pe_xy=run_records[-1]["slowest_pe_xy"],
        run_cycles=run_records,
        argmax_mismatches_vs_fp64=mismatches,
        train_correct=int(np.count_nonzero(pred_dev[tr] == labels[tr])),
        train_total=int(len(tr)),
        validation_correct=val_correct,
        validation_total=int(len(va)),
        max_abs_pre_vs_fp64=float(np.max(np.abs(pre_out.astype(np.float64) - ref_pre))),
        max_abs_logits_vs_fp64=float(np.max(np.abs(logits_7 - ref_logits))),
        rel_l2_logits_vs_fp64=float(np.linalg.norm(logits_7 - ref_logits) / np.linalg.norm(ref_logits)),
        mp_packets_sent=int(traffic[:, 0].sum()),
        mp_packets_recv=int(traffic[:, 1].sum()),
        mp_word_hops_observed=int(traffic[:, 2].sum()),
    )
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "capture.npz",
        pre=pre_out,
        logits=logits_7.astype(np.float16),
        clocks=clocks,
        stats=stats,
        traffic=traffic,
        run_post_barrier=np.array(max_cycles_list, dtype=np.int64),
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("case", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cmaddr")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    report = run(args.build, args.case, args.output, args.cmaddr, args.warmup, args.runs)
    print(json.dumps({k: report[k] for k in (
        "backend", "nodes", "warmup", "runs",
        "min_cycles_post_barrier", "median_cycles_post_barrier", "max_cycles_post_barrier",
        "argmax_mismatches_vs_fp64", "validation_correct", "validation_total",
        "max_abs_logits_vs_fp64", "rel_l2_logits_vs_fp64",
    )}, indent=2))


if __name__ == "__main__":
    main()
