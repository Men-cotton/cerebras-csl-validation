"""Run 2D column-sharded resident training (T1 or T2) on CS-3 or simulator and audit against FP64."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(build_dir: Path, case_dir: Path, out_dir: Path, cmaddr: str | None = None):
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime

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
        if arr.dtype == np.uint16:
            u32 = flat.astype(np.uint32)
            dt = MemcpyDataType.MEMCPY_16BIT
        else:
            u32 = flat.view(np.uint32)
            dt = MemcpyDataType.MEMCPY_32BIT
        runtime.memcpy_h2d(sym, u32, 0, 0, c, r, arr.shape[1], **base, data_type=dt)

    def d2h(name, count, dtype):
        sym = runtime.get_id(name)
        buf = np.zeros(pes * count, dtype=np.uint32)
        dt = MemcpyDataType.MEMCPY_16BIT if dtype == np.uint16 else MemcpyDataType.MEMCPY_32BIT
        runtime.memcpy_d2h(buf, sym, 0, 0, c, r, count, **base, data_type=dt)
        if dtype == np.uint16:
            return buf.astype(np.uint16).reshape(pes, count)
        return buf.view(dtype).reshape(pes, count)

    out_dir.mkdir(parents=True, exist_ok=True)
    runtime.load()
    runtime.run()
    try:
        for name, arr in arrays.items():
            h2d(name, arr)
        runtime.launch("f_run", nonblock=False)

        w0_pe = d2h("w0", p["FW"] * p["H"], np.float32)
        w1_pe = d2h("w1", p["H"] * p["O"], np.float32)
        logits_pe = d2h("logits", p["L"] * p["O"], np.float32)
        loss_pe = d2h("loss_hist", p["MAX_STEPS"], np.float32)
        clocks = d2h("clocks", 9, np.uint16)
        stats = d2h("stats", 8, np.uint32)
    finally:
        runtime.stop()

    assert np.all(stats[:, 0] == 0x600d), f"unexpected stats[0]: {stats[:, 0]}"
    assert np.all(stats[:, 3] == meta["steps"]), f"unexpected epoch count: {stats[:, 3]}"

    for pe in range(1, pes):
        np.testing.assert_array_equal(w1_pe[0].view(np.uint32), w1_pe[pe].view(np.uint32))
        np.testing.assert_array_equal(loss_pe[0, :meta["steps"]].view(np.uint32), loss_pe[pe, :meta["steps"]].view(np.uint32))
    for x in range(c):
        for y in range(1, r):
            np.testing.assert_array_equal(w0_pe[x].view(np.uint32), w0_pe[y * c + x].view(np.uint32))

    f0 = refs["w0"].shape[0]
    w0_dev = np.zeros((f0, p["H"]), dtype=np.float32)
    for x in range(c):
        cols_x = len(range(x, f0, c))
        w0_dev[x::c] = w0_pe[x, :cols_x * p["H"]].reshape(cols_x, p["H"])
    w1_dev = w1_pe[0].reshape(p["H"], p["O"])

    n = meta["nodes"]
    p1_dev = np.zeros((n, p["O"]), dtype=np.float32)
    valid = nodes >= 0
    p1_dev[nodes[valid]] = logits_pe.reshape(pes, p["L"], p["O"])[valid]

    ts = clocks.reshape(pes, 3, 3).astype(np.int64) @ np.array([1, 65536, 1 << 32], dtype=np.int64)
    post_barrier = (ts[:, 1] - ts[:, 0]) % (1 << 48)
    inclusive = (ts[:, 1] - ts[:, 2]) % (1 << 48)

    losses_dev = loss_pe[0, :meta["steps"]].astype(np.float64)
    losses_ref = refs["losses"]
    w0_err = float(np.max(np.abs(w0_dev.astype(np.float64) - refs["w0"])))
    w1_err = float(np.max(np.abs(w1_dev.astype(np.float64) - refs["w1"])))
    loss_err = float(np.max(np.abs(losses_dev - losses_ref)))
    p1_err = float(np.max(np.abs(p1_dev.astype(np.float64) - refs["last_p1"])))

    assert loss_err < 1e-4, f"loss error too high: {loss_err}"
    assert w0_err < 1e-4, f"w0 error too high: {w0_err}"
    assert w1_err < 1e-4, f"w1 error too high: {w1_err}"
    assert p1_err < 1e-4, f"last_p1 error too high: {p1_err}"

    labels = refs["labels"]
    tr = refs["train_indices"]
    va = refs["validation_indices"]
    pred_dev = p1_dev.argmax(1)
    train_acc = float(np.mean(pred_dev[tr] == labels[tr]))
    val_acc = float(np.mean(pred_dev[va] == labels[va]))

    slowest = int(post_barrier.argmax())
    report = dict(
        mode=meta["mode"],
        backend="hardware" if cmaddr else "simulator",
        params=p,
        nodes=n,
        steps=meta["steps"],
        lr=meta["lr"],
        max_pe_cycles_post_barrier=int(post_barrier.max()),
        cycles_per_epoch=float(post_barrier.max()) / meta["steps"],
        median_pe_cycles_post_barrier=float(np.median(post_barrier)),
        max_pe_cycles_inclusive=int(inclusive.max()),
        slowest_pe_xy=[slowest % c, slowest // c],
        losses_device=losses_dev.tolist(),
        losses_fp64=losses_ref.tolist(),
        max_abs_loss_err=loss_err,
        max_abs_w0_err=w0_err,
        max_abs_w1_err=w1_err,
        max_abs_last_p1_err=p1_err,
        device_train_acc=train_acc,
        device_val_acc=val_acc,
        replicas_bitwise_equal=True,
    )
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "capture.npz",
        w0=w0_dev,
        w1=w1_dev,
        last_p1=p1_dev,
        losses=losses_dev,
        clocks=clocks,
        stats=stats,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("case", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cmaddr")
    args = ap.parse_args()
    report = run(args.build, args.case, args.output, args.cmaddr)
    print(json.dumps({k: report[k] for k in (
        "mode", "backend", "nodes", "steps",
        "max_pe_cycles_post_barrier", "cycles_per_epoch",
        "max_abs_loss_err", "max_abs_w0_err", "max_abs_w1_err", "max_abs_last_p1_err",
        "device_train_acc", "device_val_acc", "replicas_bitwise_equal",
    )}, indent=2))


if __name__ == "__main__":
    main()
