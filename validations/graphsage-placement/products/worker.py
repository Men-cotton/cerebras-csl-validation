"""Run one loaded WSE-3 image or recheck its captured FP32 logits and clocks."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from interval import FIXTURE_SHA, P, Q, R, audit, load, pack, require


SCHEDULE = [1., .5, 1.]
LENGTH = 9 + R * Q
STATIC = ("csr", "inverse", "weights")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_info(path):
    params = json.loads((path / "out.json").read_text())["params"]
    require(int(params["P"]) == P and int(params["DEPTH"]) in (0, 1, 2, 4),
            "expected P32 source pipeline")
    files = {f.name: sha(f) for f in (path / "bin").glob("*.elf")}
    require(set(files) == {f"out_{i}_0.elf" for i in range(P)}, "application inventory")
    return dict(depth=int(params["DEPTH"]), elf=files)


def capture(args, z):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform,
    )

    require(not args.output.exists(), "capture already exists")
    static_csr, inputs, _ = pack(z)
    image = image_info(args.artifact)
    hardware = bool(args.cmaddr)
    platform = get_platform(args.cmaddr, SimfabConfig(num_threads=1, suppress_trace=True),
                            SdkTarget.WSE3)
    require(platform.is_system() == hardware and platform.is_simulation() != hardware,
            "unexpected target")
    role = "hardware" if hardware else "simulator"
    dev = SdkRuntime(str(args.artifact), cmaddr=args.cmaddr,
                     **({} if hardware else dict(simfab_numthreads=1, suppress_simfab_trace=True)))
    flags = dict(streaming=False, nonblock=False, order=MemcpyOrder.ROW_MAJOR,
                 data_type=MemcpyDataType.MEMCPY_32BIT)
    reply = np.empty((3 * args.repeats, P, LENGTH), np.uint32)
    records = []
    setup = []
    scales = SCHEDULE * args.repeats
    dev.load()
    dev.run()
    try:
        symbols = {name: dev.get_id(name) for name in (*STATIC, "features", "reply")}
        for name, data in zip(STATIC, (static_csr, z["inv"], z["weights"][-33 * Q:])):
            buf = np.ascontiguousarray(data).view(np.uint32).ravel()
            broadcast = name == "weights"
            fn = dev.memcpy_h2d_rowbcast if broadcast else dev.memcpy_h2d
            count = buf.size if broadcast else buf.size // P
            start = now()
            fn(symbols[name], buf, 0, 0, P, 1, count, **flags)
            setup.append([buf.size, now() - start])

        for index, scale in enumerate(scales):
            # Keep CPU tensor preparation and capture I/O outside the measured interval.
            buf = (inputs * np.float32(scale)).view(np.uint32).ravel()
            out = reply[index].ravel()
            start = now()
            dev.memcpy_h2d(symbols["features"], buf, 0, 0, P, 1, buf.size // P, **flags)
            after_dma = now()
            dev.launch("infer", nonblock=False)
            after_launch = now()
            dev.memcpy_d2h(out, symbols["reply"], 0, 0, P, 1, LENGTH, **flags)
            end = now()
            records.append([buf.size, after_dma - start, after_launch - after_dma, end - after_launch])
    finally:
        dev.stop()

    np.savez_compressed(args.output, reply=reply, scales=scales, records=records, setup=setup,
                        role=role, stopped=True, image=json.dumps(image, sort_keys=True),
                        fixture=FIXTURE_SHA, source=[sha(Path(__file__)),
                                                    sha(Path(__file__).with_name("interval.py"))])


def replay(args, z):
    with np.load(args.output, allow_pickle=False) as f:
        a = dict(f)
    n = 3 * args.repeats
    role = str(a["role"])
    require(role in ("hardware", "simulator") and a["stopped"] and a["fixture"] == FIXTURE_SHA,
            "platform, stop and fixture identity")
    np.testing.assert_array_equal(a["source"], [sha(Path(__file__)),
                                                sha(Path(__file__).with_name("interval.py"))])
    image = json.loads(str(a["image"]))
    require(image["depth"] in (0, 1, 2, 4) and
            set(image["elf"]) == {f"out_{i}_0.elf" for i in range(P)}, "source geometry")
    if args.artifact is not None:
        require(image == image_info(args.artifact), "artifact changed")
    raw, records = a["reply"], a["records"]
    require(raw.shape == (n, P, LENGTH) and raw.dtype == np.uint32 and
            records.shape == (n, 4) and a["setup"].shape == (3, 2) and
            np.all(records > 0) and np.all(a["setup"] > 0), "incomplete capture")
    np.testing.assert_array_equal(a["scales"], SCHEDULE * args.repeats)
    np.testing.assert_array_equal(a["setup"][:, 0], [30848, 384, 1584])
    np.testing.assert_array_equal(records[:, 0], [71680] * n)
    results = []
    by_scale = {}
    for i, scale in enumerate(a["scales"]):
        limbs = raw[i, :, :9].reshape(P, 3, 3)
        require(limbs.max() < 65536, "invalid 48-bit timestamp limb")
        ticks = limbs @ np.array([1, 65536, 1 << 32], np.int64)
        cycles = np.diff(ticks, axis=1) % (1 << 48)
        require(np.all(cycles > 0) and np.all(cycles.sum(axis=1) < (1 << 47)),
                "invalid PE intervals")
        y = raw[i, :, 9:].view(np.float32).reshape(P, R, Q)
        result = audit(z, y, scale)
        np.testing.assert_array_equal(y.view(np.uint32), by_scale.setdefault(scale, y.view(np.uint32)))
        results.append(dict(scale=float(scale), peak_cycles=int(cycles.sum(axis=1).max()),
                            peak_aggregate_return_cycles=int(cycles[:, 0].max()),
                            peak_classifier_cycles=int(cycles[:, 1].max()),
                            feature_ns=int(records[i, 1]), launch_ns=int(records[i, 2]),
                            read_ns=int(records[i, 3]), total_ns=int(records[i, 1:].sum()), **result))
    return dict(role=role, depth=image["depth"], setup_words_ns=a["setup"].tolist(),
                feature_words=71680, calls_per_frame=dict(h2d=1, launch=1, d2h=1),
                capture_sha256=sha(args.output), frames=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--cmaddr")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = load(args.fixture)
    if not args.replay:
        require(args.artifact is not None, "missing image")
        capture(args, data)
    print(json.dumps(replay(args, data), sort_keys=True))
