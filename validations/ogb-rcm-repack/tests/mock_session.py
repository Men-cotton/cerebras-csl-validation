"""CPU-only SDK double. No access to a launcher or SDK is required."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import launch
from inventory import program_bytes, read, require, save, sha


class MockDevice:
    """Interpret uploaded bytes and recompute all logits. Clocks are synthetic."""
    order = dtype = 0
    sizes = dict(weights=4800, rawx=1200, control=5, targets=12, indices=12,
                 inverse=12, roots=192, features=2048)

    def __init__(self, build, desc, role, cmaddr, artifact):
        self.image = desc["elf"]
        self.platform = {"simulation": False, "system": True}
        self.dev = self
        self.buffers = {k: np.zeros((32, n), np.uint32) for k, n in self.sizes.items()}

    def stop(self):
        pass

    def get_id(self, name):
        return name

    def memcpy_h2d(self, name, data, x, y, width, height, size, **kw):
        require(y == 0 and height == 1 and data.size == width * size and data.itemsize == 4
                and 0 <= x < x + width <= 32 and 0 < size <= self.sizes[name], "DMA extent")
        self.buffers[name][x:x+width, :size] = data.view("u4").reshape(width, size)

    def memcpy_h2d_rowbcast(self, name, data, x, y, width, height, size, **kw):
        require(width == 32 and name in ("weights", "rawx"), "row broadcast")
        self.memcpy_h2d(name, np.tile(data, width), x, y, width, height, size, **kw)

    def launch(self, fn, **kw):
        buf = self.buffers
        if fn == "begin_frame":
            self.n = 0
            self.total = np.zeros(32, np.uint32)
            self.sums = np.zeros((32, 12, 16), np.float32)
        elif fn == "finish":
            require(self.n == 12, "bank count")
            weights = buf["weights"][0].view("f4")
            wr, wn = weights[3216:-48].astype("f8").reshape(2, 16, 48)
            root = buf["roots"].view("f4").reshape(32, 12, 16)
            means = self.sums * buf["inverse"].view("f4")[..., None]
            y = weights[-48:].copy()
            for i in range(16):
                for val, matrix in ((root, wr), (means, wn)):
                    y = (y + val[:, :, i, None] * matrix[i]).astype("f4")
            self.y = y
        else:
            require(fn in ("accumulate", "accumulate_cached"), "RPC")
            self.n += 1
            for p, ctrl in enumerate(buf["control"]):
                edges, hits = int(ctrl[4]) & 65535, int(ctrl[4]) >> 16
                require(hits <= edges <= 128 and (fn == "accumulate_cached" or hits == 0), "selector counts")
                self.total[p] += edges
                packet = buf["features"][p]
                miss = edges - hits
                decoded = np.empty((edges, 16), np.float32)
                live = np.ones(edges, bool)
                if hits:
                    tags = packet[16*miss:].view("u2")[:hits]
                    positions = tags >> 8
                    live[positions] = False
                    decoded[positions] = buf["rawx"][p].view("f4").reshape(75, 16)[tags & 255]
                decoded[live] = packet[:16*miss].view("f4").reshape(miss, 16)
                t = buf["targets"][p]
                require(t[-1] == edges and np.all(t[1:] >= t[:-1]), "CSR bounds")
                np.add.at(self.sums[p], np.searchsorted(t, np.arange(edges), side="right"), decoded)

    def memcpy_d2h(self, raw, name, x, y, width, height, size, **kw):
        require(name == "reply" and (x, y, width, height, size) == (0, 0, 32, 1, 676), "readback shape")
        dst = raw.reshape(32, size)
        dst[:] = 0
        dst[:, 0] = self.buffers["control"][:, 0]
        dst[:, 1] = np.arange(32)
        dst[:, 2] = 12
        dst[:, 3] = self.total
        dst[:, 4:88:3] = np.arange(1, 29)  # mock only
        dst[:, 88:100] = self.buffers["indices"]
        dst[:, 100:] = self.y.reshape(32, -1).view("u4")


def rejected(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError("invalid case accepted")


def check(tmp):
    stage = tmp / "stage"
    pin = sha(HERE / "release-repack.json")
    archive = launch.prepare(stage, pin)
    desc = read(stage / "build.json")
    art = tmp / "out"
    for name, data in program_bytes(archive, desc["source"], desc["flags"], desc["params"]).items():
        target = art / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    sys.path.insert(0, str(stage))
    import experiment as exp
    sys.path.insert(0, str(exp.WORKER))
    from contract import base

    for key, replacement in (("owners", -1), ("counts", 129)):
        plan = read(stage / "plan.json")
        if key == "owners":
            plan[key][0][0] = replacement
        else:
            plan[key][0][0][0] = replacement
        rejected(lambda: exp.repack(base.inputs(stage)[1], plan))
    ordered_pairs = [(a, b) for order in exp.ORDERS for a, b in zip(order, order[1:])]
    require(len(set(ordered_pairs)) == 12 and all(a != b for a, b in ordered_pairs), "paired orders")
    cap = stage / "capture"
    with patch.object(base, "Device", MockDevice):
        exp.execute(pin, art, "mock", cap)
    result = exp.replay(pin, cap, stage)
    require(len(result["frames"]) == 40 and len(result["medians"]) == 4, "four modes")
    print("Mock only. All 40 frames agree with the frozen FP64 class oracle and both SDK A digests.")
    journal = read(cap / "result.json")
    journal["frames"][3]["by_symbol"]["features"][1] += 1
    save(cap / "result.json", journal)
    rejected(lambda: exp.replay(pin, cap, stage))
    journal["frames"][3]["by_symbol"]["features"][1] -= 1
    journal["stopped"] = False
    save(cap / "result.json", journal)
    rejected(lambda: exp.replay(pin, cap, stage))
    journal["stopped"] = True
    raw = np.load(cap / "raw.npy", allow_pickle=False)
    raw[3, 0, 100] ^= 1
    np.save(cap / "raw.npy", raw, allow_pickle=False)
    journal["raw_sha256"] = sha(cap / "raw.npy")
    save(cap / "result.json", journal)
    rejected(lambda: exp.replay(pin, cap, stage))
    (stage / "plan.json").write_text("{}")
    rejected(lambda: exp.check_binding(pin))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
