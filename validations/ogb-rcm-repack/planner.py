"""Offline planner. Keep row order within each CSR row while splitting its independent prefixes."""
from pathlib import Path
import hashlib
import json

import numpy as np


def unpack(z):
    # The control fills the banks sequentially in owner-major, then row-major order.
    ends = z["ends"].astype(np.int64)
    degree = np.diff(ends.sum(0), axis=1, prepend=0)
    streams = z["sources"].transpose(1, 0, 2).reshape(32, -1)
    return [s for src, deg in zip(streams, degree)
            for s in np.split(src[src >= 0], np.cumsum(deg)[:-1])]


def owners(length, hits):
    """Swap complete rows between owners to balance half-words and edge counts."""
    g = np.arange(384).reshape(32, 12)
    vectors = np.stack([length, 32 * length - 31 * hits], axis=-1).astype(np.int64)

    # Ignoring constant terms, the score is proportional to the weighted variance.
    def cost(x):
        n, w = x[..., 0], x[..., 1]
        return 154 * n**2 + w**2 + 10240 * np.maximum(n - 1490, 0)**2

    for _ in range(1024):
        work = vectors[g].sum(1)
        for i in np.argsort(-cost(work), kind="stable"):
            delta = vectors[g][:, None] - vectors[g[i]][None, :, None]
            diff = (cost(work[i] + delta) + cost(work[:, None, None] - delta)
                    - cost(work[i]) - cost(work[:, None, None]))
            diff[i] = 0
            j, r, s = np.unravel_index(diff.argmin(), diff.shape)
            if diff[j, r, s] < 0:
                g[i, r], g[j, s] = g[j, s], g[i, r]
                break
        else:
            break
    return g


def schedule(g, length, prefix, seed):
    """Sample candidate prefixes per PE. Each bank has room for at most 128 edges."""
    rng = np.random.Generator(np.random.PCG64(seed))
    left = length[g].copy()
    start = np.zeros_like(left)
    chosen, widths = [], []
    for b in range(12, 0, -1):
        n = left.sum(1)[:, None]
        done = prefix[g, start].sum(1)[:, None]
        h = prefix[g, length[g]].sum(1)[:, None] - done
        order = np.argsort(rng.random((32, 256, 12)), axis=-1)
        sizes = np.take_along_axis(left[:, None], order, axis=2)
        k = (n + b - 1) // b
        if b > 1:
            k = np.clip(k + rng.integers(-10, 11, size=(32, 256)), n - 128 * (b - 1), 128)
        # The permutation chooses prefix lengths only, not the order of additions.
        take = np.clip(k[..., None] - (sizes.cumsum(2) - sizes), 0, sizes)
        chunks = np.empty_like(take)
        np.put_along_axis(chunks, order, take, axis=2)
        hit = prefix[g[:, None], start[:, None] + chunks].sum(2) - done
        cost = 32 * k - 31 * hit
        score = 50 * (b * cost - (32 * n - 31 * h))**2 + (32 * (b * k - n))**2
        pick = (np.arange(32), score.argmin(1))
        widths.append((cost[pick] + 1) // 2)
        chosen.append(chunks[pick])
        left -= chosen[-1]
        start += chosen[-1]
    return np.stack(widths, 1), np.stack(chosen, 1)


def plan(z):
    rows = unpack(z)
    length = np.array(list(map(len, rows)))
    prefix = np.zeros((384, max(length) + 1), np.int64)
    for i, row in enumerate(rows):
        prefix[i, 1:1 + len(row)] = np.isin(row, z["hot"]).cumsum()
    g = owners(length, prefix[np.arange(384), length])
    trials = [schedule(g, length, prefix, seed) for seed in range(333, 357)]
    width, choices = (np.stack(a, 1) for a in zip(*trials))
    deviation = ((width - int(np.rint(width.mean())))**2).sum(2)
    ix = deviation.argmin(1)
    for _ in range(5):
        for i in range(32):
            peers = np.arange(32) != i
            peak = width[peers, ix[peers]].max(0)
            cost = np.maximum(width[i], peak).sum(1)
            ix[i] = np.lexsort((deviation[i], cost))[0]
    cuts = choices[np.arange(32), ix].transpose(1, 0, 2)
    return {"owners": g.tolist(), "counts": cuts.tolist()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src = Path(__file__).resolve().parent.parent / "ogb-graphsage-resident/window-cache/rcm-final/fixture.npz"
    if hashlib.sha256(src.read_bytes()).hexdigest() != "089cfc263eabe800d04f0ef060822ae62003abbe4f8aef7b749f9d1fd2ee02a6":
        raise ValueError("different source fixture")
    with np.load(src, allow_pickle=False) as z:
        proposed = plan(z)
    with args.output.open("x") as out:
        out.write(json.dumps(proposed, separators=(",", ":")) + "\n")
