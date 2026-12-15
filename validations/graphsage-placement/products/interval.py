"""Compile sorted RCM rows into a contiguous dictionary and 16-bit local CSR per PE."""
import hashlib
from pathlib import Path

import numpy as np


P, R, D, F, Q = 32, 12, 128, 16, 48
N, E = P * R, 1544  # Round the index capacity up to a whole 32-bit word.
FIXTURE_SHA = "089cfc263eabe800d04f0ef060822ae62003abbe4f8aef7b749f9d1fd2ee02a6"
SDK_SHA = "e014e658ca4b0369be0f6b633c7cc2d55e9ee45a1f4b7ba98932d4c7bd420d11"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def partition(weights, capacity, parts):
    """Minimize maximum total occurrences in a nonempty contiguous interval."""
    counts = list(map(int, weights))
    require(0 < parts <= len(counts) <= capacity * parts and min(counts) >= 0,
            "source capacity or negative occurrence count")

    def greedy(limit):
        cuts = [0]
        load = 0
        for i, n in enumerate(counts):
            # Reserve a source for each remaining PE if the tail is sparse.
            if (load + n > limit or i - cuts[-1] == capacity
                    or len(counts) - i == parts - len(cuts)):
                cuts.append(i)
                load = 0
            load += n
        return cuts + [len(counts)]

    lo, hi = max(counts), sum(counts)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(greedy(mid)) > parts + 1:
            lo = mid + 1
        else:
            hi = mid
    return np.array(greedy(lo)), lo


def load(path):
    require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == FIXTURE_SHA,
            "expected products RCM 4789 fixture")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def ordered_rows(z):
    """Reconstruct original CSR occurrences across all twelve bank boundaries."""
    rows = [[] for _ in range(N)]
    for src, ends, counts, bank in zip(z["sources"], z["ends"], z["counts"], z["bank"]):
        for p, count in enumerate(counts):
            local = np.searchsorted(z["original_nodes"], src[p, :count])
            np.testing.assert_array_equal(z["original_nodes"][local], src[p, :count])
            np.testing.assert_array_equal(z["feature_table"][local], bank[p, :count])
            at = 0
            for j, end in enumerate(ends[p]):
                require(at <= end <= count, "bank boundary")
                rows[p * R + j].extend(local[at:end])
                at = end
            require(at == count, "unconsumed edges")
    for row in rows:
        require(row and row == sorted(row), "unsorted or empty destination")
    np.testing.assert_array_equal((1 / np.array(list(map(len, rows)))).astype(np.float32),
                                  z["inv"].ravel())
    # Each batch returns six results to each PE on the westbound broadcast.
    order = np.arange(N).reshape(P, 2, R // 2).transpose(1, 0, 2).ravel()
    return [np.array(rows[i]) for i in order]


def pack(z):
    rows = ordered_rows(z)
    freq = np.bincount(np.concatenate(rows))
    require((len(freq), freq.sum()) == (3170, 46117), "source inventory")
    cuts, limit = partition(freq, D, P)
    require(limit == 1543 and len(cuts) == P + 1, "source partition")
    csr = np.zeros((P, N + E), np.uint16)
    payload = np.zeros((P, D + R, F), np.float32)
    payload[:, D:] = z["root"]
    for pe, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        payload[pe, :hi - lo] = z["feature_table"][lo:hi]
        end = 0
        for i, row in enumerate(rows):
            a, b = np.searchsorted(row, [lo, hi])
            csr[pe, N + end:N + end + b - a] = row[a:b] - lo
            end += b - a
            csr[pe, i] = end
        require(end <= limit, "local CSR overflow")
    require(csr[:, N - 1].sum() == freq.sum(), "edge conservation")
    return csr.view(np.uint32), payload, cuts


def classify(z, sums, scale):
    """Emulate the classifier's interleaved FP32 FMA with a binary64 intermediate."""
    w = z["weights"][-33 * Q:].reshape(33, Q).astype(np.float64)
    out = np.broadcast_to(w[-1], (P, R, Q)).astype(np.float32)
    for i in range(F):
        for vals, weight in [(z["root"][:, :, i] * scale, w[i]),
                             (sums[:, :, i] * z["inv"], w[F + i])]:
            out = (out + vals[:, :, None] * weight).astype(np.float32)
    return out


def audit(z, y, scale):
    require(y.dtype == np.float32 and y.shape == (P, R, Q) and np.isfinite(y).all(),
            "invalid logits")
    order = np.argsort(z["ids"].ravel())
    np.testing.assert_array_equal(z["ids"].ravel()[order], z["original_destinations"])
    ordered = y.reshape(N, Q)[order, :47]
    truth = z["fp64_a" if scale == 1 else "fp64_half"]
    np.testing.assert_allclose(ordered, truth, atol=3e-4, rtol=4e-4)
    np.testing.assert_array_equal(ordered.argmax(1), truth.argmax(1))
    digest = hashlib.sha256(ordered.tobytes()).hexdigest()
    if scale == 1:
        require(digest == SDK_SHA, "original SDK logits changed")
    return dict(sha256=digest, fp64_max_abs=float(np.max(np.abs(ordered - truth))))


def host(z):
    csr, payload, cuts = pack(z)
    raw = csr.view(np.uint16)
    expected_rows = ordered_rows(z)
    result = dict(cuts=cuts.tolist(), feature_words=payload.size, csr_words=csr.size,
                  edges=raw[:, N - 1].tolist(), frames=[])
    for scale in (1., .5):
        sums = np.zeros((N, F), np.float32)
        decoded = [[] for _ in range(N)]
        for pe in range(P):
            at = 0
            for i, end in enumerate(raw[pe, :N]):
                for j in raw[pe, N + at:N + end]:
                    decoded[i].append(cuts[pe] + j)
                    sums[i] += payload[pe, j] * scale
                at = end
        for indices, row in zip(decoded, expected_rows):
            np.testing.assert_array_equal(indices, row)
        ordered = sums.reshape(2, P, R // 2, F).transpose(1, 0, 2, 3).reshape(P, R, F)
        result["frames"].append(audit(z, classify(z, ordered, scale), scale))
    return result
