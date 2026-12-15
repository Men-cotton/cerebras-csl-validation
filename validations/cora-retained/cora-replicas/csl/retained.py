"""Replay unordered, device-tagged full-logit frames against the original COO graph."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Original, independent E233 artifacts shared by the CSL and H100 baselines.
CORA_SHA256 = "4b9e1d7520bda1cde2b037bc387338ef8a5cbd48e9280e9a6acf3d50056cc7c3"
TINY_SHA256 = "9182414a6fb87be0216b5d886be179a1d86b3ca8e6d3b004e94ed812244cc372"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(data, nodes, request):
    x = data["x"][:nodes]
    feature_bit = np.arange(x.shape[1]) % 32
    gain = (1 + ((request >> feature_bit) & 1)).astype(np.float32)
    projected = (x * gain).astype(np.float64) @ data["w0"].astype(np.float64)
    src, dst, coeff = data["src"], data["dst"], data["coeff"]
    if nodes < len(data["x"]):
        # The Tungsten pilot uses the induced subgraph of the first vertices.
        keep = (src < nodes) & (dst < nodes)
        src, dst = src[keep], dst[keep]
        degree = np.bincount(dst, minlength=nodes)
        coeff = (1 / np.sqrt(degree[src] * degree[dst])).astype(np.float32)
    coeff = coeff.astype(np.float64)[:, None]
    hidden = np.zeros_like(projected)
    np.add.at(hidden, dst, coeff * projected[src])
    projected = np.maximum(hidden, 0) @ data["w1"].astype(np.float64)
    logits = np.zeros_like(projected)
    np.add.at(logits, dst, coeff * projected[src])
    return logits


def check_frames(frames, data, nodes, requests, atol, rtol, request_base=0):
    classes = data["w1"].shape[1]
    if (frames.dtype != np.dtype("<u4") or frames.ndim != 2 or frames.shape[1] != classes + 1
            or not 0 < nodes <= min(4096, len(data["x"])) or not 0 < requests < 1 << 20
            or type(request_base) is not int or not 0 <= request_base <= (1 << 20) - requests):
        raise ValueError("invalid frame or result dimensions")
    keys = frames[:, 0]
    # The unused vertex slots in the fixed PE extent carry the reserved UINT32_MAX.
    valid = keys != 0xffffffff
    keys = keys[valid]
    order = np.argsort(keys)
    expected = ((np.arange(request_base, request_base + requests, dtype="<u4")[:, None] << 12)
                | np.arange(nodes, dtype="<u4")).ravel()
    if not np.array_equal(keys[order], expected):
        raise ValueError("duplicate, missing, or unexpected (request, vertex) key")
    actual = frames[valid][order, 1:].copy().view("<f4").reshape(requests, nodes, classes)
    if not np.isfinite(actual).all():
        raise ValueError("non-finite logits")
    largest = 0.0
    for request, result in enumerate(actual, start=request_base):
        expected_logits = reference(data, nodes, request)
        np.testing.assert_allclose(result, expected_logits, atol=atol, rtol=rtol,
                                   err_msg=f"FP64 logits for request {request}")
        np.testing.assert_array_equal(result.argmax(1), expected_logits.argmax(1))
        largest = max(largest, float(np.max(np.abs(result - expected_logits))))
    return dict(requests=requests, vertices_per_request=nodes, classes=classes,
                verified_rows=len(keys), checked_logits=actual.size, max_abs_error=largest,
                argmax_mismatches=0, padding_frames=int((~valid).sum()))


def audit(capture, bundle):
    record = json.loads((capture/"window.json").read_text())
    if record["status"] != "awaiting_full_output_audit":
        raise ValueError("unexpected capture state")
    frames = []
    expected = record["replicas"]
    if set(record["frame_files"]) != {f"frames-{rid}.npy" for rid in range(expected)}:
        raise ValueError("missing region frame file")
    for filename, digest in record["frame_files"].items():
        path = capture/filename
        if sha(path) != digest:
            raise ValueError("raw frame digest")
        raw = np.load(path, allow_pickle=False)
        if raw.shape != (record["frames_per_region"], record["classes"] + 1):
            raise ValueError("invalid returned frame count")
        frames.append(raw)
    expected_hash = TINY_SHA256 if record["backend"].startswith("CSL ") and record["nodes"] == 7 else CORA_SHA256
    digest = sha(bundle)
    if digest != expected_hash:
        raise ValueError("incorrect independent E233 oracle bundle")
    with np.load(bundle, allow_pickle=False) as loaded:
        data = {k: loaded[k] for k in ("x", "w0", "w1", "src", "dst", "coeff")}
    result = check_frames(np.concatenate(frames), data, record["nodes"], expected*record["depth"],
                          atol=2e-5, rtol=2e-4, request_base=record.get("request_base", 0))
    if "request_base" in record:
        result["request_base"] = record["request_base"]
    # Reconstruct a rate only after every tagged output passed the FP64 audit.
    from batch_timing import window_metrics
    clock = record["device_window"]
    if any(type(clock.get(name)) is not int or not 0 <= clock[name] < 1 << 48 for name in ("start_tsc", "end_tsc")):
        raise ValueError("invalid captured on-wafer clock")
    raw_time = [(clock[name] >> shift) & 65535 for name in ("start_tsc", "end_tsc") for shift in (0, 16, 32)]
    result["device_window"] = window_metrics(raw_time, result["requests"], clock.get("clock_hz"))
    if expected_hash == TINY_SHA256:
        scope = "seven-node CSL fixture"
    elif record["nodes"] == 2708:
        scope = "full Cora"
    else:
        scope = "induced Cora subgraph"
    result.update(full_graph=(scope == "full Cora"), scope=scope, status="PASS", backend=record["backend"], bundle_sha256=digest, capture_sha256=sha(capture/"window.json"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("original_npz", type=Path)
    args = parser.parse_args()
    result = audit(args.capture, args.original_npz)
    print(json.dumps(result, indent=2, allow_nan=False))
