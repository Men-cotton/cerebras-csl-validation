"""Replay tagged completions, closed-loop timing, and each replica's final Cora logits."""
import json
from pathlib import Path

import numpy as np

from replica_worker import sha, token


def read(path):
    return json.loads(path.read_text())


def timings(samples, calls, active, pes):
    if len(samples) != calls*active:
        raise ValueError('missing or extra completions')
    groups = [[] for _ in range(active)]
    for row in samples:
        replica = row['replica']
        if not 0 <= replica < active:
            raise ValueError('unexpected replica')
        seq = groups[replica]
        epoch = len(seq)+1
        start, end = row['start_ns'], row['completed_ns']
        if (row['epoch'] != epoch or row['word'] != token(replica, epoch)
                or row['contributors'] != pes or start >= end or (seq and start < seq[-1]['completed_ns'])):
            raise ValueError('incorrect token, epoch order, or more than one in flight')
        seq.append(row)
    if any(len(seq) != calls for seq in groups):
        raise ValueError('incorrect epoch count')
    samples = [row for row in samples if row['epoch'] > 1]
    start = min(row['start_ns'] for row in samples)
    end = max(row['completed_ns'] for row in samples)
    if start < max(seq[0]['completed_ns'] for seq in groups):
        raise ValueError('measurement began within warmup')
    intervals = sorted((row[k], delta) for row in samples
                       for k, delta in [('start_ns', 1), ('completed_ns', -1)])
    current = peak = 0
    for _, delta in intervals:
        current += delta
        peak = max(peak, current)
    if active > 1 and peak < 2:
        raise ValueError('no independent requests were in flight together')

    def latency(rows):
        us = [(row['completed_ns']-row['start_ns'])/1000 for row in rows]
        return dict(count=len(us), mean_us=float(np.mean(us)), p50_us=float(np.percentile(us, 50)),
                    p95_us=float(np.percentile(us, 95)), p99_us=float(np.percentile(us, 99)))
    return dict(active=active, warmup_per_replica=1, wall_ns=end-start, peak_host_inflight=peak,
                completions_per_second=len(samples)*1e9/(end-start), overall=latency(samples),
                replicas=[latency(seq[1:]) for seq in groups])


def numerical(path, ref, replica, p):
    raw = np.load(path, allow_pickle=False)
    nodes = ref['nodes']
    logits = ref['logits'][replica]
    if (raw.dtype != np.dtype('<u4') or raw.shape != (p['C']*p['R']*p['L']*p['O'],)
            or nodes.shape != (p['C']*p['R'], p['L'])):
        raise ValueError('invalid diagnostic shape')
    valid = nodes >= 0
    np.testing.assert_array_equal(np.sort(nodes[valid]), np.arange(len(logits)))
    packed = raw.view('<f4').reshape(*nodes.shape, p['O'])
    actual = np.empty(logits.shape, dtype='<f4')
    actual[nodes[valid]] = packed[valid]
    if not np.all(np.isfinite(actual)):
        raise ValueError('non-finite output')
    np.testing.assert_allclose(actual, logits, rtol=2e-4, atol=3e-5)
    pred = actual.argmax(axis=1)
    np.testing.assert_array_equal(pred, logits.argmax(axis=1))
    idx = ref['valid']
    return dict(replica=replica, scale=float(ref['scales'][replica]), vertices=len(pred),
                validation_correct=int((pred[idx] == ref['labels'][idx]).sum()), validation_count=len(idx),
                max_abs_error=float(np.max(np.abs(logits-actual))), raw_sha256=sha(path))


def replay(root, capture, active, role):
    build = read(root/'build.json')
    data = read(capture/'capture.json')
    if (data['build_sha256'] != sha(root/'build.json') or data['worker_sha256'] != sha(Path(__file__).with_name('replica_worker.py'))
            or data['role'] != role or data['active'] != active or not data['stopped']
            or data['stage'] != 'drained' or data['initial'] != [[token(i, 0), build['params']['C']*build['params']['R']]
                                                                for i in range(build['replicas'])]):
        raise ValueError('incomplete capture or provenance mismatch')
    result = timings(data['samples'], build['calls'], active, build['params']['C']*build['params']['R'])
    with np.load(root/'fp64.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['scales'], build['input_scales'])
        result['final_logits'] = [numerical(capture/f'logits-{i}.npy', ref, i, build['params']) for i in range(active)]
    return dict(role=role, **result)
