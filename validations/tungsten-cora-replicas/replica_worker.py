"""Closed-loop Direct Link service for independent resident Cora replicas."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def token(replica, epoch):
    return replica << 16 | epoch


def service(dev, ports, active, first, last, pes):
    """Keep one receive and one inference outstanding on each active port pair."""
    epochs = range(first, last+1)
    commands = (np.arange(active, dtype='<u4')[:, None] << 16) | np.arange(first, last+1, dtype='<u4')
    replies = np.full((active, len(epochs), 2), 0xffffffff, dtype='<u4')
    pending = {}
    samples = []

    def dispatch(replica, epoch):
        rx, tx = ports[replica]
        reply = replies[replica, epoch-first]
        read = dev.receive(tx, reply, 2, nonblock=True)
        start = monotonic_ns()
        dev.send(rx, commands[replica, epoch-first:epoch-first+1], 1, nonblock=False)
        pending[replica] = (epoch, start, read)

    for replica in range(active):
        dispatch(replica, first)
    while pending:
        for replica in tuple(pending):
            epoch, start, read = pending[replica]
            if not dev.is_task_done(read):
                continue
            dev.task_wait(read)
            end = monotonic_ns()
            received = int(replies[replica, epoch-first, 0])
            contributors = int(replies[replica, epoch-first, 1])
            if received != token(replica, epoch) or contributors != pes:
                raise ValueError(f'replica {replica} epoch {epoch} returned {received:#x}')
            samples.append(dict(replica=replica, epoch=epoch, word=received, contributors=contributors,
                                start_ns=start, completed_ns=end))
            del pending[replica]
            if epoch < last:
                dispatch(replica, epoch+1)
    return samples


def run(build_path, artifact, out, active, cmaddr):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        SdkCompileArtifacts, SdkRuntime, SdkTarget, SimfabConfig, get_platform)
    build = json.loads(build_path.read_text())
    role = 'hardware' if cmaddr else 'simulator'
    if (sha(artifact/'program.elf') != build['roles'][role]['elf_sha256']
            or sha(artifact/'out_port_map.json') != build['ports_sha256']):
        raise ValueError('artifact identity mismatch')
    n = build['replicas']
    calls = build['calls']
    if not 0 < active <= n <= 65535 or not 1 < calls <= 65535:
        raise ValueError('invalid active count or epoch count')
    platform = get_platform(cmaddr, SimfabConfig(num_threads=1, suppress_trace=True), SdkTarget.WSE3)
    if bool(platform.is_system()) != bool(cmaddr) or bool(platform.is_simulation()) == bool(cmaddr):
        raise ValueError('wrong runtime platform')
    image = SdkCompileArtifacts(str(artifact)).add_port_mapping(str(artifact/'out_port_map.json'))
    dev = SdkRuntime(image, platform, memcpy_required=False, msg_level='INFO')
    p = build['params']
    for ox, oy in build['origins']:
        for y in range(oy, oy+p['R']):
            for x in range(ox, ox+p['C']):
                if tuple(dev.coord_logical_to_physical((x, y))) != (x, y):
                    raise ValueError('endpoint header outside logical allocation')
    out.mkdir(parents=True, exist_ok=False)
    capture = dict(role=role, active=active, build_sha256=sha(build_path),
                   worker_sha256=sha(Path(__file__)), initial=[], samples=[], stopped=False)
    def checkpoint(stage):
        capture['stage'] = stage
        save(out/'capture.json', capture)

    checkpoint('loading')
    dev.load()
    dev.run()
    try:
        dev.report_port_infos()
        ports = [(dev.get_port_id(f'rx{i}_port'), dev.get_port_id(f'tx{i}_port')) for i in range(n)]
        if len({p for pair in ports for p in pair}) != 2*n:
            raise ValueError('port ID collision')
        checkpoint('ready')
        for replica, (_, tx) in enumerate(ports):
            initial = np.full(2, 0xffffffff, '<u4')
            dev.receive(tx, initial, 2, nonblock=False)
            capture['initial'].append(initial.tolist())
            if initial.tolist() != [token(replica, 0), p['C']*p['R']]:
                raise ValueError(f'incorrect startup token for {replica}')
        checkpoint('warmup')
        capture['samples'] += service(dev, ports, active, 1, 1, p['C']*p['R'])
        checkpoint('measurement')
        capture['samples'] += service(dev, ports, active, 2, calls, p['C']*p['R'])
        checkpoint('logits')
        release = np.array([0xfffffffe], dtype='<u4')
        for replica, (rx, tx) in enumerate(ports[:active]):
            raw = np.full(p['C']*p['R']*p['L']*p['O'], 0xdeadbeef, '<u4')
            task = dev.receive(tx, raw, raw.size, nonblock=True)
            dev.send(rx, release, 1, nonblock=False)
            dev.task_wait(task)
            np.save(out/f'logits-{replica}.npy', raw)
        checkpoint('drained')
    finally:
        dev.stop()
        capture['stopped'] = True
        checkpoint(capture['stage'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--active', type=int, required=True)
    parser.add_argument('--cmaddr')
    args = parser.parse_args()
    run(args.build.resolve(), args.artifact.resolve(), args.out.resolve(), args.active, args.cmaddr)
