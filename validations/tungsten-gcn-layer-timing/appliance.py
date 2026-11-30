"""Submit one resident runtime and audit both layer durations for every PE."""
import argparse
import csv
import json
import logging
import shutil
import uuid
from pathlib import Path

import numpy as np
from worker import CALLS, diagnostics, sha, witnesses

HERE = Path(__file__).resolve().parent
FILES = ['worker.log', 'worker-exit.txt', 'capture/capture.json', 'capture/initial.npy',
         *[f'capture/frame-{i}.npz' for i in range(1, CALLS + 1)]]


def read(path):
    return json.loads(path.read_text())


def verify(pin):
    release = HERE/'release.json'
    if sha(release) != pin:
        raise ValueError('incorrect release')
    for name, expected in read(release)['files'].items():
        if sha(HERE/name) != expected:
            raise ValueError(name)
    return read(HERE/'build.json')


def audit(out, inputs, role):
    build = read(inputs/'build.json')
    capture = out/'capture'
    record = read(capture/'capture.json')
    if (record['role'], record['build_sha256'], record['worker_sha256'], record['stopped'],
        record['warmup'], record['repeats']) != (
            role, sha(inputs/'build.json'), sha(HERE/'worker.py'), True, 1, 5):
        raise ValueError('capture identity or repetition schedule')
    uuid.UUID(record['runtime_id'])
    p = build['params']
    witnesses(np.load(capture/'initial.npy', allow_pickle=False), p, 0)
    if len(record['samples']) != CALLS:
        raise ValueError('incomplete capture')
    summaries = []
    with np.load(inputs/'reference.npz', allow_pickle=False) as ref, (out/'layers.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'warmup', 'x', 'y', 'layer1_cycles', 'layer2_cycles', 'total_cycles'])
        for epoch, sample in enumerate(record['samples'], 1):
            with np.load(capture/f'frame-{epoch}.npz', allow_pickle=False) as raw:
                witnesses(raw['witness'], p, epoch)
                layers = diagnostics(raw['reply'], p, epoch, ref)
            slowest = int(np.argmax(layers[:, 2]))
            first, second, total = map(int, layers[slowest])
            if sample != dict(epoch=epoch, max_total_cycles=total):
                raise ValueError('raw clocks disagree with worker summary')
            for i, (l1, l2, both) in enumerate(layers):
                writer.writerow([epoch, int(epoch == 1), i % p['C'], i // p['C'], l1, l2, both])
            summaries.append(dict(epoch=epoch, warmup=epoch == 1, slowest_xy=[slowest % p['C'], slowest // p['C']],
                                  layer1_at_slowest=first, layer2_at_slowest=second, max_total=total,
                                  max_layer1=int(layers[:, 0].max()), max_layer2=int(layers[:, 1].max())))
    return summaries


def run(out, build):
    from cerebras.appliance import logger  # Install SDK job-ID logging.
    from cerebras.sdk.client import SdkLauncher
    logging.basicConfig(level=logging.INFO)
    out.mkdir(parents=True, exist_ok=False)
    # The SDK writes a sibling tarball when uploading a directory.
    bundle = out/'bundle'
    shutil.copytree(HERE/'bundle', bundle)
    for name, expected in (('program.elf', build['roles']['hardware']['elf_sha256']),
                           ('out_port_map.json', build['ports_sha256'])):
        if sha(bundle/'out'/name) != expected:
            raise ValueError(f'staged {name} differs')
    command = 'cs_python worker.py . capture --artifact out --cmaddr %CMADDR% >worker.log 2>&1; rc=$?; echo "$rc" >worker-exit.txt; exit "$rc"'
    with SdkLauncher(str(bundle), simulator=False, mgmt_namespace='job-operator',
                     resource_cpu=1000, resource_mem=8 << 30,
                     disable_version_check=False) as launcher:
        for name in ('worker.py', 'wire.py', 'reference.npz', 'build.json'):
            launcher.stage(str(HERE/name))
        missing = {}
        try:
            (out/'launcher-response.txt').write_text(str(launcher.run(command)))
        finally:
            for name in FILES:
                dest = out/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    launcher.download_artifact(name, str(dest))
                except Exception as error:
                    missing[name] = repr(error)
            (out/'missing.json').write_text(json.dumps(missing, indent=2)+'\n')
    if missing or (out/'worker-exit.txt').read_text().strip() != '0':
        raise RuntimeError('worker did not finish or captured files are incomplete')
    (out/'audit.json').write_text(json.dumps(audit(out, HERE, 'hardware'), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'run'])
    p.add_argument('--release-sha256', required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    build = verify(a.release_sha256)
    if a.action == 'run':
        run(a.output.resolve(), build)
