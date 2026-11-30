"""Run one physical SdkLauncher job or summarize downloaded and audited captures."""
import argparse
import logging
from pathlib import Path
import shutil

from replica_audit import read, replay
from replica_worker import sha, save

HERE = Path(__file__).resolve().parent


def verify(pin):
    path = HERE/'release.json'
    if sha(path) != pin:
        raise ValueError('wrong release')
    for name, digest in read(path)['files'].items():
        if sha(HERE/name) != digest:
            raise ValueError(f'changed release file {name}')
    return read(HERE/'build.json')


def run(out, active):
    from cerebras.appliance import logger
    from cerebras.sdk.client import SdkLauncher
    logging.basicConfig(level=logging.INFO)
    out.mkdir(parents=True, exist_ok=False)
    bundle = out/'bundle'
    shutil.copytree(HERE/'bundle', bundle)
    names = ['worker.log', 'worker-exit.txt', 'capture/capture.json',
             *[f'capture/logits-{i}.npy' for i in range(active)]]
    command = (f'cs_python replica_worker.py build.json out capture --active {active} --cmaddr %CMADDR%'
               ' >worker.log 2>&1; rc=$?; echo "$rc" >worker-exit.txt; exit "$rc"')
    missing = {}
    with SdkLauncher(str(bundle), simulator=False, mgmt_namespace='job-operator',
                     resource_cpu=1000, resource_mem=8 << 30, disable_version_check=False) as launcher:
        for filename in ['replica_worker.py', 'build.json']:
            launcher.stage(str(HERE/filename))
        try:
            (out/'launcher-response.txt').write_text(str(launcher.run(command)))
        finally:
            for name in names:
                dest = out/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    launcher.download_artifact(name, str(dest))
                except Exception as exc:
                    missing[name] = repr(exc)
            save(out/'missing.json', missing)
    if missing or (out/'worker-exit.txt').read_text().strip() != '0':
        raise RuntimeError('missing artifacts or failed worker')
    save(out/'audit.json', replay(HERE, out/'capture', active, 'hardware'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'compare'])
    parser.add_argument('--release-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--active', type=int)
    args = parser.parse_args()
    build = verify(args.release_sha256)
    out = args.output.resolve()
    if args.action == 'run':
        if not 0 < args.active <= build['replicas']:
            raise ValueError('invalid active replica count')
        run(out, args.active)
    else:
        runs = [replay(HERE, out/f'active-{count}'/'capture', count, 'hardware')
                for count in (1, build['replicas'])]
        save(out/'comparison.json', dict(runs=runs,
             throughput_ratio=runs[1]['completions_per_second']/runs[0]['completions_per_second']))
