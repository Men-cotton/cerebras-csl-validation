"""Run one compile OR one bounded CS-3 launch with the frozen GraphSAGE program."""
import argparse
from pathlib import Path
import tempfile

from validate_rows import (CASE, PAIR, PIN, PLAN, SEQUENCE, ARMS, parent, audit, load,
                           materialize, require, save, sha, host)


def verify_build(build):
    record=load(build)
    artifact=(build.parent/record['artifact']).resolve()
    require(artifact.parent==build.parent and record['release']==PIN and
            record['case']==sha(CASE/'case.json') and record['flags']==load(CASE/'case.json')['flags']
            and record['namespace']==parent.NAMESPACE and sha(artifact)==record['sha256'],
            'compile-to-run binding')
    return artifact


def staged_files(folder):
    original=PAIR.parent/'graphsage-resident-templates'
    files={name:PAIR/name for name in ('paired_launch.py','paired_worker.py')}
    files.update({name:original/name for name in load(CASE/'release.json')['original_host']})
    files['case.json']=folder/'case.json'
    files.update({key+'.npz':folder/(key+'.npz') for key in ARMS})
    return files


def downloads():
    names=['worker.log','worker-exit.txt','staged.sha256','linked.json','capture/capture.json']
    names.extend(f'capture/{k}-{i}.npz' for k in SEQUENCE for i in (1,2,3))
    return names


def inspect(out):
    record=load(out/'collection.json')
    require(record['release']==PIN and record['plan']==PLAN and
            record['downloads']=={n:{'sha256':sha(out/n)} for n in downloads()},
            'return inventory and hashes')
    folder=out/'placement'
    staged=staged_files(folder)
    require((out/'worker-exit.txt').read_text().strip()=='0','worker exit')
    pins=dict((n,h) for h,n in (line.split() for line in (out/'staged.sha256').read_text().splitlines()))
    require(pins=={n:sha(path) for n,path in staged.items()},'staged input hashes')
    linked=load(out/'linked.json')
    require(linked['case_sha256']==sha(folder/'case.json') and
            linked['worker_sha256']==sha(PAIR/'paired_worker.py') and 'runtime_created' in linked,
            'loaded ABI or worker identity')
    host.admit_compiled_inventory(linked['elf'])
    return audit(folder,out/'capture','hardware')


def run(out,build):
    from cerebras.sdk.client import SdkLauncher
    artifact=verify_build(build)
    out.mkdir(parents=True,exist_ok=False)
    (out/'capture').mkdir()
    folder=out/'placement'
    materialize(folder)
    files=staged_files(folder)
    names=downloads()
    command=('sha256sum '+' '.join(files)+' > staged.sha256 && '
             'timeout --signal=INT --kill-after=15s 3600s cs_python paired_launch.py out case.json capture '
             '--cmaddr %CMADDR% > worker.log 2>&1; code=$?; echo "$code" >worker-exit.txt; exit "$code"')
    state=dict(plan=PLAN,release=PIN,archive_sha256=sha(artifact),downloads={},status='pending')
    save(out/'collection.json',state)
    try:
        with SdkLauncher(str(artifact),simulator=False,mgmt_namespace=parent.NAMESPACE,resource_cpu=1000,
                         resource_mem=8<<30,disable_version_check=False) as launcher:
            for path in files.values():
                launcher.stage(str(path))
            try:
                (out/'launcher-response.txt').write_text(str(launcher.run(command)))
            finally:
                for name in names:
                    try:
                        launcher.download_artifact(name,str(out/name))
                        state['downloads'][name]=dict(sha256=sha(out/name))
                    except Exception as e:
                        state['downloads'][name]=dict(error=repr(e))
                    save(out/'collection.json',state)
        require(all('sha256' in row for row in state['downloads'].values()),'missing capture')
        report=inspect(out)
        save(out/'audit.json',report)
        state.update(status='passed',delta=report['peak_delta_vs_base_in_execution_halves'])
    except BaseException as e:
        state.update(status='failed',error=repr(e))
        raise
    finally:
        save(out/'collection.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['compile','run','check','replay'])
    parser.add_argument('--out',type=Path)
    parser.add_argument('--build',type=Path)
    parser.add_argument('--result',type=Path)
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    if args.plan!=PLAN or sha(Path(__file__).with_name('selected.json'))!=PLAN:
        parser.error('row plan changed')
    if args.action!='check' and not args.out:
        parser.error('missing --out')
    if args.action=='check':
        with tempfile.TemporaryDirectory() as tmp:
            materialize(Path(tmp)/'placement')
    elif args.action=='compile':
        parent.compile_case(CASE,PIN,args.out.resolve())
    elif args.action=='run':
        if not args.build:
            parser.error('missing --build')
        run(args.out.resolve(),args.build.resolve())
    else:
        if not args.result or args.result.exists():
            parser.error('supply a new --result path')
        save(args.result,inspect(args.out.resolve()))
