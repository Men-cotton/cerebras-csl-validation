"""Capture or replay a single loaded vertex-cut GraphSAGE image."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from plan import CHECKPOINT, GRIDS, check, frames, graph, plan, single_fixture


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_info(path, params):
    config = json.loads((path/'out.json').read_text())['params']
    require(all(int(config[k]) == v for k, v in params.items()), 'image extents')
    files = {f.name: sha(f) for f in (path/'bin').glob('out_*.elf')}
    # File names identify linked specializations, not PE coordinates.
    require(0 < len(files) <= params['C'] * params['R'], 'image inventory')
    return dict(params=config, elf=files)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def capture(args, params, arrays, samples, metadata):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform,
    )
    require(not args.output.exists(), 'capture exists')
    image = image_info(args.artifact, params)
    hardware = bool(args.cmaddr)
    platform = get_platform(args.cmaddr, SimfabConfig(num_threads=1, suppress_trace=True),
                            SdkTarget.WSE3)
    require(platform.is_system() == hardware and platform.is_simulation() != hardware,
            'unexpected platform')
    options = dict(cmaddr=args.cmaddr) if hardware else dict(simfab_numthreads=1, suppress_simfab_trace=True)
    dev = SdkRuntime(str(args.artifact), **options)
    cols, rows, slots = params['C'], params['R'], params['L']

    def kwargs(dtype):
        kind = (MemcpyDataType.MEMCPY_16BIT if dtype == np.uint16
                else MemcpyDataType.MEMCPY_32BIT)
        return dict(streaming=False, nonblock=False, order=MemcpyOrder.ROW_MAJOR, data_type=kind)

    def read(key, size, dtype):
        buf = np.zeros((rows*cols, size), 'f' if dtype == np.float32 else 'uint32')
        dev.memcpy_d2h(buf.ravel(), dev.get_id(key), 0, 0, cols, rows, size, **kwargs(dtype))
        return buf.astype(dtype, copy=False)

    def upload(key, buf):
        carrier = buf.astype(np.uint32) if buf.dtype == np.uint16 else buf
        dev.memcpy_h2d(dev.get_id(key), carrier.ravel(), 0, 0, cols, rows,
                       buf.shape[1], **kwargs(buf.dtype))
        np.testing.assert_array_equal(read(key, buf.shape[1], buf.dtype).view('u1'), buf.view('u1'))

    raw = {}
    dev.load()
    dev.run()
    try:
        for key, buf in arrays.items():
            upload(key, buf)
        for i, xval in enumerate(samples):
            upload('xval', xval)
            dev.launch('f_run', nonblock=False)
            for key, n, dtype in [('pre', slots*16, np.float32), ('hidden', slots*16, np.float32),
                                  ('logits', slots*7, np.float32), ('stats', 5, np.uint32),
                                  ('clocks', 9, np.uint16)]:
                raw[f'{i}_{key}'] = read(key, n, dtype)
    finally:
        dev.stop()
    require(image_info(args.artifact, params) == image, 'changed application')
    np.savez_compressed(args.output, **raw, image=json.dumps(image, sort_keys=True),
                        role='hardware' if hardware else 'simulator', stopped=True, metadata=metadata)


def execute(args):
    data = graph(args.fixture, args.pes == 4)
    if args.pes == 4 and args.mode:
        data = single_fixture(data)
    params, a, features, vtx, traffic = plan(data, args.pes, mode=args.mode, tree=args.tree)
    examples = list(frames(data, features))
    schedule = [i % 3 for i in range(args.frames)]
    samples = [examples[i][0] for i in schedule]
    witness = dict(fixture=CHECKPOINT if args.pes != 4 else 'synthetic',
                   inputs={k: digest(v) for k, v in a.items()},
                   params=params, samples=list(map(digest, samples)),
                   worker=sha(Path(__file__)), planner=sha(Path(__file__).with_name('plan.py')))
    metadata = json.dumps(witness, sort_keys=True)
    if not args.replay:
        capture(args, params, a, samples, metadata)
    with np.load(args.output, allow_pickle=False) as z:
        raw = dict(z)
    require(raw['metadata'] == metadata and raw['stopped'] and
            str(raw['role']) in ['hardware', 'simulator'], 'capture identity')
    image = json.loads(str(raw['image']))
    if args.artifact is not None:
        require(image == image_info(args.artifact, params), 'wrong image')
    require(0 < len(image['elf']) <= args.pes and
            all(int(image['params'][k]) == v for k, v in params.items()), 'geometry')
    routes = a['flags'][:, :2].astype(np.uint32)
    expected = np.column_stack([np.full(args.pes, 0x600D, np.uint32), routes*2, routes*27])
    results = []
    for i, sample in enumerate(schedule):
        np.testing.assert_array_equal(raw[f'{i}_stats'], expected)
        words = raw[f'{i}_clocks']
        require(words.shape == (args.pes, 9) and words.dtype == np.uint16, 'clock layout')
        ts = words.reshape(args.pes, 3, 3) @ np.array([1, 65536, 1 << 32], np.int64)
        work = (ts[:, 1] - ts[:, 0]) % (1 << 48)
        join = (ts[:, 0] - ts[:, 2]) % (1 << 48)
        require(np.all((work > 0) & (join > 0) & (work + join < 1 << 47)), 'clock order')
        ref = examples[sample][1]
        outputs = {k: raw[f'{i}_{k}'] for k in ref}
        bit_changes = {}
        for k, values in outputs.items():
            require(values.dtype == np.float32 and
                    values.shape == (args.pes, params['L']*ref[k].shape[1]), 'output layout')
            if i >= 3:
                previous = raw[f'{sample}_{k}'].view('u4')
                bit_changes[k] = int(np.count_nonzero(values.view('u4') != previous))
                if args.mode < 2:
                    np.testing.assert_array_equal(values.view('u4'), previous)
        results.append(dict(frame=i, sample=sample, predictions=len(ref['logits']),
                            max_abs=check(outputs, vtx, ref), max_cycles=int(work.max()),
                            changed_words=bit_changes, median_cycles=float(np.median(work)),
                            max_inclusive=int((work+join).max())))
    return dict(role=str(raw['role']), params=image['params'], traffic=traffic, frames=results,
                capture_sha256=sha(args.output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--artifact', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pes', type=int, choices=GRIDS, required=True)
    parser.add_argument('--frames', type=int, choices=range(1, 25), default=3)
    parser.add_argument('--mode', type=int, choices=range(4), default=0)
    parser.add_argument('--tree', action='store_true')
    parser.add_argument('--cmaddr')
    parser.add_argument('--replay', action='store_true')
    print(json.dumps(execute(parser.parse_args()), sort_keys=True))
