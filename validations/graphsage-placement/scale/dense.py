"""One raw-X, two-layer GraphSAGE launch. Transfer stripes never split inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import arxiv
from arxiv import require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(artifact, params):
    cfg = json.loads((artifact/'out.json').read_text())['params']
    require(all(int(cfg[k]) == v for k, v in params.items()) and
            int(cfg.get('MODE', 0)) == 0 and int(cfg.get('TREE', 1)) == 1, 'image parameters')
    files = {f.name: sha(f) for f in (artifact/'bin').glob('out_*.elf')}
    require(0 < len(files) <= params['C']*params['R'], 'image inventory')
    return dict(params=cfg, elf=files)


def stripes(cols, rows, n):
    # Bound even the u32 carrier for 512 x 512 x 2304 shared weight words.
    height = max(1, (8 << 20)//(cols*n))
    for y in range(0, rows, height):
        yield y, min(height, rows-y)


def capture(args, params, arrays, metadata):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform,
    )
    require(not args.output.exists(), 'capture exists')
    image = inventory(args.artifact, params)
    system = bool(args.cmaddr)
    platform = get_platform(args.cmaddr, SimfabConfig(num_threads=1, suppress_trace=True),
                            SdkTarget.WSE3)
    require(platform.is_system() == system and platform.is_simulation() != system, 'platform')
    opts = dict(cmaddr=args.cmaddr) if system else dict(simfab_numthreads=1, suppress_simfab_trace=True)
    dev = SdkRuntime(str(args.artifact), **opts)
    cols, rows, slots = params['C'], params['R'], params['L']

    def transfer(key, n, dtype, upload=None):
        kind = (MemcpyDataType.MEMCPY_16BIT if dtype == np.uint16 else MemcpyDataType.MEMCPY_32BIT)
        options = dict(streaming=False, nonblock=False, order=MemcpyOrder.ROW_MAJOR, data_type=kind)
        if upload is None:
            result = np.empty((rows*cols, n), dtype)
        carrier = np.float32 if dtype == np.float32 else np.uint32
        symbol = dev.get_id(key)
        for y, h in stripes(cols, rows, n):
            sl = slice(cols*y, cols*(y+h))
            buf = np.empty(cols*h*n, carrier)
            if upload is not None:
                data = np.ascontiguousarray(upload[sl], dtype=carrier).ravel()
                dev.memcpy_h2d(symbol, data, 0, y, cols, h, n, **options)
            dev.memcpy_d2h(buf, symbol, 0, y, cols, h, n, **options)
            if upload is not None:
                np.testing.assert_array_equal(buf.astype(dtype).view('u1'), data.astype(dtype).view('u1'))
            else:
                result[sl] = buf.reshape(-1, n)
        if upload is None:
            return result

    dev.load()
    dev.run()
    try:
        for key, buf in arrays.items():
            transfer(key, buf.shape[1], buf.dtype, buf)
        dev.launch('f_run', nonblock=False)
        raw = dict(stats=transfer('stats', 5, np.uint32), clocks=transfer('clocks', 9, np.uint16),
                   hidden=transfer('hidden', slots*9, np.float32),
                   logits=transfer('logits', slots*40, np.float32))
    finally:
        dev.stop()
    require(image == inventory(args.artifact, params), 'changed application')
    np.savez_compressed(args.output, **raw, image=json.dumps(image, sort_keys=True),
                        metadata=metadata, role='hardware' if system else 'simulator', stopped=True)


def audit(raw, p, arrays, vtx, ref):
    pes = p['C']*p['R']
    routes = arrays['flags'][:, :2].astype('u4')
    expected = np.column_stack((np.full(pes, 0x600D, 'u4'), routes*2, routes*22))
    require(raw['stats'].dtype == np.uint32, 'counter type')
    np.testing.assert_array_equal(raw['stats'], expected)
    words = raw['clocks']
    require(words.shape == (pes, 9) and words.dtype == np.uint16, 'clock layout')
    ts = words.reshape(pes, 3, 3) @ np.array([1, 65536, 1 << 32], np.int64)
    work = (ts[:, 1] - ts[:, 0]) % (1 << 48)
    join = (ts[:, 0] - ts[:, 2]) % (1 << 48)
    require(np.all((work > 0) & (join > 0) & (work + join < 1 << 47)), 'clock order')
    return dict(predictions=len(ref['logits']), max_abs=arxiv.check(raw, vtx, ref),
                max_cycles=int(work.max()), median_cycles=float(np.median(work)),
                max_inclusive=int((work+join).max()))


def execute(args):
    require(args.width != 3 or not args.cmaddr, 'synthetic simulator only')
    if args.width == 3:
        data, layout = arxiv.synthetic()
    else:
        require(args.fixture.name == 'case.json', 'fixture manifest')
        data, layout = arxiv.read(args.fixture.parent, Path(__file__).with_name(f'spatial{args.width}.npz'))
    params, arrays, vtx, traffic = arxiv.plan(data, layout)
    require(params['C'] == args.width, 'grid width')
    ref = arxiv.oracle(data)
    metadata = json.dumps(dict(worker=sha(Path(__file__)), planner=sha(Path(arxiv.__file__)),
                               case=arxiv.CASE if args.width != 3 else 'synthetic',
                               grid=arxiv.GRIDS.get(args.width), params=params), sort_keys=True)
    if not args.replay:
        capture(args, params, arrays, metadata)
    with np.load(args.output, allow_pickle=False) as z:
        raw = dict(z)
    role = str(raw['role'])
    require(raw['metadata'] == metadata and raw['stopped'] and
            role in ('hardware', 'simulator'), 'capture identity')
    image = json.loads(str(raw['image']))
    if args.artifact:
        require(image == inventory(args.artifact, params), 'wrong image')
    require(0 < len(image['elf']) <= len(vtx) and
            all(int(image['params'][k]) == v for k, v in params.items()), 'geometry')
    return dict(role=role, params=params, traffic=traffic, capture_sha256=sha(args.output),
                **audit(raw, params, arrays, vtx, ref))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--width', type=int, required=True, choices=(3, 256, 512))
    parser.add_argument('--artifact', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cmaddr')
    parser.add_argument('--replay', action='store_true')
    print(json.dumps(execute(parser.parse_args()), sort_keys=True))
