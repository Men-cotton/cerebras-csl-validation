"""Run one owner-local Cora image with changing values, or replay its saved tensors."""
import argparse
import json
from pathlib import Path

import numpy as np

from localize import check, require, sha


def counters(a, raw, tile):
    batches = 3 if tile == 8 else 2
    counts = a['counts'].astype('u4')
    np.testing.assert_array_equal(raw['traffic'], np.column_stack(
        (counts * batches, counts * (30 if tile == 8 else 27))))
    partial = np.zeros((512, 2), 'u4')
    partial[[0, 16], 0] = 23
    partial[[16, 32], 1] = 23
    np.testing.assert_array_equal(raw['split_words'], partial)
    expected = np.zeros((512, 10), 'u4')
    expected[:, 0] = 0x600D
    expected[:, 3] = counts[:, 1]*batches
    expected[:, 4] = a['x_ptr'][:, -1].astype('u4')*32
    expected[:, 5] = a['edge_ptr'][:, -1].astype('u4')*23
    expected[32, 5] += 105*23
    expected[:, 7] = batches
    expected[:, 8] = (a['slots'] != 65535).sum(1)
    expected[:, 6] = expected[:, 8]*32*7
    expected[:, 9] = np.any(raw['hidden'].reshape(512, 6, 16) != 0, axis=2).sum(1)
    np.testing.assert_array_equal(raw['stats'], expected)


FIELDS = dict(pre=(96, 'f'), hidden=(96, 'f'), logits=(42, 'f'), traffic=(4, 'u4'),
              stats=(10, 'u4'), clocks=(9, 'u2'), split_words=(2, 'u4'))


def capture(args, arrays, scales):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform)
    params = json.loads((args.artifact/'out.json').read_text())['params']
    require(int(params['T']) == args.tile and not args.output.exists(), 'tile or existing capture')
    image = dict(params=params, elf={p.name: sha(p) for p in (args.artifact/'bin').glob('*.elf')})
    platform = get_platform(args.cmaddr, SimfabConfig(num_threads=1, suppress_trace=True), SdkTarget.WSE3)
    hw = bool(args.cmaddr)
    require(platform.is_system() == hw and platform.is_simulation() != hw, 'platform')
    dev = SdkRuntime(str(args.artifact), cmaddr=args.cmaddr,
                     **({} if hw else dict(simfab_numthreads=1, suppress_simfab_trace=True)))

    def copy(name, values, read):
        small = values.dtype == np.uint16
        buf = values.astype('u4') if small else np.ascontiguousarray(values)
        dtype = MemcpyDataType.MEMCPY_16BIT if small else MemcpyDataType.MEMCPY_32BIT
        fn = dev.memcpy_d2h if read else dev.memcpy_h2d
        pair = (buf.ravel(), dev.get_id(name))
        fn(*(pair if read else pair[::-1]), 0, 0, 16, 32, values.shape[1], streaming=False,
           nonblock=False, order=MemcpyOrder.ROW_MAJOR, data_type=dtype)
        return buf.astype(values.dtype, copy=False)

    def upload(name, values):
        copy(name, values, False)
        verify = copy(name, np.zeros_like(values), True)
        np.testing.assert_array_equal(verify.view('u1'), values.view('u1'))

    raw = {}
    dev.load()
    dev.run()
    try:
        for name, values in arrays.items():
            if name != 'x_val':
                upload(name, values)
        for frame, scale in enumerate(scales):
            upload('x_val', arrays['x_val']*np.float32(scale))
            dev.launch('f_run', nonblock=False)
            for k, (length, kind) in FIELDS.items():
                raw[f'{frame}_{k}'] = copy(k, np.zeros((512, length), kind), True)
    finally:
        dev.stop()
    np.savez_compressed(args.output, **raw, role='hardware' if hw else 'simulator',
                        image=json.dumps(image), inputs=sha(args.fixture), scales=scales, stopped=True)


def run(args):
    with np.load(args.fixture, allow_pickle=False) as z:
        a = dict(z)
    scales = ([1., .5, 1.] * 3)[:args.frames]
    if not args.replay:
        capture(args, a, scales)
    with np.load(args.output, allow_pickle=False) as z:
        raw = dict(z)
    require(raw['stopped'] and raw['inputs'] == sha(args.fixture) and
            int(json.loads(str(raw['image']))['params']['T']) == args.tile, 'capture identity')
    np.testing.assert_array_equal(raw['scales'], scales)
    with np.load(args.fixture.with_name('refs.npz'), allow_pickle=False) as z:
        refs = dict(z)
    report = []
    for i, scale in enumerate(scales):
        r = {k: raw[f'{i}_{k}'] for k in FIELDS}
        for k, (n, dtype) in FIELDS.items():
            require(r[k].shape == (512, n) and r[k].dtype == np.dtype(dtype), 'layout '+k)
        counters(a, r, args.tile)
        wanted = {k: refs[f'{int(scale != 1)}_{k}'] for k in ('pre', 'hidden', 'logits')}
        err = check(r, refs['nodes'], wanted)
        for k in wanted:
            np.testing.assert_array_equal(r[k].view('u4'), raw[f'{int(scale != 1)}_{k}'].view('u4'))
        ts = r['clocks'].reshape(512, 3, 3) @ np.array([1, 65536, 1 << 32], np.int64)
        work = (ts[:, 1] - ts[:, 0]) % (1 << 48)
        join = (ts[:, 0] - ts[:, 2]) % (1 << 48)
        require(np.all((work > 0) & (join > 0) & (work + join < 1 << 47)), 'clock order')
        report.append(dict(scale=scale, max_cycles=int(work.max()), inclusive=int((work+join).max()),
                           max_abs=err, predictions=2708))
    return dict(role=str(raw['role']), tile=args.tile, frames=report, capture_sha256=sha(args.output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', type=Path)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tile', type=int, choices=[8, 16], required=True)
    parser.add_argument('--frames', type=int, choices=[3, 9], default=3)
    parser.add_argument('--cmaddr')
    parser.add_argument('--replay', action='store_true')
    print(json.dumps(run(parser.parse_args())))
