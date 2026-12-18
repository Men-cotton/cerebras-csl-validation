"""Pack the supplied GraphSAGE-scale-20261218 spatial grids for dense CSL.

The split, reverse incidence and XY traffic model follow arxiv/resident.py
in the study. Replay uses the actual PE tables, including the four tree ports.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


CASE = 'ae519614f7b2d0ec214fa15881a295e78709c231ea0304b2c351f7a0e52080c8'
GRIDS = {
    256: '7aa9460affeabb9a623a2ecb5cd58ec904120a1da0f4987706e99426569e1767',
    512: 'd44fd0402e7e05236dcca98eb50099b53acbb2699741423f682084ccf7b2714c',
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(root, layout_path):
    def checked(path, pin):
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == pin, path.name)
        return raw

    def load(path, pin):
        with np.load(BytesIO(checked(path, pin)), allow_pickle=False) as z:
            return dict(z)

    root, layout_path = Path(root), Path(layout_path)
    config = json.loads(checked(root/'case.json', CASE))
    data = load(root/'graph.npz', config['graph_sha256'])
    for key in ('a_root', 'a_ids', 'b_ids', 'raw_ids'):
        np.testing.assert_array_equal(data[key], np.arange(169343))
    data['x'] = np.vstack([load(root/c['file'], c['sha256'])['x'] for c in config['chunks']])
    require(data['x'].shape == (169343, 128) and data['x'].dtype == np.float32, 'raw X')
    raw = layout_path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(digest in GRIDS.values(), 'spatial grid digest')
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        layout = dict(z)
    require(GRIDS[int(layout['width'])] == digest, 'grid width')
    return data, layout


def synthetic():
    """A four-port hub with one grandchild, parallel edges and an idle PE."""
    edges = [(0, i) for i in [1, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9]]
    edges += [(1, 6), (1, 7), (1, 5), (6, 7)]
    dst, src = np.array(sorted(edges + [(v, u) for u, v in edges])).T
    ptr = np.r_[0, np.bincount(dst).cumsum()]
    rng = np.random.default_rng(43)

    def values(*shape):
        return rng.uniform(-.25, .25, shape).astype('f')

    data = dict(a_ptr=ptr, a_src=src, x=values(10, 128), wn0=values(128, 9),
                wr0=values(128, 9), wn1=values(9, 40), wr1=values(9, 40),
                b0=values(9), b1=values(40))
    layout = dict(width=3, height=3, start=np.r_[0, 6:16], lo=np.r_[0:12:2, ptr[1:-1]],
                  place=np.array([4, 3, 5, 1, 7, 0, 2, 3, 1, 0, 4, 6, 6, 5, 7]),
                  parent=np.r_[-1, 0, 0, 0, 0, 1, np.full(9, -1)])
    return data, layout


def offsets(index):
    """Stable zero-based ordinal of each element within its bucket."""
    order = np.argsort(index, kind='stable')
    counts = np.bincount(index)
    out = np.empty(len(index), dtype=np.int64)
    out[order] = np.arange(len(index)) - (counts.cumsum()-counts)[index[order]]
    return out


def ports(cols):
    # Parent-to-child direction, its reverse, and the row-major step.
    return ((1, 2, -1), (2, 1, 1), (4, 8, -cols), (8, 4, cols))


def routes(a, b, cols, rows):
    """Directed XY link maxima in packets per layer. Tree transfers are separate."""
    def peak(x, y, row, width):
        off = row*width + (x > y)*(cols*rows)
        lo = np.bincount(off+np.minimum(x, y), minlength=2*cols*rows)
        hi = np.bincount(off+np.maximum(x, y), minlength=2*cols*rows)
        return int(np.cumsum(lo-hi).max())

    hops = abs(a % cols-b % cols) + abs(a//cols-b//cols)
    return dict(packets=len(a), hops=int(hops.sum()),
                peak_x=peak(a % cols, b % cols, a//cols, cols),
                peak_y=peak(a//cols, b//cols, b % cols, rows))


def plan(data, layout):
    cols, rows = int(layout['width']), int(layout['height'])
    pes = cols*rows
    place, parent, start, lo = (np.asarray(layout[k], dtype=np.int64)
                                for k in ('place', 'parent', 'start', 'lo'))
    ptr, src = data['a_ptr'].astype('i8'), data['a_src'].astype('i8')
    n = len(data['x'])
    require(len(ptr) == len(start) == n+1 and start[0] == ptr[0] == 0 and
            start[-1] == len(place) == len(parent) == len(lo) and ptr[-1] == len(src)
            and (np.diff(start) > 0).all(), 'CSR extents')
    require(2 <= min(cols, rows) and cols+4 <= 4096 and rows+1 <= 4096
            and place.min() >= 0 and place.max() < pes, 'PE coordinates')
    heads = start[:-1]
    copies = np.diff(start)
    vertex = np.repeat(np.arange(n), copies)
    size = np.diff(np.r_[lo, len(src)])
    require((size > 0).all() and np.array_equal(lo[heads], ptr[:-1]), 'copy intervals')
    kids = np.flatnonzero(parent >= 0)
    require(np.array_equal(np.flatnonzero(parent < 0), heads) and
            (parent[kids] < kids).all() and
            np.array_equal(vertex[parent[kids]], vertex[kids]), 'tree parents')
    # Reserve slot zero for every tree participant, even if a lower numbered
    # unsplit vertex was assigned to the same PE.
    split = copies[vertex] > 1
    order = np.argsort(~split, kind='stable')
    slot = np.empty_like(place)
    slot[order] = offsets(place[order])
    require((slot[split] == 0).all(), 'overlapping trees')
    slots = int(slot.max()) + 1
    chain = np.zeros((pes, 2), 'u2')
    child, par = place[kids], place[parent[kids]]
    require((abs(child//cols-par//cols)+abs(child % cols-par % cols) == 1).all(),
            'nonadjacent replicas')
    for bit, reverse, step in ports(cols):
        take = child-par == step
        chain[par[take], 1] |= bit
        chain[child[take], 0] = reverse

    # Match reverse occurrences stably, including duplicates in the smoke fixture.
    dst = np.repeat(np.arange(len(place)), size)
    key = vertex[dst]*n + src
    rev = src*n + vertex[dst]
    require((np.diff(key) >= 0).all(), 'unsorted CSR')
    index = np.argsort(rev, kind='stable')
    require(np.array_equal(rev[index], key), 'asymmetric graph')
    sender = dst[index]
    del key, rev, index
    target = place[dst]
    remote = target != place[sender]
    packets, occurrence = np.unique(sender[remote]*pes + target[remote], return_inverse=True)
    origin, b = divmod(packets, pes)
    a = place[origin]
    tag = slots + offsets(b)
    edge = slot[sender].copy()
    edge[remote] = tag[occurrence.reshape(-1)]
    flags = np.column_stack([np.bincount(pe, minlength=pes) for pe in (a, b, place)])
    counts = np.zeros((pes, slots+1), 'i8')
    counts[place, slot+1] = size
    eptr = counts.cumsum(axis=1)
    mg = int(eptr.max())
    ntx, nrx = (max(1, int(x)) for x in flags.max(axis=0)[:2])
    require(max(slots+nrx, ntx, mg) <= 65535, 'u16 extents')
    params = dict(C=cols, R=rows, L=slots, NTX=ntx, NRX=nrx, MG=mg)
    tx_slot, tx_tag = (np.zeros((pes, ntx), 'u2') for _ in range(2))
    tx_hdr = np.zeros((pes, ntx), 'u4')
    dest = a, offsets(a)
    tx_slot[dest], tx_tag[dest] = slot[origin], tag
    ns = np.where(b//cols < a//cols, 128, np.where(b//cols > a//cols, 64, 0))
    tx_hdr[dest] = ((b % cols+4) << 20) | ((b//cols+1) << 8) | ns
    traffic = routes(a, b, cols, rows)
    del packets, occurrence, dest, ns, origin, a, b, tag
    table = np.zeros((pes, mg), 'u2')
    offset = eptr[target, slot[dst]] + np.arange(len(src)) - lo[dst]
    table[target, offset] = edge
    del edge
    inv = np.zeros((pes, slots), 'f')
    inv[place, slot] = 1.0 / np.diff(ptr)[vertex]
    vtx = np.full((pes, slots), -1, 'i4')
    vtx[place[heads], slot[heads]] = np.arange(n)
    xval = np.zeros((pes, slots, 128), 'f')
    xval[place, slot] = data['x'][vertex]

    def shared(value):
        # The worker can materialize one contiguous upload stripe at a time.
        return np.broadcast_to(value.ravel(), (pes, value.size))

    arrays = dict(xval=xval.reshape(pes, -1), w0=shared(np.c_[data['wn0'], data['wr0']]),
                  w1=shared(np.c_[data['wn1'], data['wr1']]), b0=shared(data['b0']),
                  b1=shared(data['b1']), chain=chain, eptr=eptr.astype('u2'), src=table,
                  inv=inv, flags=flags.astype('u2'), tx_slot=tx_slot, tx_hdr=tx_hdr, tx_tag=tx_tag)
    # Verify the source copy for every original occurrence, including local
    # and repeated consumers. The decoded edge list is in physical PE order.
    physical = place*slots+slot
    row_base = eptr[:, -1].cumsum()-eptr[:, -1]
    index = row_base[target]+offset
    tail, head, levels = decode(params, arrays)
    require(np.array_equal(tail[index], physical[dst]) and
            np.array_equal(head[index], physical[sender]) and
            np.array_equal(vertex[sender], src), 'CSR occurrence mapping')
    traffic.update(copies=len(place), replicas=len(kids), tree_depth=len(levels),
                   directed_edges=len(src), max_copies=int(copies.max()),
                   mean_edges=len(src)/pes, local_edges=int((~remote).sum()),
                   word_hops=22*traffic['hops']+27*len(kids), empty_pes=int((flags[:, 2] == 0).sum()),
                   input_bytes_per_pe=sum(x.shape[1]*x.itemsize for x in arrays.values()))
    return params, arrays, vtx, traffic


def oracle(data):
    """FP64 on the unsplit graph. Bound the temporary gather to a block of rows."""
    ptr, src = data['a_ptr'], data['a_src']
    degree = np.diff(ptr)[:, None]

    def mean(z):
        out = np.empty_like(z)
        for start in range(0, len(z), 4096):
            offsets = ptr[start:start+4097]
            block = z[src[offsets[0]:offsets[-1]]]
            out[start:start+4096] = np.add.reduceat(block, offsets[:-1]-offsets[0], axis=0)
        return out / degree

    x = data['x'].astype('d')
    h = np.maximum(0, x @ data['wr0'] + mean(x @ data['wn0']) + data['b0'])
    logits = h @ data['wr1'] + mean(h) @ data['wn1'] + data['b1']
    if 'gpu_prediction' in data:
        np.testing.assert_array_equal(logits.argmax(1), data['gpu_prediction'])
    return dict(hidden=h, logits=logits)


def check(outputs, vtx, ref):
    mask = vtx >= 0
    ids = vtx[mask]
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(ref['logits'])))
    errors = {}
    for name in ('hidden', 'logits'):
        wanted = ref[name][ids]
        buf = outputs[name]
        require(buf.dtype == np.float32 and buf.shape == (len(vtx), vtx.shape[1]*wanted.shape[1]),
                'output layout')
        actual = buf.reshape(*vtx.shape, -1)[mask]
        require(np.isfinite(actual).all(), 'nonfinite output')
        np.testing.assert_allclose(actual, wanted, atol=2e-5, rtol=2e-4)
        if name == 'logits':
            np.testing.assert_array_equal(actual.argmax(1), wanted.argmax(1))
        errors[name] = float(abs(actual-wanted).max())
    return errors


def decode(p, a):
    """Return CSR edges as physical slot pairs and tree levels in port order."""
    cols, slots = p['C'], p['L']
    pes = p['R']*cols
    sends, receives, used = a['flags'].astype('i8').T
    require((sends <= p['NTX']).all() and (receives <= p['NRX']).all()
            and (used <= slots).all(), 'message extents')
    q, i = np.where(np.arange(p['NTX']) < sends[:, None])
    word = a['tx_hdr'][q, i].astype('i8')
    x = (word >> 20)-4
    y = ((word >> 8) & 4095)-1
    direction = np.where(y < q//cols, 128, np.where(y > q//cols, 64, 0))
    dst = y*cols+x
    tx, tag = a['tx_slot'][q, i], a['tx_tag'][q, i]
    require(((x >= 0) & (x < cols) & (y >= 0) & (y < p['R']) & (dst != q)).all()
            and np.array_equal(word & 255, direction), 'MP destination')
    require((tx < used[q]).all() and ((tag >= slots) & (tag < slots+receives[dst])).all(),
            'MP slot')
    inbox = np.full((pes, slots+p['NRX']), -1, 'i4')
    inbox[dst, tag] = q*slots+tx
    require(len(dst) == int(receives.sum()) == np.count_nonzero(inbox >= 0), 'MP tag coverage')
    local = np.arange(pes*slots).reshape(pes, slots)
    inbox[:, :slots] = np.where(np.arange(slots) < used[:, None], local, -1)
    ptr = a['eptr'].astype('i8')
    lengths = np.diff(ptr, axis=1)
    require((ptr[:, 0] == 0).all() and (ptr[:, -1] <= p['MG']).all()
            and np.array_equal(lengths > 0, inbox[:, :slots] >= 0)
            and (lengths >= 0).all(), 'local CSR')
    pe, off = np.where(np.arange(p['MG']) < ptr[:, -1, None])
    source = inbox[pe, a['src'][pe, off]]
    require((source >= 0).all(), 'uninitialized CSR source')
    dest = np.repeat(local.ravel(), lengths.ravel())

    parent, children = a['chain'].T
    seen = parent == 0
    require((children < 16).all() and ((used > 0) | ((children | parent) == 0)).all(),
            'tree port masks')
    links = []
    for bit, reverse, step in ports(cols):
        up = np.flatnonzero(children & bit)
        down = up+step
        require(np.array_equal(down, np.flatnonzero(parent == reverse))
                and (abs(up//cols-down//cols)+abs(up % cols-down % cols) == 1).all(),
                'nonreciprocal tree')
        links.append((up, down))
    levels = []
    while not seen.all():
        level = []
        for up, down in links:
            ready = seen[up] & ~seen[down]
            if ready.any():
                level.append((up[ready]*slots, down[ready]*slots))
        require(level, 'cyclic tree or invalid parent')
        levels.append(level)
        for _, down in level:
            seen[down//slots] = True
    return dest, source, levels


def replay(p, a):
    """Approximate each FP32 FMA by a double expression rounded to single."""
    dest, source, levels = decode(p, a)
    pes, slots = len(a['flags']), p['L']
    count = pes*slots

    def mean(z):
        sums = np.zeros_like(z)
        for start in range(0, len(dest), 65536):
            block = slice(start, start+65536)
            np.add.at(sums, dest[block], z[source[block]])
        for level in reversed(levels):
            for up, down in level:
                sums[up] += sums[down]
        return sums * a['inv'].reshape(count, 1)

    def fma(acc, x, w):
        return (acc.astype('d') + x[:, None].astype('d') * w).astype('f')

    x = a['xval'].reshape(count, 128)
    require(all(a[k].strides[0] == 0 for k in ('w0', 'w1', 'b0', 'b1')),
            'expected shared model views')
    w0 = a['w0'].reshape(pes, 128, 18)
    w1 = a['w1'].reshape(pes, 9, 80)
    q = np.zeros((count, 18), 'f')
    # Broadcasting the shared rows avoids a full device-sized weight copy.
    for i in range(128):
        q = fma(q, x[:, i], w0[0, i])
    hidden = np.maximum(0, q[:, 9:] + mean(q[:, :9]) + a['b0'][0])
    for level in levels:
        for up, down in level:
            hidden[down] = hidden[up]
    avg = mean(hidden)
    y = np.broadcast_to(a['b1'][0], (count, 40))
    for i in range(9):
        y = fma(y, hidden[:, i], w1[0, i, 40:])
        y = fma(y, avg[:, i], w1[0, i, :40])
    return dict(hidden=hidden.reshape(pes, -1), logits=y.reshape(pes, -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path)
    parser.add_argument('grid', nargs='?', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(bool(args.root) == bool(args.grid), 'provide both fixture directory and spatial grid')
    data, layout = read(args.root, args.grid) if args.root else synthetic()
    p, a, vtx, traffic = plan(data, layout)
    ref = oracle(data)
    results = dict(params=p, traffic=traffic, predictions=len(data['x']),
                   max_abs=check(replay(p, a), vtx, ref))
    if args.root:
        mask = data['split'] == 2
        labels = ref['logits'].argmax(1)
        results.update(case_sha256=CASE, layout_sha256=GRIDS[p['C']],
                       test_correct=int((labels[mask] == data['labels'][mask]).sum()),
                       test_rows=int(mask.sum()), gpu_mismatches=0)
    print(json.dumps(results, sort_keys=True))
    if args.output:
        (args.output/'params').write_text(','.join(f'{k}:{v}' for k, v in p.items()))


if __name__ == '__main__':
    main()
