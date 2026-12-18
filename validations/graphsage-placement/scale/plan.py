"""Split symmetric edges across adjacent owners and pack support-local GraphSAGE."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

CHECKPOINT = "04b95b83ef86ad5f58402767310495aeb729f86587919d114260f408c432d3bd"


def graph(checkpoint, smoke):
    if smoke:
        # A two-PE hub, repeated edges, an isolated vertex and a zero input.
        rng = np.random.default_rng(7)
        sizes = dict(x=(6, 5), wn0=(5, 16), ws0=(5, 16), b0=(16,),
                     wn1=(16, 7), ws1=(16, 7), b1=(7,))
        data = {k: rng.normal(size=s).astype('f') for k, s in sizes.items()}
        data['x'][5] = 0
        a = np.repeat([1, 2, 3, 4], [6, 5, 2, 1])
        b = np.zeros_like(a)
        return dict(data, src=np.r_[a, b], dst=np.r_[b, a])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError('wrong trained Cora model')
    with np.load(checkpoint, allow_pickle=False) as z:
        return dict(z)


def split(data):
    n = len(data['x'])
    edges = Counter(zip(data['src'].tolist(), data['dst'].tolist()))
    if any(s == d or edges[d, s] != m for (s, d), m in edges.items()):
        raise ValueError("requires symmetric non-self edge multiplicities")
    # Assign the two orientations of an undirected occurrence to the same pair
    # of copies. A chunk's feature row serves both outgoing and incoming work.
    chunks = [[] for _ in range(n)]
    for (s, d), m in sorted(edges.items()):
        if s < d:
            for _ in range(m):
                a, b = len(chunks[s]) // 12, len(chunks[d]) // 12
                chunks[s].append((d, b))
                chunks[d].append((s, a))
    return {(v, k // 12): row[k:k+12] for v, row in enumerate(chunks)
            for k in range(0, max(len(row), 1), 12)}


def place(data, adj, cols, rows, slots):
    pes = cols * rows
    support = [np.flatnonzero(x) for x in data['x']]
    owner = {}
    nodes = [[] for _ in range(pes)]
    words = np.zeros(pes, dtype=int)
    loads = np.zeros(pes, dtype=int)
    fills = np.zeros(pes, dtype=int)
    features = np.zeros((pes, data['x'].shape[1]), dtype=bool)
    distinct = np.zeros(pes, dtype=int)
    xs, ys = np.arange(pes) % cols, np.arange(pes) // cols

    def assign(copy, p):
        owner[copy] = (p, len(nodes[p]))
        nodes[p].append(copy)
        ids = support[copy[0]]
        loads[p] += len(adj[copy])
        words[p] += len(ids)
        fills[p] += 1
        features[p, ids] = True
        distinct[p] = features[p].sum()

    # On each chain slot zero is the hub. Suffixes reduce west, projected
    # second-layer neighbor vectors propagate back east. Chains never overlap.
    counts = Counter(v for v, _ in adj)
    hubs = sorted((k, v) for v, k in counts.items() if k > 1)
    ends = [0] * rows
    for k, v in reversed(hubs):
        y = ends.index(min(ends))
        if ends[y] + k > cols:
            raise ValueError('hub chains do not fit')
        for i in range(k):
            assign((v, i), y * cols + ends[y] + i)
        ends[y] += k

    pending = sorted((copy for copy in adj if copy not in owner),
                     key=lambda c: (-5 * len(adj[c]) - len(support[c[0]]), c))
    for c in pending:
        ids = support[c[0]]
        delta = len(ids) - features[:, ids].sum(axis=1)
        # Pay for unique weight rows and explicit endpoint service. Prefer
        # already linked PEs to retain local graph edges when possible.
        fee = 3 * delta + distinct + 0.25 * words + 2 * loads + 2 * fills
        for neighbor in adj[c]:
            if neighbor in owner:
                p = owner[neighbor][0]
                fee += 0.22 * (abs(xs - xs[p]) + abs(ys - ys[p]))
                fee[p] -= 28
        fee[fills == slots] = np.inf
        assign(c, int(fee.argmin()))
    return nodes, owner, support, dict(FW=int(max(distinct)), MX=int(max(words)), MG=int(max(loads)))


def study_placement(data, pes, slots, tree=False):
    """Translate supplied expanded ids to (checkpoint vertex, occurrence chunk)."""
    with np.load(Path(__file__).with_name('seed7.npz'), allow_pickle=False) as z:
        old, degrees, flat = z['slots'], z['degree'], z['edges']
        if pes <= 512:
            layout = z[f'p{pes}']
    if pes > 512:
        with np.load(Path(__file__).with_name('grids.npz'), allow_pickle=False) as z:
            layout = z[('tree' if tree else 'placement') + str(pes)]
        np.testing.assert_array_equal(np.sort(layout[layout >= 0]), np.arange(2814))
    valid = old >= 0
    np.testing.assert_array_equal(np.sort(old[valid]), np.arange(len(data['x'])))
    np.testing.assert_array_equal(degrees[valid], np.bincount(data['dst'])[old[valid]])
    assert not degrees[~valid].any()
    dst = np.repeat(old, degrees)
    assert Counter(zip(dst.tolist(), flat.tolist())) == Counter(
        zip(data['dst'].tolist(), data['src'].tolist()))
    data['physical'] = np.flatnonzero(valid)[np.argsort(old[valid])]
    parts, reverse = {}, {}
    for v, row in zip(old.tolist(), np.split(flat, degrees.cumsum()[:-1])):
        k = (len(row)+11)//12
        for j in range(k):
            segment = row[len(row)*j//k:len(row)*(j+1)//k].tolist()
            parts[v, j] = segment
            for u in segment:
                assert (v, u) not in reverse
                reverse[v, u] = (v, j)
    adj = {copy: [reverse[u, copy[0]] for u in segment] for copy, segment in parts.items()}
    assert len(adj) == 2814 and layout.shape == (pes, slots)
    labels = list(parts)
    nodes = [[labels[i] for i in row if i >= 0] for row in layout]
    owner = {copy: (p, j) for p, row in enumerate(nodes) for j, copy in enumerate(row)}
    assert len(owner) == len(labels) == sum(map(len, nodes))
    for (v, k), (p, j) in owner.items():
        if k and not tree:
            assert j == 0 and p % GRIDS[pes][0] and owner[v, k-1] == (p-1, 0)
    support = []
    for row in data['x']:
        ids = np.flatnonzero(row)
        support.append(ids[np.argsort((ids % 16)*90 + ids//16)])
    distinct = [len({i for v, _ in row for i in support[v]}) for row in nodes]
    caps = dict(FW=max(distinct),
                MX=max(sum(len(support[v]) for v, _ in row) for row in nodes),
                MG=max(sum(len(adj[c]) for c in row) for row in nodes))
    assert sum(distinct) == {512: 39682, 256: 35074, 1024: 44786, 3072: 51093}[pes]
    return adj, nodes, owner, support, caps


GRIDS = {4: (2, 3), 256: (16, 12), 512: (16, 6), 1024: (32, 3), 3072: (64, 1)}


def tree_links(owner, pes, cols):
    # The 14-copy hub uses a central spine. Other groups remain horizontal.
    comb = [None, 0, 0, 1, 2, 0, 0, 5, 5, 6, 6, 7, 8, 9]
    links = np.zeros((pes, 2), 'u2')
    for (v, k), (child, j) in sorted(owner.items()):
        if not k:
            continue
        parent, slot = owner[v, comb[k] if (v, 13) in owner else k-1]
        assert j == slot == 0
        dy = parent//cols - child//cols
        dx = parent%cols - child%cols
        up, down = {(-1, 0): (1, 2), (1, 0): (2, 1),
                    (0, -1): (4, 8), (0, 1): (8, 4)}[dx, dy]
        assert not links[child, 0] and not links[parent, 1] & down
        links[child, 0] = up
        links[parent, 1] |= down
    return links


def single_fixture(data):
    # A triangle exercises two fixed-length packets and a silent PE.
    a = np.array([0, 1, 2])
    b = np.roll(a, 1)
    return dict(data, x=data['x'][:4], src=np.r_[a, b], dst=np.r_[b, a])


def plan(data, pes, greedy=False, *, mode=0, tree=False):
    cols, slots = GRIDS[pes]
    rows = pes // cols
    if tree and pes != 3072 or greedy and pes > 512:
        raise ValueError('unsupported grid')
    if mode and pes == 4:
        slots = 1
    if mode not in range(4) or mode and slots != 1:
        raise ValueError('fixed packets require one copy per PE')
    if greedy or pes == 4:
        adj = split(data)
        nodes, owner, support, caps = place(data, adj, cols, rows, slots)
    else:
        adj, nodes, owner, support, caps = study_placement(data, pes, slots, tree)
    replicas = len(adj) - len(support)
    outgoing = [[] for _ in nodes]
    cache = []
    links = Counter()
    for p, row in enumerate(nodes):
        sources = sorted({s for c in row for s in adj[c] if owner[s][0] != p})
        lookup = {c: i for i, c in enumerate(row)}
        for i, source in enumerate(sources, slots):
            lookup[source] = i
            q, slot = owner[source]
            y, x = divmod(q, cols)
            dy, dx = divmod(p, cols)
            ns = 0x80 if dy < y else 0x40 if dy > y else 0
            header = ((dx + 4) << 20) | ((dy + 1) << 8) | ns
            outgoing[q].append((slot, header, i))
            while x != dx:
                step = 1 if x < dx else -1
                links['x', x, y, step] += 1
                x += step
            while y != dy:
                step = 1 if y < dy else -1
                links['y', x, y, step] += 1
                y += step
        cache.append(lookup)
    ntx = max(1, max(map(len, outgoing)))
    nrx = max(1, max(len(lookup) - len(row) for lookup, row in zip(cache, nodes)))
    params = dict(C=cols, R=rows, L=slots, NTX=ntx, NRX=nrx, **caps)

    def zero(n, dtype='uint16'):
        return np.zeros((pes, n), dtype)

    xptr, xcol, xval = zero(slots+1), zero(caps['MX']), zero(caps['MX'], 'f')
    eptr, src, inv = zero(slots+1), zero(caps['MG']), zero(slots, 'f')
    w0 = zero(caps['FW'] * 32, 'f')
    vtx, flags = zero(slots), zero(3)
    vtx.fill(65535)
    tx_slot, tx_hdr, tx_tag = zero(ntx), zero(ntx, 'uint32'), zero(ntx)
    degree = np.bincount(data['dst'], minlength=len(support))
    features = np.full(xval.shape, -1, dtype=int)
    for p, row in enumerate(nodes):
        dictionary = sorted({i for v, _ in row for i in support[v]})
        w0[p, :len(dictionary)*32] = np.c_[data['wn0'][dictionary], data['ws0'][dictionary]].ravel()
        flags[p] = len(outgoing[p]), len(cache[p]) - len(row), len(row)
        for i, (slot, header, tag) in enumerate(outgoing[p]):
            tx_slot[p, i], tx_hdr[p, i], tx_tag[p, i] = slot, header, tag
        for j in range(slots):
            xptr[p, j+1] = xptr[p, j]
            eptr[p, j+1] = eptr[p, j]
            if j >= len(row):
                continue
            v, k = row[j]
            if k == 0:
                vtx[p, j] = v
            inv[p, j] = 1.0 / max(1, degree[v])
            xptr[p, j+1] += len(support[v])
            sl = slice(*xptr[p, j:j+2])
            xcol[p, sl] = np.searchsorted(dictionary, support[v])
            features[p, sl] = v * data['x'].shape[1] + support[v]
            eptr[p, j+1] += len(adj[row[j]])
            src[p, slice(*eptr[p, j:j+2])] = [cache[p][s] for s in adj[row[j]]]
    chain = zero(2)
    for (v, k), (p, j) in owner.items():
        if j == 0:
            chain[p] = k > 0, (v, k+1) in owner
    if tree:
        chain = tree_links(owner, pes, cols)
    if mode:
        if not tree:
            chain[:, 1] *= 2  # east child mask
        params.update(MODE=mode, TREE=int(tree))
        for p, count in enumerate(flags[:, 1]):
            if eptr[p, 1] != count or sorted(src[p, :count]) != list(range(1, count+1)):
                raise ValueError('each packet must have exactly one consumer')
    elif tree:
        raise ValueError('tree requires the new receiver')
    arrays = dict(xptr=xptr, xcol=xcol, w0=w0, eptr=eptr, src=src, inv=inv,
                  tx_slot=tx_slot, tx_hdr=tx_hdr, tx_tag=tx_tag, flags=flags, chain=chain,
                  w1=np.tile(np.c_[data['wn1'], data['ws1']].ravel(), (pes, 1)),
                  b0=np.tile(data['b0'], (pes, 1)), b1=np.tile(data['b1'], (pes, 1)))
    counts = Counter(v for v, _ in adj)
    assert int(flags[:, 0].sum()) == int(flags[:, 1].sum())
    traffic = dict(packets=int(flags[:, 0].sum()), hops=sum(links.values()),
                   peak_x=max([0] + [n for (a, *_), n in links.items() if a == 'x']),
                   peak_y=max([0] + [n for (a, *_), n in links.items() if a == 'y']),
                   word_hops=27*sum(links.values()) + 30*replicas, replicas=replicas,
                   split_vertices=sum(k > 1 for k in counts.values()), nnz=int(xptr[:, -1].sum()),
                   directed_edges=int(eptr[:, -1].sum()))
    if pes > 4 and not greedy:
        expected = {512: (4329, 39090, 45, 62, 19, 17, 30, 119, 99),
                    256: (3400, 24126, 59, 73, 28, 28, 54, 226, 167),
                    1024: (6660, 62727, 51, 45, 12, 13, 15, 66, 61),
                    3072: ((10556, 88918, 48, 32, 12, 12, 12, 30, 30) if tree else
                           (10556, 84852, 66, 25, 12, 12, 12, 30, 30))}
        assert (traffic['packets'], traffic['hops'], traffic['peak_x'], traffic['peak_y'],
                ntx, nrx, caps['MG'], caps['MX'], caps['FW']) == expected[pes]
    return params, arrays, features, vtx, traffic


def oracle(data, x):
    """Mean first on the original COO, independent of placement."""
    src, dst = data['src'], data['dst']
    degree = np.maximum(np.bincount(dst, minlength=len(x)), 1)
    def layer(y, i):
        mean = np.zeros_like(y)
        np.add.at(mean, dst, y[src])
        return y @ data['ws'+i] + (mean / degree[:, None]) @ data['wn'+i] + data['b'+i]
    pre = layer(x.astype('d'), '0')
    h = np.maximum(pre, 0)
    norm = np.linalg.norm(h, axis=1, keepdims=True)
    h /= np.where(norm == 0, 1, norm)
    return dict(pre=pre, hidden=h, logits=layer(h, '1'))


def reduction_order(p, chain):
    # Parent before child for distribution, reverse for the reduction.
    cols = p['C']
    queue = list(np.flatnonzero(chain[:, 0] == 0))
    seen = set(queue)
    edges = []
    for q in queue:
        for bit, stride, other in [(8, cols, 4), (4, -cols, 8), (2, 1, 1), (1, -1, 2)]:
            if chain[q, 1] & bit:
                child = q + stride
                assert 0 <= child < len(chain) and child not in seen and chain[child, 0] == other
                assert abs(q%cols-child%cols) + abs(q//cols-child//cols) == 1
                seen.add(child)
                queue.append(child)
                edges.append((q, child))
    assert len(seen) == len(chain)
    return edges


def replay(p, a, xval, rng=None):
    """Decode actual CSR, MP tags and chain flags in FP32."""
    pes, l = len(xval), p['L']
    paired = np.zeros((pes, l, 32), 'f')
    w = a['w0'].reshape(pes, -1, 32)
    for q in range(pes):
        for j in range(l):
            lo, hi = a['xptr'][q, j:j+2]
            for e in range(lo, hi):
                paired[q, j] += xval[q, e] * w[q, a['xcol'][q, e]]
    edges = reduction_order(p, a['chain']) if p.get('MODE') else [
        (q-1, q) for q in range(pes) if a['chain'][q, 0]]
    result = {}
    for n in [16, 7]:
        cache = np.full((pes, l+p['NRX'], n), np.nan, 'f')
        cache[:, :l] = paired[:, :, :n]
        for q, (ntx, _, _) in enumerate(a['flags']):
            for i in range(ntx):
                word = int(a['tx_hdr'][q, i])
                dest = (((word >> 8) & 4095)-1)*p['C'] + (word >> 20)-4
                slot = a['tx_tag'][q, i]
                assert slot >= l and np.isnan(cache[dest, slot]).all()
                cache[dest, slot] = cache[q, a['tx_slot'][q, i]]
        sums = np.zeros_like(paired[:, :, :n])
        for q in reversed(range(pes)):
            for j in range(l):
                lo, hi = a['eptr'][q, j:j+2]
                slots = a['src'][q, lo:hi]
                if rng is not None and p.get('MODE', 0) >= 2:
                    slots = rng.permutation(slots)
                for slot in slots:
                    sums[q, j] += cache[q, slot]
        for parent, child in reversed(edges):
            sums[parent, 0] += sums[child, 0]
        out = paired[:, :, n:] + sums*a['inv'][:, :, None]
        if n == 7:
            result['logits'] = out + a['b1'][:, None]
            return result
        result['pre'] = out + a['b0'][:, None]
        h = np.maximum(result['pre'], 0)
        norms = np.linalg.norm(h, axis=2, keepdims=True)
        h /= np.where(norms == 0, 1, norms)
        result['hidden'] = h
        paired = h @ a['w1'].reshape(pes, 16, 14)
        for parent, child in edges:
            paired[child, 0, :7] = paired[parent, 0, :7]


def check(raw, vtx, ref):
    valid = vtx != 65535
    ids = vtx[valid]
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(ref['logits'])))
    errors = {}
    for k, wanted in ref.items():
        actual = raw[k].reshape(*vtx.shape, -1)[valid]
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, wanted[ids], rtol=2e-4, atol=2e-5)
        if k == 'logits':
            np.testing.assert_array_equal(actual.argmax(1), wanted[ids].argmax(1))
        errors[k] = float(abs(actual-wanted[ids]).max())
    return errors


def frames(data, features):
    rng = np.random.default_rng(7)
    original = data['x']
    perturbed = original.copy()
    mask = original != 0
    if 'physical' in data:
        v, f = np.where(mask)
        jitter = rng.uniform(.5, 1.5, (3072, 1440)).astype('f')
        perturbed[mask] *= jitter[data['physical'][v], (f % 16)*90 + f//16]
    else:
        perturbed[mask] *= rng.uniform(0.5, 1.5, mask.sum()).astype('f')
    for x in [original, original * np.float32(0.5), perturbed]:
        yield np.where(features >= 0, x.ravel()[features], np.float32(0)), oracle(data, x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--pes', type=int, choices=GRIDS, default=512)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--mode', type=int, default=0)
    parser.add_argument('--tree', action='store_true')
    args = parser.parse_args()
    data = graph(args.checkpoint, args.pes == 4)
    if args.pes == 4 and args.mode:
        data = single_fixture(data)
    params, a, features, vtx, traffic = plan(data, args.pes, args.greedy,
                                            mode=args.mode, tree=args.tree)
    if args.pes != 4:
        assert (traffic['replicas'], traffic['split_vertices'], traffic['nnz'],
                traffic['directed_edges']) == (106, 64, 51093, 10556)
    audit = []
    for xval, ref in frames(data, features):
        audit.append(check(replay(params, a, xval, np.random.default_rng(7)), vtx, ref))
    print(json.dumps(dict(params=params, traffic=traffic, max_abs=audit)))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/'params').write_text(','.join(f'{k}:{v}' for k, v in params.items()))
