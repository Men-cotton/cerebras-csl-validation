"""Pack seed-43 owners with a local dictionary per PE, preserving the split MP schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supports(x, nodes):
    for row in nodes:
        local = x[np.maximum(row, 0)].copy()
        local[row < 0] = 0
        v, col = np.nonzero(local)
        ids, index = np.unique(col, return_inverse=True)
        yield np.r_[0, np.bincount(v, minlength=len(row)).cumsum()], ids, index, local[v, col]


def prepare(root, tile):
    sys.path.insert(0, str(root / "validations/graphsage-row-order"))
    from validate_rows import host, load, npz, remap, CASE, PLAN, HERE, prove
    require(sha(HERE / 'selected.json') == PLAN and
            sha(CASE / 'split.npz') == 'c95e11442e3a00fddceb6023651a8588a91531654017d80c6c8251d0623b3ad4',
            'unexpected control')
    base = CASE.parents[2] / 'graphsage-resident-templates/cases/cluster-c16r32-t8-owner-tiles'
    require(sha(base / 'input_model.npz') == '04b95b83ef86ad5f58402767310495aeb729f86587919d114260f408c432d3bd'
            and sha(base / 'node_ids.npy') == '26b09557473df12eb3741230a499c4127daff773499bc9d70b593050a65e788c',
            'checkpoint / node map')
    model = npz(base / 'input_model.npz')
    control = npz(CASE / 'split.npz')
    nodes = np.load(base / 'node_ids.npy', allow_pickle=False)
    who = np.array(load(HERE / 'selected.json')['who'])
    a, order = remap(control, who, False)
    prove(control, a, who, order, nodes, model['x'])
    nodes = nodes[who]
    rows = list(supports(model['x'], nodes))
    fw = max(len(r[1]) for r in rows)
    mx = max(len(r[2]) for r in rows)
    nrx = int(a['counts'][:, 1].max())
    require((fw, sum(len(r[1]) for r in rows), sum(len(r[2]) for r in rows), nrx)
            == (116, 39172, 49216, 111), 'dictionary totals')
    p = len(nodes)
    a.update(x_ptr=np.zeros((p, 7), 'u2'), x_val=np.zeros((p, mx), 'f'),
             x_col=np.zeros((p, mx), 'u2'), paired0=np.zeros((p, fw, 32), 'f'))
    w = np.c_[model['wn0'], model['ws0']]
    for i, (ptr, ids, index, values) in enumerate(rows):
        a['x_ptr'][i] = ptr
        a['x_val'][i, :len(values)] = values
        a['x_col'][i, :len(values)] = index
        a['paired0'][i, :len(ids)] = w[ids]
    # H=16, the two 8-wide tiles are adjacent in each weight row.
    a['paired0'] = np.ascontiguousarray(a['paired0'].reshape(p, fw, 2, 16//tile, tile)
                                      .transpose(0, 1, 3, 2, 4)).reshape(p, -1)
    if tile == 16:
        # The seven second-layer outputs retain one padded branch per T lanes.
        original = a['paired1'].reshape(p, 16, 2, 8)
        a['paired1'] = np.pad(original, ((0, 0), (0, 0), (0, 0), (0, 8))).reshape(p, -1)
    wire = a.pop('packet_template').reshape(p, 92, 10)
    a['routes'] = np.ascontiguousarray(wire[:, :, :2]).reshape(p, -1)
    # One mean coefficient per owner. The helper returns an unscaled sum.
    ptr = a['edge_ptr'].astype(int)
    live = np.diff(ptr, axis=1) > 0
    inv = np.zeros((p, 6), 'f')
    pe, slot = np.where(live)
    inv[live] = a['edge_weight'][pe, ptr[pe, slot]]
    a['edge_weight'] = inv
    mg = max(int(ptr[:, -1].max()), int(a['split_info'][32, 2]))
    a['edge_src'] = a['edge_src'][:, :mg].copy()
    params = dict(C=16, R=32, L=6, T=tile, FW=fw, MX=mx, MG=mg, NRX=nrx, NTX=92)
    return params, a, nodes, model, host.reference


def check(output, nodes, ref):
    valid = nodes >= 0
    np.testing.assert_array_equal(np.sort(nodes[valid]), np.arange(2708))
    errors = {}
    for key, y in ref.items():
        actual = output[key].reshape(*nodes.shape, -1)
        require(np.isfinite(actual).all() and not actual[~valid].any(), key)
        expected = y[nodes[valid]]
        np.testing.assert_allclose(actual[valid], expected, atol=2e-5, rtol=2e-4)
        if key == 'logits':
            np.testing.assert_array_equal(actual[valid].argmax(1), expected.argmax(1))
        errors[key] = float(abs(actual[valid] - expected).max())
    return errors


def oracle(params, a, nodes, model, reference):
    t = params['T']
    words = a['paired0'].reshape(512, -1, 16//t, 2, t)
    weights = words.transpose(0, 1, 3, 2, 4).reshape(512, -1, 32)
    owner, edge = np.where(np.arange(params['MX']) < a['x_ptr'][:, -1, None])
    slots = np.repeat(np.arange(nodes.size), np.diff(a['x_ptr'], axis=1).ravel()) % 6
    final = a['paired1'].reshape(512, 16, 2, t)
    expected_w1 = np.stack([model['wn1'], model['ws1']], axis=1)
    np.testing.assert_array_equal(final[:, :, :, :7], np.broadcast_to(expected_w1, (512, 16, 2, 7)))
    require(not final[:, :, :, 7:].any(), 'nonzero padding')
    degree = np.bincount(model['dst'], minlength=len(model['x']))
    np.testing.assert_array_equal(a['edge_weight'][nodes >= 0],
                                  (1 / np.maximum(1, degree[nodes[nodes >= 0]])).astype('f'))
    for scale in (1., .5):
        x = model['x'] * np.float32(scale)
        projection = np.zeros((512, 6, 32), 'f')
        np.add.at(projection, (owner, slots),
                  weights[owner, a['x_col'][owner, edge]] * a['x_val'][owner, edge, None] * scale)
        expected = x.astype('d') @ np.c_[model['wn0'], model['ws0']].astype('d')
        np.testing.assert_allclose(projection[nodes >= 0], expected[nodes[nodes >= 0]], atol=2e-6)
        yield reference(dict(model, x=x))


def pack(root, tile, dest):
    # Empty slot, empty support, repeated support across vertices.
    sample = next(supports(np.array([[1., 0.], [2., 3.], [0., 0.]]), np.array([[0, -1, 1, 2]])))
    np.testing.assert_array_equal(sample[0], [0, 1, 1, 3, 3])
    np.testing.assert_array_equal(sample[2], [0, 0, 1])
    params, a, nodes, model, reference = prepare(root, tile)
    refs = list(oracle(params, a, nodes, model, reference))
    dest.mkdir(exist_ok=True, parents=True)
    np.savez(dest/'inputs.npz', **a)
    np.savez_compressed(dest/'refs.npz', nodes=nodes,
                        **{f'{i}_{k}': v for i, r in enumerate(refs) for k, v in r.items()})
    (dest/'params').write_text(','.join(f'{k}:{v}' for k, v in params.items()))
    print(json.dumps(dict(params=params, words=30 if tile == 8 else 27,
                          inputs=sha(dest/'inputs.npz'), refs=sha(dest/'refs.npz'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('validation', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('tile', type=int, choices=[8, 16])
    args = parser.parse_args()
    pack(args.validation.resolve(), args.tile, args.dest)
