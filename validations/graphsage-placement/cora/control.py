"""Prepare the unmodified 16x32 dual-entry image with the place arm's input."""
import argparse
from pathlib import Path
import sys

import numpy as np


def pack(root, dest):
    sys.path.insert(0, str(root / 'validations/graphsage-row-order'))
    from validate_rows import host, load, npz, remap, CASE, PLAN, HERE, prove, sha
    from localize import require
    require(sha(HERE/'selected.json') == PLAN and
            sha(CASE/'case.json') == '64c0b4064400844f47a4373e8f1e1bbaa0f6ad07b72176ba7530f7179dd98431',
            'control case')
    doc = load(CASE/'case.json')
    for f, h in doc['files'].items():
        require(sha(CASE/f) == h, f)
    base = CASE.parents[2]/'graphsage-resident-templates/cases'/doc['original_case']
    model = npz(base/'input_model.npz')
    nodes = np.load(base/'node_ids.npy', allow_pickle=False)
    require(sha(base/'input_model.npz') == doc['original_checkpoint_sha256'] and
            sha(base/'node_ids.npy') == doc['original_node_ids_sha256'], 'original inputs')
    control = npz(CASE/'split.npz')
    who = np.array(load(HERE/'selected.json')['who'])
    a, order = remap(control, who, False)
    prove(control, a, who, order, nodes, model['x'])
    dest.mkdir(exist_ok=True, parents=True)
    np.savez(dest/'inputs.npz', **a)
    witness = npz(CASE/'sim/split-1.npz')
    wanted = {k: witness[k][who] for k in ('pre','hidden','logits','stats','traffic','split_words')}
    wanted['stats'][:, 4] = a['x_ptr'][:, -1].astype('u4') * 32
    np.savez_compressed(dest/'refs.npz', nodes=nodes[who], **wanted,
                        **{'0_'+k:v for k,v in host.reference(model).items()})
    (dest/'params').write_text(','.join(f'{k}:{v}' for k, v in doc['params'].items()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('validation', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    pack(args.validation.resolve(), args.dest)
