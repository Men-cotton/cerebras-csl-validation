"""Recover the study's ordered neighbor lists, but use the original checkpoint for inference."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def import_study(archive, repo, dest):
    def verify(p, expected):
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(p)
    v = repo/'validations'
    split = v/'graphsage-native-hub-pair/cases/r32-dual-entry/split.npz'
    nodes = v/'graphsage-resident-templates/cases/cluster-c16r32-t8-owner-tiles/node_ids.npy'
    verify(split, 'c95e11442e3a00fddceb6023651a8588a91531654017d80c6c8251d0623b3ad4')
    verify(nodes, '26b09557473df12eb3741230a499c4127daff773499bc9d70b593050a65e788c')
    verify(archive, 'daf18acce973f1c5592b992ba7085e2d0a03134f089cb9b8e1b745ca64649c78')
    owner = np.load(nodes, allow_pickle=False).astype('i2')
    with np.load(split, allow_pickle=False) as z:
        counts = z['counts']
        p, j = np.where(np.arange(92) < counts[:, :1])
        addr, tag = z['packet_template'].reshape(512, 92, 10)[p, j, :2].astype(int).T
        dst = (((addr >> 8) & 4095)-1)*16 + (addr >> 20)-4
        cache = np.full((512, 170), -1, 'i2')
        cache[:, :6] = owner
        cache[dst, tag] = owner[p, z['tx_slot'][p, j]]
        ptr, src = z['edge_ptr'], z['edge_src']
        rows = [cache[q, src[q, a:b]] for q in range(512) for a, b in zip(ptr[q], ptr[q, 1:])]
        a, b = z['split_info'][32, 1:]
        rows[0] = np.r_[rows[0], cache[32, src[32, a:b]]]
    edges = np.concatenate(rows)
    assert len(edges) == 10556 and np.all(edges >= 0)
    with ZipFile(archive) as study:
        placements = {}
        for n in (256, 512):
            with study.open(f'cora/placement{n}.txt') as stream:
                locations = np.loadtxt(stream, dtype='i2').reshape(n, -1)
            np.testing.assert_array_equal(np.sort(locations[locations >= 0]), np.arange(2814))
            placements[f'p{n}'] = locations
    np.savez_compressed(dest, slots=owner.ravel(), degree=np.array(list(map(len, rows)), 'u2'),
                        edges=edges, **placements)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('archive', 'validation', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import_study(args.archive, args.validation, args.output)
