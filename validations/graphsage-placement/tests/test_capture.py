"""Reject numerical corruption and bad deployment identities offline."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from test_cases import HERE, launch


class TestCapture(unittest.TestCase):
    def test_products_replay(self):
        sys.path.insert(0,str(HERE/'products'))
        from interval import load, ordered_rows, classify, pack
        from worker import replay
        from argparse import Namespace
        z = load(launch.WINDOW)
        pack(z)
        reply = np.zeros((3,32,585), 'u4')
        reply[:,:,[0,3,6]] = [1,2,3]
        for i, scale in enumerate((1.,.5,1.)):
            acc = np.zeros((384,16),'f')
            for row, neighbors in enumerate(ordered_rows(z)):
                for source in neighbors:
                    acc[row] += z['feature_table'][source]*scale
            x = acc.reshape(2,32,6,16).transpose(1,0,2,3).reshape(32,12,16)
            reply[i,:,9:] = classify(z,x,scale).view('u4').reshape(32,-1)
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(output=Path(tmp)/'capture.npz', artifact=None, repeats=1)
            def save():
                np.savez(args.output, reply=reply, role='simulator', stopped=True,
                         scales=[1.,.5,1.], records=[[71680,1,1,1]]*3,
                         setup=[[30848,1],[384,1],[1584,1]],
                         source=[launch.sha(HERE/'products'/n) for n in ('worker.py','interval.py')],
                         fixture=launch.sha(launch.WINDOW),
                         image=json.dumps(dict(depth=0,elf={f'out_{x}_0.elf':'mock' for x in range(32)})))
            save()
            self.assertEqual(replay(args,z)['role'], 'simulator')
            reply[0,0,9]=0x7fc00000
            save()
            with self.assertRaises(ValueError):
                replay(args,z)
