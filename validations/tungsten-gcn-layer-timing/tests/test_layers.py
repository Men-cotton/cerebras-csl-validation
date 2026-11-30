"""Check the SDK pilot against its oracle and reject invalid layer times."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from appliance import audit, verify
from worker import diagnostics, sha

PILOT = HERE/'pilot'


class Layers(unittest.TestCase):
    def test_six_frame_replay(self):
        full = verify(sha(HERE/'release.json'))
        pilot = json.loads((PILOT/'build.json').read_text())
        self.assertEqual(full['source'], pilot['source'])
        self.assertEqual((full['params']['C'], full['params']['R']), (16, 32))
        self.assertEqual(sha(HERE/'reference.npz'), full['comparison_reference_sha256'])
        self.assertEqual(sha(HERE/'bundle/out/program.elf'), full['roles']['hardware']['elf_sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(PILOT/'capture', out/'capture')
            summaries = audit(out, PILOT, 'simulator')
            self.assertEqual([r['warmup'] for r in summaries], [True] + [False]*5)
            with (out/'layers.csv').open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6 * 32)
        for row in rows:
            self.assertEqual(int(row['layer1_cycles']) + int(row['layer2_cycles']), int(row['total_cycles']))
        for s in summaries:
            self.assertEqual(s['layer1_at_slowest'] + s['layer2_at_slowest'], s['max_total'])

    def test_invalid_middle_and_counter_wrap(self):
        p = json.loads((PILOT/'build.json').read_text())['params']
        with np.load(PILOT/'capture/frame-2.npz') as raw, np.load(PILOT/'reference.npz') as ref:
            words = raw['reply']
            words[6:9] = words[3:6]
            with self.assertRaisesRegex(ValueError, 'layer boundary'):
                diagnostics(words, p, 2, ref)
            words[3:12] = [65534, 65535, 65535, 1, 0, 0, 5, 0, 0]
            np.testing.assert_array_equal(diagnostics(words, p, 2, ref)[0], [3, 4, 7])
