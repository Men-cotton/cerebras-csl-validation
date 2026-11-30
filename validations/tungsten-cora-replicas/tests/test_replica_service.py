import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replica_appliance import verify
from replica_audit import numerical, read, replay, timings
from replica_worker import service, sha


class ReplicaService(unittest.TestCase):
    def test_pilot_and_full_release(self):
        build = verify(sha(ROOT/'release.json'))
        self.assertEqual(build['replicas'], 2)
        self.assertEqual((build['params']['C'], build['params']['R']), (16, 32))
        self.assertEqual(sha(ROOT/'bundle/out/program.elf'), build['roles']['hardware']['elf_sha256'])
        pilot = ROOT/'pilot'
        self.assertEqual(replay(pilot, pilot/'capture', 2, 'simulator')['active'], 2)

    def test_reject_misdelivery(self):
        pilot = ROOT/'pilot'
        build = read(pilot/'build.json')
        bad = read(pilot/'negative/result.json')
        pes = build['params']['C'] * build['params']['R']
        self.assertTrue(bad['stopped'])
        self.assertEqual(bad['command_words'], [1, 1])
        self.assertEqual(bad['observed'], [[1, pes], [0xffffffff, 0]])
        data = read(pilot/'capture/capture.json')
        data['samples'][-1]['word'] ^= 1 << 16
        with self.assertRaises(ValueError):
            timings(data['samples'], build['calls'], 2, build['params']['C']*build['params']['R'])
        with np.load(pilot/'fp64.npz') as ref, self.assertRaises(AssertionError):
            numerical(pilot/'capture/logits-0.npy', ref, 1, build['params'])


    def test_available_replica_gets_refilled(self):
        class DirectLink:
            def __init__(self):
                self.receives = {}
                self.dispatches = []

            def receive(self, port, buffer, size, nonblock):
                self.receives[port] = buffer
                return port

            def send(self, port, buffer, size, nonblock):
                tagged = int(buffer[0])
                self.receives[port+1][:] = [tagged, 32]
                self.dispatches.append((port // 2, tagged & 65535))

            def is_task_done(self, read):
                # Replica 1 stays busy until replica 0 receives a second request.
                return read == 1 or (0, 3) in self.dispatches

            def task_wait(self, read):
                pass

        dev = DirectLink()
        samples = service(dev, [(0, 1), (2, 3)], 2, 2, 4, 32)
        self.assertLess(dev.dispatches.index((0, 3)), dev.dispatches.index((1, 3)))
        self.assertEqual(len(samples), 6)
