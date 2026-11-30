import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from appliance import replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(params=dict(NX=2, NY=1, O=2), nodes=1, atol=1e-5, rtol=1e-5, payload_sha256="case")
        self.payload = dict(node_ids=np.array([[0]]), logits_0=np.array([[1.,0.]]), logits_1=np.array([[0.,2.]]))
        self.raw = {}
        self.result = dict(backend="simulator", params=self.cfg["params"], payload_sha256="case", windows=[])
        epochs = [0,0]
        for active in (1,2):
            win = dict(active=active, per_replica={})
            for group, offset in (("warmup_events",0),("events",100)):
                win[group] = []
                for rid in range(active):
                    epochs[rid] += 1
                    e = epochs[rid]
                    win[group].append([rid,e,10+rid+offset,20+rid+offset,(rid<<16)|e])
                    win["per_replica"][str(rid)] = dict(p50_us=.01,p95_us=.01,n=1)
            elapsed = 9 + active
            win.update(elapsed_ns=elapsed, pooled_p95_us=.01, throughput_per_sec=active*1e9/elapsed)
            self.result["windows"].append(win)
            for rid in range(2):
                self.raw[f"active{active}_r{rid}"] = (self.payload[f"logits_{rid}"].copy() if rid<active else np.zeros((1,2)))

    def check(self):
        replay(self.cfg,self.payload,self.result,self.raw,"simulator",1,1)

    def test_pass(self):
        self.check()

    def test_reject_wrong_region_receipt(self):
        self.result["windows"][1]["events"][1][-1] &= 65535
        with self.assertRaisesRegex(ValueError,"receipt"):
            self.check()

    def test_reject_crossed_logits(self):
        self.raw["active2_r1"] = self.raw["active2_r0"].copy()
        with self.assertRaises(AssertionError):
            self.check()
