import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"host-completion"))
from measure import errors, inference, load_case, make_plan, read, reference


class HostCompletion(unittest.TestCase):
    def test_complete_pass_including_real_predecessors(self):
        case = ROOT/"cases/arxiv-whole-p32"
        _, g = load_case(case/"sdk-input")
        cfg = read(case/"csl/build.json")["params"]
        plan = make_plan(g, cfg)
        expected_h, expected_y = reference(g, case/"provenance/weights.npz")
        for lang in ("csl", "tungsten"):
            capture = case/("sim-"+lang)

            class Replies:
                def exchange(self, batch, step, boot):
                    name = f't1-s{step["mode"]}-w{step["index"]:04d}.npz'
                    with np.load(capture/name) as z:
                        return z["reply"], None, None

            outputs = [np.full((len(g[key]), width), np.nan, np.float32) for key,width in
                       zip(("raw_ids","a_ids","b_ids"),(18,9,40))]
            timing = inference(Replies(), g, plan, cfg, outputs, 0, None)
            self.assertGreater(timing["host_completion_ns"], 0)
            self.assertGreaterEqual(timing["host_assembled_ns"], timing["host_completion_ns"])
            errors(outputs[1], expected_h[:, g["live"]])
            errors(outputs[2], expected_y)
            with self.assertRaisesRegex(ValueError, "unexpected tag"):
                inference(Replies(), g, plan, cfg, outputs, 1, None)
