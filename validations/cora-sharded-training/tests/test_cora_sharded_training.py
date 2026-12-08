"""Offline verification of cora-sharded-training cases, CSL sources, and appliance contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

FAMILY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FAMILY))
import appliance


class CoraShardedTrainingTest(unittest.TestCase):
    def test_cases_and_digests(self):
        cases = sorted(p for p in (FAMILY / "cases").iterdir() if p.is_dir())
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            with self.subTest(case=case.name):
                meta = json.loads((case / "meta.json").read_text())
                mode = meta["mode"]
                self.assertIn(mode, ("t1", "t2"))
                self.assertTrue((FAMILY / f"csl/layout_{mode}.csl").is_file())
                self.assertTrue((FAMILY / f"csl/pe_{mode}.csl").is_file())
                p = meta["params"]
                self.assertEqual((p["H"], p["O"], p["T"], p["FW"]), (16, 7, 8, 90))
                self.assertEqual(meta["nodes"], 2708)
                self.assertEqual(meta["steps"], 50)
                self.assertEqual(appliance.sha(case / "inputs.npz"), meta["inputs_sha256"])
                self.assertEqual(appliance.sha(case / "reference.npz"), meta["reference_sha256"])
                nodes = np.load(case / "nodes.npy")
                self.assertEqual(nodes.shape, (p["C"] * p["R"], p["L"]))
                self.assertTrue(np.array_equal(np.sort(nodes[nodes >= 0]), np.arange(2708)))

    def test_compile_contract_and_verification(self):
        for case in sorted(p for p in (FAMILY / "cases").iterdir() if p.is_dir()):
            with self.subTest(case=case.name):
                flags, contract, sources = appliance.build_compile_contract(case, "job-operator")
                self.assertIn("--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1", flags)
                mode = contract["mode"]
                self.assertEqual(set(contract["sources"]), {f"layout_{mode}.csl", f"pe_{mode}.csl"})
                self.assertEqual(sources[0].name, f"layout_{mode}.csl")
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp)
                    image = out / "out.tar.gz"
                    image.write_bytes(b"fake-elf-archive")
                    record = dict(artifact="out.tar.gz", sha256=appliance.sha(image), contract=contract)
                    (out / "compile.json").write_text(json.dumps(record))
                    self.assertEqual(appliance.compiled_image(out, contract), image.resolve())
                    bad = dict(contract, namespace="other")
                    with self.assertRaises(ValueError):
                        appliance.compiled_image(out, bad)
