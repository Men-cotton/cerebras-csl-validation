"""Offline verification of cora-fp16-gcn cases, CSL sources, and appliance contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

FAMILY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FAMILY))
import appliance


class CoraFp16GcnTest(unittest.TestCase):
    def test_cases_and_digests(self):
        expected = {
            "c8r16": (8, 16),
            "c16r16": (16, 16),
            "c16r32": (16, 32),
            "c16r64": (16, 64),
        }
        self.assertTrue((FAMILY / "csl/layout.csl").is_file())
        self.assertTrue((FAMILY / "csl/pe.csl").is_file())
        for name, (c, r) in expected.items():
            with self.subTest(case=name):
                case = FAMILY / "cases" / name
                meta = json.loads((case / "meta.json").read_text())
                p = meta["params"]
                self.assertEqual((p["C"], p["R"], p["H"], p["O"]), (c, r, 16, 8))
                self.assertEqual(meta["nodes"], 2708)
                self.assertEqual(appliance.sha(case / "inputs.npz"), meta["inputs_sha256"])
                self.assertEqual(appliance.sha(case / "reference.npz"), meta["reference_sha256"])
                nodes = np.load(case / "nodes.npy")
                self.assertEqual(nodes.shape, (c * r, p["L"]))
                self.assertTrue(np.array_equal(np.sort(nodes[nodes >= 0]), np.arange(2708)))

    def test_compile_contract_and_verification(self):
        case = FAMILY / "cases/c16r16"
        flags, contract = appliance.build_compile_contract(case, "job-operator")
        self.assertIn("--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1", flags)
        self.assertEqual(set(contract["sources"]), {"layout.csl", "pe.csl"})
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
