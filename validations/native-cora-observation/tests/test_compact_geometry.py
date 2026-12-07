"""Verify new case identities through the same package materialization used on the appliance."""
from pathlib import Path
import unittest
from unittest.mock import patch

import compact_geometry
import hardware_entry


class CompactGeometryTests(unittest.TestCase):
    def test_unpacked_inputs_and_frozen_worker(self):
        def check(entry, run_name):
            root = Path(entry).parent
            self.assertEqual(run_name, "__main__")
            self.assertTrue((root / "package.tar.gz").is_file())
            for name, rows, tile in (("c8-r32-t16", 32, 16), ("c8-r16-t4", 16, 4)):
                identity = hardware_entry.identity(root, name, 0)
                p = identity["params"]
                self.assertEqual((p["C"], p["R"], p["T"], p["PROFILE"]), (8, rows, tile, 0))
                self.assertEqual((identity["warmup"], identity["repeats"]), (1, 5))
                self.assertEqual(hardware_entry.read(root / "cases" / name / "case.json")["nodes"], 2708)

        with patch.object(compact_geometry.runpy, "run_path", side_effect=check) as dispatch:
            compact_geometry.main()
        dispatch.assert_called_once()
