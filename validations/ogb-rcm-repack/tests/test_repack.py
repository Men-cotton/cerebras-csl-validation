"""Verify the frozen scheduler and all four source upload paths without a device."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]


class RepackTests(unittest.TestCase):
    def test_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan.json"
            subprocess.run([sys.executable, "-B", str(HERE / "planner.py"), str(out)], check=True)
            self.assertEqual(out.read_bytes(), (HERE / "plan.json").read_bytes())

    def test_mock_and_replay(self):
        subprocess.run([sys.executable, "-B", str(HERE / "tests/mock_session.py")], check=True)
