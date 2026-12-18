"""Check the scale releases and compile-to-run binding without the SDK."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_cases import HERE

sys.path.insert(0, str(HERE))
try:
    import scale_launch as scale
finally:
    sys.path.pop(0)


class TestScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {name: scale.case(name) for name in scale.launch.load(scale.CASES)}

    def test_staged_inputs(self):
        self.assertTrue(self.cases)
        for name, (spec, src, files) in self.cases.items():
            with self.subTest(case=name):
                staged = {p.name for p in files}
                self.assertEqual(len(staged), len(files))
                self.assertEqual(set(spec["files"]), staged | {"launch.py", "scale_launch.py"}
                                 | {p.name for p in src.iterdir()})
                self.assertIn(spec["worker"][0], staged)
                if spec["family"] == "arxiv":
                    self.assertEqual(files[-1], scale.ARXIV / "case.json")
                    self.assertEqual(len([p for p in files if p.name.startswith("x-")]), 15)
                    self.assertIn(f"spatial{spec['worker'][2]}.npz", staged)
                else:
                    self.assertEqual(files[-1], scale.launch.CORA)
                    self.assertTrue({"seed7.npz", "grids.npz", "run.py", "plan.py"} <= staged)

    def test_build_binding(self):
        name = next(iter(self.cases))
        spec = self.cases[name][0]
        pin = scale.launch.release(spec)
        with tempfile.TemporaryDirectory() as tmp:
            build, archive = Path(tmp) / "build.json", Path(tmp) / "image"
            archive.write_bytes(b"first")
            args = ["scale_launch.py", "run", name, "--release", pin, "--out",
                    str(Path(tmp) / "run"), "--build", str(build)]
            with patch.object(sys, "argv", args), patch.object(scale.launch, "run_one") as run:
                for key in ("launch.py", "scale_launch.py", "layout.csl", spec["worker"][0]):
                    changed = dict(spec, files={**spec["files"], key: "0" * 64})
                    self.assertNotEqual(pin, scale.launch.release(changed))
                    scale.launch.save(build, dict(spec=changed, artifact=archive.name,
                                                   sha256=scale.launch.sha(archive)))
                    with self.assertRaisesRegex(ValueError, "compile to run binding"):
                        scale.main()
                scale.launch.save(build, dict(spec=spec, artifact=archive.name,
                                               sha256=scale.launch.sha(archive)))
                archive.write_bytes(b"second")
                with self.assertRaisesRegex(ValueError, "compile to run binding"):
                    scale.main()
                run.assert_not_called()
                archive.write_bytes(b"first")
                scale.main()
                run.assert_called_once_with((Path(tmp) / "run").resolve(), spec,
                                            self.cases[name][2], archive.resolve())

    def test_invocations(self):
        for path in (HERE.parents[1] / "requests/graphsage-placement/scale").glob("*.json"):
            request = scale.launch.load(path)
            self.assertEqual(request["id"], path.stem)
            compile_step, run_step = request["steps"]
            name = compile_step["args"][1]
            pin = scale.launch.release(self.cases[name][0])
            for action, step in (("compile", compile_step), ("run", run_step)):
                self.assertEqual(step["script"], "validations/graphsage-placement/scale_launch.py")
                self.assertEqual(step["kind"], "appliance")
                args = [action, name, "--release", pin, "--out", "{output}/" + action]
                if action == "run":
                    args += ["--build", "{output}/compile/build.json"]
                self.assertEqual(step["args"], args)
