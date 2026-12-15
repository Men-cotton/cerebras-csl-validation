"""Offline fixture, plan, and compile binding checks only."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
loader = importlib.util.spec_from_file_location('placement_launcher', HERE/'launch.py')
launch = importlib.util.module_from_spec(loader)
loader.loader.exec_module(launch)


class TestCases(unittest.TestCase):
    def test_binding(self):
        for name in launch.load(HERE/'cases.json'):
            spec, src, files = launch.case(name)
            self.assertEqual(len(files), len(set(f.name for f in files)))
            self.assertTrue((src/'layout.csl').is_file())
            self.assertEqual(len(launch.release(spec)), 64)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'build.json'
                blob = Path(tmp)/'archive'
                blob.write_bytes(b'first')
                launch.save(path, dict(artifact=blob.name, sha256=launch.sha(blob), spec=spec))
                self.assertEqual(launch.verify(path,spec), blob)
                blob.write_bytes(b'other')
                with self.assertRaises(ValueError):
                    launch.verify(path,spec)

    def test_plans(self):
        for name, record in launch.load(HERE/'cases.json').items():
            spec, src, files = launch.case(name)
            with tempfile.TemporaryDirectory() as tmp:
                if record['family'] == 'products':
                    code = ('from interval import host,load; import sys; '
                            'assert host(load(sys.argv[1]))["feature_words"]==71680')
                    args = ['-c',code,str(launch.WINDOW)]
                elif record['family'] == 'cut':
                    args = ['plan.py',str(launch.CORA),'--pes',name[1:],'--output',tmp]
                else:
                    args = ['localize.py',str(HERE.parents[1]),tmp,record['worker'][2]]
                subprocess.run([sys.executable,'-B',*args],cwd=src.parent,check=True,timeout=120)
                if record['family'] != 'products':
                    self.assertEqual((Path(tmp)/'params').read_text(),record['params'].split(',PIPE:')[0])

    def test_staged_local_inputs(self):
        for name in ('a', 'b'):
            spec, _, files = launch.case(name)
            with tempfile.TemporaryDirectory() as path:
                out = Path(path)
                staged = launch.payload(spec, files, out, True)
                self.assertEqual(staged, launch.payload(spec, files, out, False))
                self.assertTrue(all(p.is_file() for p in staged))
                self.assertEqual(staged[-1].name, 'inputs.npz')
                self.assertEqual(staged[-2].name, 'refs.npz')
                (out/'placement/params').write_text('other')
                with self.assertRaises(ValueError):
                    launch.payload(spec, files, out, False)
