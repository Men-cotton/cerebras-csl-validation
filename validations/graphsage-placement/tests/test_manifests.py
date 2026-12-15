"""Check the release of each invocation at this revision without invoking the SDK."""
import json
import unittest
from test_cases import HERE, launch


class TestManifests(unittest.TestCase):
    def test_releases(self):
        for path in (HERE.parents[1]/'requests/graphsage-placement').glob('*.json'):
            request = json.loads(path.read_text())
            self.assertEqual(request['id'], path.stem)
            steps = request['steps']
            self.assertEqual([s['name'] for s in steps], ['compile', 'run'])
            name = steps[0]['args'][1]
            spec = launch.case(name)[0]
            for step in steps:
                self.assertEqual(step['script'], 'validations/graphsage-placement/launch.py')
                self.assertEqual(step['args'][:4], [step['name'], name, '--release', launch.release(spec)])
            self.assertEqual(steps[1]['args'][-2:], ['--build','{output}/compile/build.json'])
