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
            # The first trigger predates the seed-7 and retained-payload adapter.
            pin = ('3763bcda5560040d269a39d6190cfd5340f7c4f5bd495ec7d4922692de3f97d9'
                   if name == 'prod0' else launch.release(spec))
            for step in steps:
                self.assertEqual(step['script'], 'validations/graphsage-placement/launch.py')
                self.assertEqual(step['args'][:4], [step['name'], name, '--release', pin])
            self.assertEqual(steps[1]['args'][-2:], ['--build','{output}/compile/build.json'])
