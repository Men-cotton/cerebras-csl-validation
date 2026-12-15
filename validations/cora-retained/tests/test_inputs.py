"""Check the actual inputs and submission contract for every physical geometry."""
import json
from pathlib import Path
import sys
import unittest

family = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(family/'cora-replicas/csl'))
from retained import CORA_SHA256, sha
from retained_appliance import expected_capture


class SubmittedCases(unittest.TestCase):
    def test_inputs_and_shapes(self):
        self.assertEqual(sha(family/'tensors.npz'), CORA_SHA256)
        geometries = [('csl', 1, 4)]
        geometries += [(backend, n, 2) for n in (2, 8, 32) for backend in ('csl', 'tungsten')]
        for backend, n, depth in geometries:
            with self.subTest(backend=backend, replicas=n, depth=depth):
                case = family/'cases'/f'{backend}-r{n}-d{depth}'
                contract = expected_capture(backend, case, depth)
                self.assertEqual((contract['replicas'], contract['depth'], contract['nodes'], contract['classes']),
                                 (n, depth, 2708, 7))
                if backend == 'tungsten':
                    build = json.loads((case/'build.json').read_text())
                    verified = json.loads((case/'verified-image.json').read_text())
                    self.assertEqual(verified['hardware_elf_sha256'], build['roles']['hardware']['elf_sha256'])
                    self.assertEqual(verified['active_packet_headers_per_replica'], [8588]*n)
                    self.assertEqual(verified['verified_segments'], 17*n)

    def test_split_image_and_original_request_coverage(self):
        case = family/'cases/tungsten-r8-d2-split'
        original = json.loads((family/'cases/tungsten-r32-d2/build.json').read_text())
        build = json.loads((case/'build.json').read_text())
        verified = json.loads((case/'verified-image.json').read_text())
        self.assertEqual(build['replicas'], 8)
        self.assertEqual(build['retained_depth'], 2)
        for key in ('input_sha256', 'checkpoint_sha256', 'vertex_map_sha256'):
            self.assertEqual(build[key], original[key])
        self.assertEqual(verified['hardware_elf_sha256'], build['roles']['hardware']['elf_sha256'])
        self.assertEqual(verified['active_packet_headers_per_replica'], [8588]*8)
        self.assertEqual(verified['verified_segments'], 17*8)
        ids = []
        for base in build['request_bases']:
            contract = expected_capture('tungsten', case, None, base)
            self.assertEqual(contract['request_base'], base)
            count = contract['replicas'] * contract['depth']
            ids.extend(range(base, base+count))
        self.assertEqual(ids, list(range(original['replicas'] * original['retained_depth'])))
