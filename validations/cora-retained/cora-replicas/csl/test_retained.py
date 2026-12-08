import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from batch_timing import window_metrics
from retained_appliance import compiled_image, verify_return
from retained import check_frames, reference, sha


class RetainedOutputTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(x=np.array([[1, 2], [3, 4]], np.float32),
                         src=np.arange(2), dst=np.arange(2), coeff=np.ones(2, np.float32),
                         w0=np.eye(2, dtype=np.float32), w1=np.eye(2, dtype=np.float32))
        self.frames = np.zeros((5, 3), "<u4")
        self.frames[-1, 0] = 0xffffffff
        for i in range(2):
            block = self.frames[i*2:i*2+2]
            block[:, 0] = i*4096 + np.arange(2)
            block[:, 1:] = reference(self.data, 2, i).astype("<f4").view("<u4")

    def check(self, frames):
        return check_frames(frames, self.data, 2, 2, 2e-5, 2e-4)

    def test_reordered(self):
        self.assertEqual(self.check(self.frames[[2, 4, 0, 3, 1]])["checked_logits"], 8)

    def test_duplicate_and_missing(self):
        self.frames[0] = self.frames[1]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check(self.frames)

    def test_previous_request_in_fresh_slot(self):
        self.frames[2:4, 1:] = self.frames[:2, 1:]
        with self.assertRaises(AssertionError):
            self.check(self.frames)


class PhysicalReturnContractTest(unittest.TestCase):
    def test_separate_compile_and_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            image = output/"artifact"
            image.write_bytes(b"compiled image")
            contract = dict(flags="depth=2", case_sha256="case", namespace="job-operator")
            record = dict(artifact=image.name, sha256=sha(image), contract=contract)
            (output/"compile.json").write_text(json.dumps(record))
            self.assertEqual(compiled_image(output, contract), image)
            with self.assertRaisesRegex(ValueError, "requested case"):
                compiled_image(output, dict(contract, flags="depth=4"))
            image.write_bytes(b"different image")
            with self.assertRaisesRegex(ValueError, "requested case"):
                compiled_image(output, contract)

    def test_one_clock_wrap_and_unknown_frequency(self):
        wrapped = window_metrics([65534, 65535, 65535, 3, 0, 0], 2)
        self.assertEqual(wrapped["cycles"], 5)
        self.assertNotIn("requests_per_second", wrapped)
        with self.assertRaisesRegex(ValueError, "invalid device window"):
            window_metrics([4, 0, 0, 3, 0, 0], 2)

    def test_valid_induced_capture_cannot_qualify_for_full_cora(self):
        expected = dict(backend="Tungsten hardware", worker_sha256="worker", build_sha256="build",
                        replicas=2, depth=3, nodes=2708, classes=7, frames_per_region=9216)
        returned = dict(expected, nodes=256, frames_per_region=768, device_window={})
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory)
            (capture/"window.json").write_text(json.dumps(returned))
            with self.assertRaisesRegex(ValueError, "nodes"):
                verify_return(capture, expected, None)
