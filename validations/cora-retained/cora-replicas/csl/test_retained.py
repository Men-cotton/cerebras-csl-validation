import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from batch_timing import window_metrics
from retained_appliance import compiled_image, verify_return
from retained import check_frames, reference, sha
from request_range import validate_request_base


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

    def test_nonzero_range_requires_global_keys_and_global_feature_gains(self):
        # Feature 4 must double for requests 16 and 17, independently of bit 0.
        data = dict(self.data, x=np.pad(self.data["x"], ((0, 0), (0, 3))),
                    w0=np.zeros((5, 2), dtype=np.float32))
        data["x"][:, 4] = [2, 3]
        data["w0"][[0, 4], :] = np.eye(2, dtype=np.float32)
        frames = self.frames.copy()
        for i in range(2):
            block = frames[i*2:i*2+2]
            block[:, 0] = ((16+i) << 12) + np.arange(2)
            block[:, 1:] = reference(data, 2, 16+i).astype("<f4").view("<u4")
        np.testing.assert_array_equal(frames[:2, 2].view("<f4"), [4., 6.])
        self.assertEqual(check_frames(frames, data, 2, 2, 2e-5, 2e-4, request_base=16)["verified_rows"], 4)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            check_frames(frames, data, 2, 2, 2e-5, 2e-4, request_base=0)
        frames[:2, 1:] = reference(data, 2, 0).astype("<f4").view("<u4")
        with self.assertRaises(AssertionError):
            check_frames(frames, data, 2, 2, 2e-5, 2e-4, request_base=16)


class PhysicalReturnContractTest(unittest.TestCase):
    def test_supported_bases(self):
        build = dict(request_bases=[0, 16, 32, 48], replicas=8, retained_depth=2)
        for base in build["request_bases"]:
            validate_request_base(build, base)
        for base in (None, False, -16, 1, 64):
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, "request base"):
                validate_request_base(build, base)
        with self.assertRaisesRegex(ValueError, "request base"):
            validate_request_base({}, 16)
        with self.assertRaisesRegex(ValueError, "split image"):
            validate_request_base(dict(build, replicas=32), 16)

    def test_submitted_base_binds_return(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory)
            for record in ({}, {"request_base": 0}):
                (capture/"window.json").write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "request_base"):
                    verify_return(capture, {"request_base": 16}, None)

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
