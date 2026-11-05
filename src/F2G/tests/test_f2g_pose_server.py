"""Offline request-contract checks; importing the server never loads the model."""

import importlib.util
import io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np


source = Path(__file__).resolve().parents[1] / "f2g_pose_server.py"
spec = importlib.util.spec_from_file_location("f2g_pose_server_parser_tests", source)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class PayloadTests(unittest.TestCase):
    def arrays(self, *, batch=False):
        shape = (20, 24)
        masks = np.zeros((3, *shape), dtype=np.uint8)
        masks[0, 2:10, 2:10] = 1
        masks[1, 3:11, 10:18] = 1
        masks[2, 10:18, 6:14] = 1
        return {
            "rgb": np.full((*shape, 3), 90, dtype=np.uint8),
            "depth": np.full(shape, .8, dtype=np.float32),
            "masks" if batch else "mask": masks if batch else masks[0],
            "K": np.array([[24, 0, 12], [0, 24, 10], [0, 0, 1]], dtype=np.float32),
            "frame_id": np.array(37, dtype=np.int64),
        }

    @staticmethod
    def encode(arrays, *, compressed=False):
        buffer = io.BytesIO()
        (np.savez_compressed if compressed else np.savez)(buffer, **arrays)
        return buffer.getvalue()

    def test_existing_single_object_contract_is_unchanged(self):
        arrays = self.arrays()
        parsed = server.parse_payload(self.encode(arrays))
        self.assertEqual(set(parsed), set(arrays))
        self.assertEqual(parsed["frame_id"], 37)
        self.assertEqual(parsed["mask"].dtype, np.bool_)
        for key in ("rgb", "depth", "K", "mask"):
            np.testing.assert_array_equal(parsed[key], arrays[key])
            self.assertTrue(parsed[key].flags.c_contiguous)

    def test_batch_uses_three_separate_masks_and_one_shared_rgbd(self):
        arrays = self.arrays(batch=True)
        parsed = server.parse_payload(self.encode(arrays), batch=True)
        self.assertEqual(set(parsed), {"rgb", "depth", "masks", "K", "frame_id"})
        self.assertEqual(parsed["masks"].shape, (3, 20, 24))
        self.assertEqual(parsed["rgb"].shape, (20, 24, 3))
        self.assertEqual(parsed["depth"].shape, (20, 24))
        self.assertEqual(parsed["masks"].dtype, np.bool_)
        self.assertEqual(parsed["frame_id"], 37)
        for key in ("rgb", "depth", "K", "masks"):
            np.testing.assert_array_equal(parsed[key], arrays[key])
            self.assertTrue(parsed[key].flags.c_contiguous)

    def test_one_or_two_masks_are_valid_batches(self):
        for count in (1, 2):
            with self.subTest(count=count):
                arrays = self.arrays(batch=True)
                arrays["masks"] = arrays["masks"][:count]
                parsed = server.parse_payload(self.encode(arrays), batch=True)
                self.assertEqual(parsed["masks"].shape[0], count)

    def test_frame_id_is_optional_for_both_contracts(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                arrays = self.arrays(batch=batch)
                del arrays["frame_id"]
                self.assertIsNone(server.parse_payload(self.encode(arrays), batch=batch)["frame_id"])

    def test_bool_and_255_masks_are_normalized_without_merging_objects(self):
        for dtype in (np.bool_, np.uint8):
            with self.subTest(dtype=dtype):
                arrays = self.arrays(batch=True)
                arrays["masks"] = (arrays["masks"] * 255).astype(dtype)
                parsed = server.parse_payload(self.encode(arrays), batch=True)
                np.testing.assert_array_equal(parsed["masks"], self.arrays(batch=True)["masks"] > 0)

    def test_every_mask_individually_requires_50_valid_depth_pixels(self):
        for index in range(3):
            with self.subTest(index=index):
                arrays = self.arrays(batch=True)
                positions = np.flatnonzero(arrays["masks"][index])
                arrays["masks"][index].flat[positions[49:]] = 0
                with self.assertRaisesRegex(server.PayloadError, "50 valid"):
                    server.parse_payload(self.encode(arrays), batch=True)

    def test_exactly_50_valid_pixels_per_mask_is_accepted(self):
        arrays = self.arrays(batch=True)
        for mask in arrays["masks"]:
            positions = np.flatnonzero(mask)
            mask.flat[positions[50:]] = 0
        parsed = server.parse_payload(self.encode(arrays), batch=True)
        np.testing.assert_array_equal(parsed["masks"].sum(axis=(1, 2)), [50, 50, 50])

    def test_invalid_depth_does_not_count_as_foreground_support(self):
        for depth_value in (0, -1, np.nan, np.inf, 1001):
            with self.subTest(depth_value=depth_value):
                arrays = self.arrays(batch=True)
                positions = np.flatnonzero(arrays["masks"][1])
                arrays["depth"].flat[positions[49:]] = depth_value
                with self.assertRaisesRegex(server.PayloadError, "50 valid"):
                    server.parse_payload(self.encode(arrays), batch=True)

    def test_zero_or_more_than_three_masks_are_rejected(self):
        for count in (0, 4):
            with self.subTest(count=count):
                arrays = self.arrays(batch=True)
                arrays["masks"] = np.ones((count, 20, 24), dtype=np.uint8)
                with self.assertRaises(server.PayloadError):
                    server.parse_payload(self.encode(arrays), batch=True)

    def test_mask_rank_and_alignment_must_match_the_contract(self):
        invalid = ((False, np.ones((1, 20, 24), dtype=np.uint8)),
                   (True, np.ones((20, 24), dtype=np.uint8)),
                   (True, np.ones((3, 20, 23), dtype=np.uint8)))
        for batch, mask in invalid:
            with self.subTest(batch=batch, shape=mask.shape):
                arrays = self.arrays(batch=batch)
                arrays["masks" if batch else "mask"] = mask
                with self.assertRaises(server.PayloadError):
                    server.parse_payload(self.encode(arrays), batch=batch)

    def test_shared_rgb_and_depth_dimensions_must_align(self):
        for key, value in (("rgb", np.ones((19, 24, 3), dtype=np.uint8)),
                           ("depth", np.ones((20, 23), dtype=np.float32))):
            with self.subTest(key=key):
                arrays = self.arrays(batch=True)
                arrays[key] = value
                with self.assertRaisesRegex(server.PayloadError, "aligned"):
                    server.parse_payload(self.encode(arrays), batch=True)

    def test_missing_extra_and_wrong_endpoint_keys_are_rejected(self):
        for case in ("missing", "extra", "both", "single_to_batch", "batch_to_single"):
            with self.subTest(case=case):
                arrays = self.arrays(batch=case != "single_to_batch")
                if case == "missing":
                    del arrays["K"]
                elif case == "extra":
                    arrays["target_pose"] = np.eye(4)
                elif case == "both":
                    arrays["mask"] = arrays["masks"][0]
                with self.assertRaises(server.PayloadError):
                    server.parse_payload(self.encode(arrays), batch=case != "batch_to_single")

    def test_nonbinary_masks_are_rejected(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                arrays = self.arrays(batch=batch)
                arrays["masks" if batch else "mask"].flat[0] = 2
                with self.assertRaisesRegex(server.PayloadError, "0/1"):
                    server.parse_payload(self.encode(arrays), batch=batch)

    def test_compressed_npz_is_rejected(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                with self.assertRaisesRegex(server.PayloadError, "uncompressed"):
                    server.parse_payload(self.encode(self.arrays(batch=batch), compressed=True), batch=batch)

    def test_object_dtype_is_rejected_before_loading_pickle(self):
        arrays = self.arrays(batch=True)
        arrays["masks"] = np.full((3, 20, 24), {"unsafe": "object"}, dtype=object)
        with self.assertRaisesRegex(server.PayloadError, "Object arrays"):
            server.parse_payload(self.encode(arrays), batch=True)

    def test_float_masks_and_non_float32_depth_are_rejected(self):
        for key, dtype in (("masks", np.float32), ("depth", np.float64)):
            with self.subTest(key=key):
                arrays = self.arrays(batch=True)
                arrays[key] = arrays[key].astype(dtype)
                with self.assertRaises(server.PayloadError):
                    server.parse_payload(self.encode(arrays), batch=True)


class WorkerReuseTests(unittest.TestCase):
    def test_warmup_and_request_reuse_one_persistent_noncaller_worker(self):
        arrays = PayloadTests().arrays(batch=True)
        estimator, expected = object(), object()
        worker_threads, caller_threads = [], []
        fake_batch = ModuleType("f2g_batch")

        def predict_batch(actual_estimator, rgb, depth, K, masks, **options):
            self.assertIs(actual_estimator, estimator)
            for key, actual in (("rgb", rgb), ("depth", depth), ("K", K), ("masks", masks)):
                self.assertIs(actual, arrays[key])
            self.assertEqual(options, {"precision": "radio_fp16", "preprocess_workers": 3})
            worker_threads.append(threading.current_thread())
            return expected

        fake_batch.predict_batch = Mock(side_effect=predict_batch)
        instance = server.PoseHTTPServer(0, estimator, "cuda:0", Path("unused-checkpoint.pt"))

        def call_predict():
            caller_threads.append(threading.current_thread())
            return instance.predict(arrays["rgb"], arrays["depth"], arrays["K"], arrays["masks"])

        try:
            with patch.dict("sys.modules", {"f2g_batch": fake_batch}):
                self.assertIs(call_predict(), expected)  # Startup warmup uses this API too.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mock-http") as requests:
                    self.assertIs(requests.submit(call_predict).result(), expected)
            self.assertEqual(fake_batch.predict_batch.call_count, 2)
            self.assertIs(worker_threads[0], worker_threads[1])
            self.assertTrue(worker_threads[0].name.startswith("f2g-gpu"))
            for caller in caller_threads:
                self.assertIsNot(worker_threads[0], caller)
        finally:
            instance.server_close()
        self.assertFalse(worker_threads[0].is_alive())


if __name__ == "__main__":
    unittest.main()
