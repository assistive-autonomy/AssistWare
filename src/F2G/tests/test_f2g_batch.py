"""CPU-only tests for batching/decoding; never load weights or start CUDA."""

import importlib.util
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

source = Path(__file__).resolve().parents[1] / "f2g_batch.py"
spec = importlib.util.spec_from_file_location("f2g_batch", source)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

try:
    import torch
    from f2g_pose.estimator import PoseEstimator
except ImportError:
    torch = PoseEstimator = None


@unittest.skipIf(torch is None, "Run with the existing F2G virtual environment")
class BatchTests(unittest.TestCase):
    def make_estimator(self, *, output_dtype=None):
        events = []

        class Lock:
            def __enter__(self):
                events.append("locked")

            def __exit__(self, *args):
                events.append("released")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = SimpleNamespace(radio_encoder=Mock())
                self.inputs = None

            def forward(self, points, rgb, rows, columns, *, return_shape):
                self.inputs = (points, rgb, rows, columns)
                events.append("forward")
                if return_shape or not torch.is_inference_mode_enabled():
                    raise AssertionError("Expected pose-only inference mode.")
                labels = points[:, 0, 0]
                dtype = output_dtype or torch.float32
                rotation = torch.tensor([[1., 0, 0, 0, 1., 0]]).repeat(len(labels), 1)
                translation = torch.stack([labels, labels + 1, labels + 2], -1)
                size = torch.tensor([[.1, .2, .3]]).repeat(len(labels), 1)
                self.outputs = (None, None, rotation.to(dtype), translation.to(dtype), size.to(dtype))
                return self.outputs

        def preprocess(rgb, depth, K, mask, scale):
            label = float(mask[0, 0])
            return SimpleNamespace(points=np.full((4, 3), label, dtype=np.float32),
                                   rgb=np.full((3, 6, 6), label / 255, dtype=np.float32),
                                   rows=np.arange(4, dtype=np.int64),
                                   columns=np.arange(4, dtype=np.int64),
                                   center=np.array([label, 2 * label, 3 * label], dtype=np.float32) / 100)

        estimator = SimpleNamespace(device=torch.device("cpu"), model=Model(), lock=Lock(),
                                    preprocess=Mock(side_effect=preprocess))
        return estimator, events

    def inputs(self, count=3):
        return (np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.float32),
                np.eye(3, dtype=np.float32),
                [np.full((8, 8), index + 1, dtype=np.uint8) for index in range(count)])

    def test_one_model_call_preserves_input_dtypes_order_and_exact_fp32_decoding(self):
        estimator, events = self.make_estimator()
        rgb, depth, K, masks = self.inputs()
        predictions = batch.predict_batch(estimator, rgb, depth, K, masks, precision="fp32")
        self.assertEqual(events, ["locked", "forward", "released"])
        self.assertFalse(estimator.model.training)
        estimator.model.base_model.radio_encoder.eval.assert_called_once_with()
        self.assertEqual(estimator.preprocess.call_count, 3)
        for index, call in enumerate(estimator.preprocess.call_args_list):
            self.assertIs(call.args[0], rgb)
            self.assertIs(call.args[1], depth)
            self.assertIs(call.args[2], K)
            self.assertIs(call.args[3], masks[index])
            self.assertEqual(call.args[4], 1.)
        tensors = estimator.model.inputs
        self.assertEqual([item.dtype for item in tensors],
                         [torch.float32, torch.float32, torch.int64, torch.int64])
        self.assertEqual(tensors[0].shape, (3, 4, 3))
        for index, prediction in enumerate(predictions):
            center = np.array([1, 2, 3], dtype=np.float32) * (index + 1) / 100
            sliced = tuple(None if value is None else value[index:index + 1]
                           for value in estimator.model.outputs)
            original = PoseEstimator.decode(sliced, center)
            for key in ("T_cam_obj", "rotation", "translation_m", "size_m", "observed_center_m"):
                np.testing.assert_array_equal(prediction[key], original[key])

    def test_bf16_outputs_are_decoded_in_fp32_for_every_object(self):
        estimator, _ = self.make_estimator(output_dtype=torch.bfloat16)
        predictions = batch.predict_batch(estimator, *self.inputs(), precision="bf16")
        self.assertEqual(len(predictions), 3)
        for index, prediction in enumerate(predictions):
            for key in ("T_cam_obj", "rotation", "translation_m", "size_m"):
                self.assertEqual(prediction[key].dtype, np.float32)
                self.assertTrue(np.isfinite(prediction[key]).all())
            np.testing.assert_allclose(prediction["rotation"].T @ prediction["rotation"], np.eye(3))
            np.testing.assert_allclose(prediction["translation_m"],
                                       np.array([index + 1, index + 2, index + 3])
                                       + np.array([1, 2, 3]) * (index + 1) / 100, rtol=1e-6)

    def test_invalid_precision_or_batch_count_never_runs_preprocessing(self):
        estimator, events = self.make_estimator()
        for precision, count in (("unknown", 3), ("bf16", 0), ("fp32", 4)):
            with self.subTest(precision=precision, count=count), self.assertRaises(ValueError):
                batch.predict_batch(estimator, *self.inputs(count), precision=precision)
        estimator.preprocess.assert_not_called()
        self.assertEqual(events, [])

    def test_radio_only_autocast_returns_fp32_features_and_restores_method_after_error(self):
        class Radio(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward_intermediates(self, value):
                if not torch.is_autocast_enabled("cpu"):
                    raise AssertionError("RADIO should run inside autocast.")
                feature = self.linear(value)
                if feature.dtype != torch.bfloat16:
                    raise AssertionError("RADIO did not use BF16.")
                return namedtuple("RadioOutput", "summary features")(None, [feature])

        radio = Radio()
        self.assertNotIn("forward_intermediates", radio.__dict__)
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            with torch.inference_mode(), batch._radio_autocast(radio, "cpu", torch.bfloat16):
                summary, features = radio.forward_intermediates(torch.ones((2, 4)))
                self.assertIsNone(summary)
                self.assertEqual(features[0].dtype, torch.float32)
                self.assertFalse(torch.is_autocast_enabled("cpu"))
                raise RuntimeError("test exception")
        self.assertNotIn("forward_intermediates", radio.__dict__)
        self.assertIs(radio.forward_intermediates.__func__, Radio.forward_intermediates)

    def test_parallel_preprocessing_keeps_object_order(self):
        estimator, events = self.make_estimator()
        predictions = batch.predict_batch(estimator, *self.inputs(), precision="fp32", preprocess_workers=3)
        self.assertEqual(events, ["locked", "forward", "released"])
        np.testing.assert_allclose([item["observed_center_m"][0] for item in predictions], [.01, .02, .03])

    def test_nonfinite_predictions_are_rejected(self):
        outputs = (None, None, torch.tensor([[1., 0, 0, 0, 1., 0]]),
                   torch.tensor([[0., float("nan"), 1.]]), torch.ones((1, 3)))
        with self.assertRaisesRegex(RuntimeError, "invalid batched"):
            batch.decode_batch(outputs, np.zeros((1, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
