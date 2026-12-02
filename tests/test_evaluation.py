"""Regression checks for benchmark decoding and metric conventions."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from evaluate_stereo import BENCHMARKS, Metrics, StereoPair, discover_pairs, load_pair, read_pfm


class EvaluationTests(unittest.TestCase):
    def test_pfm_byte_order_and_vertical_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disp.pfm"
            for endian, scale in (("<", "-1"), (">", "1")):
                path.write_bytes(f"Pf\n# disparity\n2 2\n{scale}\n".encode()
                                 + np.array([3, 4, 1, 2], dtype=endian + "f4").tobytes())
                np.testing.assert_array_equal(read_pfm(path), [[1, 2], [3, 4]])
            path.write_bytes(b"Pf\n2 2\n-1\n" + np.zeros(3, dtype="<f4").tobytes())
            with self.assertRaises(ValueError):
                read_pfm(path)

    def test_pfm_validity_and_nonoccluded_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.fromarray(np.zeros((2, 4), dtype=np.uint8)).save(root / "im0.png")
            Image.fromarray(np.zeros((2, 4), dtype=np.uint8)).save(root / "im1.png")
            gt = np.array([[0, 1, np.inf, 1000], [999, -1, np.nan, 1.5]], dtype=np.float32)
            (root / "disp0GT.pfm").write_bytes(b"Pf\n4 2\n-1\n" + gt[::-1].tobytes())
            mask = np.array([[255, 255, 255, 255], [128, 255, 255, 255]], dtype=np.uint8)
            Image.fromarray(mask).save(root / "mask0nocc.png")
            pair = StereoPair("scene", root / "im0.png", root / "im1.png",
                              root / "disp0GT.pfm", root / "mask0nocc.png")
            left, right, truth = load_pair(pair, "eth3d", "both")
            self.assertEqual(left.shape, (1, 3, 2, 4))
            torch.testing.assert_close(left, right)
            self.assertEqual(int(truth["all"][1].sum()), 3)
            self.assertEqual(int(truth["noc"][1].sum()), 2)
            self.assertTrue(torch.isfinite(truth["all"][0]).all())

    def test_kitti_uint16_pixel_units_and_file_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("colored_0", "colored_1", "disp_occ", "disp_noc"):
                (root / "kitti12/training" / folder).mkdir(parents=True)
            base = root / "kitti12/training"
            for folder in ("colored_0", "colored_1"):
                Image.new("RGB", (2, 2)).save(base / folder / "000000_10.png")
            raw = np.array([[0, 256], [12800, 65535]], dtype=np.uint16)
            Image.fromarray(raw).save(base / "disp_occ/000000_10.png")
            Image.fromarray(np.array([[0, 256], [0, 65535]], dtype=np.uint16)).save(
                base / "disp_noc/000000_10.png")
            with self.assertRaisesRegex(ValueError, "expected 194"):
                discover_pairs(root, "kitti2012")
            with patch.dict(BENCHMARKS, {"kitti2012": (1, "d1", 3.0)}):
                pairs = discover_pairs(root, "kitti2012", "both")
                _, _, truth = load_pair(pairs[0], "kitti2012", "both")
                np.testing.assert_array_equal(truth["all"][0].numpy(), raw / 256.0)
                self.assertEqual(int(truth["all"][1].sum()), 3)
                self.assertEqual(int(truth["noc"][1].sum()), 2)
                (base / "colored_1/000000_10.png").rename(base / "colored_1/000001_10.png")
                with self.assertRaises(FileNotFoundError):
                    discover_pairs(root, "kitti2012")

    def test_image_mean_and_pixel_weighted_metrics(self):
        metric = Metrics(3.0)
        metric.update("one", torch.tensor([[24.]]), torch.tensor([[20.]]), torch.ones(1, 1).bool())
        metric.update("nine", torch.full((3, 3), 20.), torch.full((3, 3), 20.), torch.ones(3, 3).bool())
        result = metric.summary()
        self.assertEqual(result["epe"], 2.0)
        self.assertEqual(result["bad3"], 50.0)
        self.assertEqual(result["d1"], 10.0)

    def test_strict_thresholds_and_d1_conjunction(self):
        metric = Metrics(3.0)
        # Exactly 3 px and exactly 5% are not D1 outliers.
        metric.update("boundary", torch.tensor([[23., 105., 106.]]),
                      torch.tensor([[20., 100., 100.]]), torch.ones(1, 3).bool())
        self.assertEqual(metric.records[0]["d1_pixels"], 1)
        for threshold in (1., 2.):
            metric = Metrics(threshold)
            metric.update("bad", torch.tensor([[20 + threshold, 20 + threshold + 0.01]]),
                          torch.full((1, 2), 20.), torch.ones(1, 2).bool())
            self.assertEqual(metric.summary()[f"bad{threshold:g}"], 50.0)

    def test_invalid_predictions_and_empty_masks_fail(self):
        metric = Metrics(1.0)
        with self.assertRaises(FloatingPointError):
            metric.update("bad", torch.tensor([[float("nan")]]), torch.ones(1, 1), torch.ones(1, 1).bool())
        with self.assertRaises(ValueError):
            metric.update("empty", torch.ones(1, 1), torch.ones(1, 1), torch.zeros(1, 1).bool())


if __name__ == "__main__":
    unittest.main()
