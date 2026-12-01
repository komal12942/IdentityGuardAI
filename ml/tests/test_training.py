from __future__ import annotations

import json
import unittest

import numpy as np
import torch
from PIL import Image

from identityguard_ml.training import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    average_precision_score,
    letterbox_image,
    preprocessing_spec,
    preprocess_image,
    roc_auc_score,
    select_threshold,
)


class LetterboxTests(unittest.TestCase):
    def test_landscape_aspect_ratio_and_padding(self):
        image = Image.new("RGB", (200, 100), (255, 0, 0))
        canvas, meta = letterbox_image(image, (224, 224))
        self.assertEqual(canvas.size, (224, 224))
        self.assertEqual(meta["resized_size"], [224, 112])
        self.assertEqual(meta["offset"], [0, 56])
        self.assertEqual(canvas.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(canvas.getpixel((112, 112)), (255, 0, 0))

    def test_portrait_aspect_ratio_and_padding(self):
        image = Image.new("RGB", (100, 200), (0, 255, 0))
        canvas, meta = letterbox_image(image, (224, 224))
        self.assertEqual(meta["resized_size"], [112, 224])
        self.assertEqual(meta["offset"], [56, 0])
        self.assertEqual(canvas.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(canvas.getpixel((112, 112)), (0, 255, 0))

    def test_never_exceeds_target_for_odd_sizes(self):
        image = Image.new("RGB", (1001, 667), (10, 20, 30))
        canvas, meta = letterbox_image(image, (224, 224))
        self.assertLessEqual(meta["resized_size"][0], 224)
        self.assertLessEqual(meta["resized_size"][1], 224)
        self.assertEqual(canvas.size, (224, 224))


class PreprocessTests(unittest.TestCase):
    def test_shape_range_and_padding_values(self):
        image = Image.new("RGB", (200, 100), (255, 0, 0))
        tensor = preprocess_image(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        expected_padding = (torch.zeros(3, 1, 1) - mean) / std
        expected_red = (torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1) - mean) / std

        torch.testing.assert_close(tensor[:, 0, 0], expected_padding[:, 0, 0])
        torch.testing.assert_close(tensor[:, 112, 112], expected_red[:, 0, 0])

    def test_spec_is_json_serialisable_and_complete(self):
        spec = preprocessing_spec()
        encoded = json.dumps(spec)
        self.assertIn("letterbox", json.dumps(spec).lower())
        self.assertEqual(spec["input_size"], [224, 224])
        self.assertTrue(spec["aspect_ratio_preserved"])
        self.assertFalse(spec["center_crop"])
        self.assertEqual(spec["padding"]["color_rgb"], [0, 0, 0])
        self.assertGreater(len(encoded), 100)


class BackboneTests(unittest.TestCase):
    def test_frozen_backbone_produces_1280d_features(self):
        try:
            from identityguard_ml.training import (
                create_mobilenet_backbone,
                extract_backbone_features,
            )
        except Exception:  # pragma: no cover - import guard
            self.skipTest("torch/torchvision unavailable")

        try:
            model, weights_name = create_mobilenet_backbone(device="cpu")
        except RuntimeError as exc:  # pragma: no cover - network dependent
            self.skipTest(f"pretrained weights unavailable: {exc}")

        self.assertEqual(weights_name, "IMAGENET1K_V2")
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index in range(2):
                path = root / f"sample_{index}.png"
                Image.new("RGB", (300, 200), (index * 80, 40, 90)).save(path)
                rows.append(
                    {
                        "image_path": path.name,
                        "is_attack": index == 0,
                        "group_id": f"group_{index}",
                    }
                )
            data = extract_backbone_features(model, rows, root, batch_size=2)

        self.assertEqual(tuple(data["features"].shape), (2, 1280))
        self.assertEqual(tuple(data["labels"].shape), (2, 1))
        self.assertEqual(data["labels"].tolist(), [[1.0], [0.0]])
        self.assertEqual(data["image_paths"], ["sample_0.png", "sample_1.png"])


class MetricTests(unittest.TestCase):
    def test_roc_auc_known_value(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.8]
        self.assertAlmostEqual(roc_auc_score(y, scores), 0.75, places=12)

    def test_average_precision_known_value(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.8]
        self.assertAlmostEqual(average_precision_score(y, scores), 5 / 6, places=12)

    def test_perfect_separation(self):
        y = [0, 0, 0, 1, 1, 1]
        scores = [0.05, 0.1, 0.2, 0.7, 0.8, 0.9]
        self.assertEqual(roc_auc_score(y, scores), 1.0)
        self.assertEqual(average_precision_score(y, scores), 1.0)

    def test_threshold_respects_min_specificity(self):
        negatives = list(range(5, 25))
        positives = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
        y = [0] * 20 + [1] * 10
        scores = negatives + positives

        result = select_threshold(y, scores, min_specificity=0.95)
        self.assertTrue(result["eligible"])
        self.assertAlmostEqual(result["threshold"], 24.0, places=12)
        self.assertAlmostEqual(result["metrics"]["specificity"], 0.95, places=12)
        self.assertAlmostEqual(result["metrics"]["sensitivity"], 0.8, places=12)

    def test_all_negative_scores_are_rejected(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.4]
        result = select_threshold(y, scores, min_specificity=0.95)
        self.assertGreaterEqual(result["metrics"]["specificity"], 0.95)
        self.assertLessEqual(result["metrics"]["sensitivity"], 1.0)


if __name__ == "__main__":
    unittest.main()
