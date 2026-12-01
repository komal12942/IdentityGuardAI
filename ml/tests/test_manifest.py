from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from identityguard_ml import config
from identityguard_ml.manifest import (
    build_official_test_rows,
    build_train_rows,
    extract_train_tree,
    load_manifest_csv,
    parse_image_path,
    write_manifest_csv,
)

from . import fixtures


class ParsePathTests(unittest.TestCase):
    def test_attack_path(self):
        parsed = parse_image_path("train/attack/digital_1/huawei/arabic-003_03.jpg")
        self.assertEqual(parsed["split"], "train")
        self.assertEqual(parsed["kind"], "attack")
        self.assertEqual(parsed["family"], "digital_1")
        self.assertEqual(parsed["device"], "huawei")

    def test_bonafide_path(self):
        parsed = parse_image_path("train/bonafide/scan/usa-01_0002.jpg")
        self.assertEqual(parsed["family"], "bonafide")
        self.assertEqual(parsed["device"], "scan")

    def test_backslashes_and_prefix_are_normalised(self):
        parsed = parse_image_path("FantasyID\\train\\bonafide\\iphone15pro\\usa-x.jpg")
        self.assertEqual(parsed["device"], "iphone15pro")

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            parse_image_path("train/other/huawei/x.jpg")


class TrainManifestTests(unittest.TestCase):
    def test_build_train_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "FantasyID"
            fixtures.build_synthetic_tree(dataset_dir)
            rows = build_train_rows(dataset_dir)

        self.assertEqual(len(rows), 18)
        self.assertEqual(len({row["group_id"] for row in rows}), 2)
        self.assertTrue(all(row["split"] == "train" for row in rows))
        self.assertTrue(all(len(row["sha256"]) == 64 for row in rows))
        self.assertTrue(all(len(row["dhash"]) == 16 for row in rows))
        self.assertEqual(sum(1 for row in rows if row["is_attack"]), 12)
        self.assertEqual(sum(1 for row in rows if not row["is_attack"]), 6)
        self.assertEqual({row["country"] for row in rows}, {"arabic", "usa"})
        self.assertEqual(rows[0]["image_path"], min(row["image_path"] for row in rows))

    def test_missing_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "FantasyID"
            fixtures.build_synthetic_tree(dataset_dir)
            image = dataset_dir / "train/bonafide/huawei/arabic-NF-0001.jpg"
            image.unlink()
            with self.assertRaises(FileNotFoundError):
                build_train_rows(dataset_dir)

    def test_manifest_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "FantasyID"
            fixtures.build_synthetic_tree(dataset_dir)
            rows = build_train_rows(dataset_dir)
            path = Path(tmp) / "manifest.csv"
            digest = write_manifest_csv(path, rows, config.TRAIN_MANIFEST_COLUMNS)
            loaded = load_manifest_csv(path)
            second = write_manifest_csv(Path(tmp) / "manifest2.csv", loaded, config.TRAIN_MANIFEST_COLUMNS)

        self.assertEqual(len(loaded), len(rows))
        self.assertIsInstance(loaded[0]["is_attack"], bool)
        self.assertIsInstance(loaded[0]["width"], int)
        self.assertEqual(digest, second)

    def test_extract_builds_identical_train_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = fixtures.make_synthetic_archive(tmp_path)
            extracted = tmp_path / "extracted"
            stats = extract_train_tree(archive, extracted)
            self.assertEqual(stats["members"], 37)  # 18 images + 18 JSON + train.csv
            self.assertEqual(stats["extracted"], 37)
            rows = build_train_rows(extracted)
            self.assertEqual(len(rows), 18)

            second = extract_train_tree(archive, extracted)
            self.assertEqual(second["extracted"], 0)
            self.assertEqual(second["skipped"], 37)


class OfficialTestManifestTests(unittest.TestCase):
    def test_official_test_rows_and_overlap_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = fixtures.make_synthetic_archive(tmp_path)
            extracted = tmp_path / "extracted"
            extract_train_tree(archive, extracted)
            train_rows = build_train_rows(extracted)
            test_rows = build_official_test_rows(
                archive,
                train_group_ids={row["group_id"] for row in train_rows},
            )

        self.assertEqual(len(test_rows), 3)
        self.assertEqual(len({row["group_id"] for row in test_rows}), 2)
        by_path = {row["image_path"]: row for row in test_rows}
        self.assertTrue(by_path["test/attack/digital_3/huawei/arabic-900_01.jpg"]["in_official_train"])
        self.assertFalse(by_path["test/attack/digital_3/huawei/usa-800_01.jpg"]["in_official_train"])
        self.assertTrue(all(len(row["sha256"]) == 64 for row in test_rows))
        self.assertTrue(all(row["attack_type"] for row in test_rows))


if __name__ == "__main__":
    unittest.main()
