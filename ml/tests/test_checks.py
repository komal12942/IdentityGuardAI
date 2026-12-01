from __future__ import annotations

import copy
import unittest

from identityguard_ml import config
from identityguard_ml.checks import (
    check_official_test,
    check_split,
    check_train_manifest,
    exact_duplicate_report,
    hard_failures,
    near_duplicate_report,
    stem_leakage_report,
)
from identityguard_ml.split import build_split_document

from . import fixtures


def _by_name(checks: list[dict], name: str) -> dict:
    matches = [check for check in checks if check["name"] == name]
    if len(matches) != 1:
        raise AssertionError(f"Expected exactly one check named {name!r}, found {len(matches)}")
    return matches[0]


class StageCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fixtures.make_manifest_rows()
        cls.document = build_split_document(
            cls.rows, seed=config.SEED, manifest_sha256="test-manifest-sha"
        )
        cls.test_rows = fixtures.make_official_test_rows(cls.rows)

    def test_valid_artifacts_pass_all_hard_checks(self):
        checks = []
        checks.extend(check_train_manifest(self.rows))
        checks.extend(check_split(self.document, self.rows))
        checks.extend(check_official_test(self.test_rows, self.rows))
        _report, stem_checks = stem_leakage_report(self.rows, self.document["assignments"])
        checks.extend(stem_checks)
        self.assertEqual(hard_failures(checks), [])

    def test_split_detects_missing_group_assignment(self):
        document = copy.deepcopy(self.document)
        document["assignments"].pop(next(iter(document["assignments"])))
        checks = check_split(document, self.rows)
        self.assertFalse(_by_name(checks, "split.group_coverage")["passed"])

    def test_split_detects_wrong_group_count(self):
        document = copy.deepcopy(self.document)
        assignments = document["assignments"]
        val_group = next(group for group, label in assignments.items() if label == "val")
        assignments[val_group] = "train"
        checks = check_split(document, self.rows)
        self.assertFalse(_by_name(checks, "split.val.counts")["passed"])

    def test_exact_duplicate_across_splits_is_hard_failure(self):
        rows = copy.deepcopy(self.rows)
        assignments = self.document["assignments"]
        train_row = next(row for row in rows if assignments[row["group_id"]] == "train")
        val_row = next(row for row in rows if assignments[row["group_id"]] == "val")
        train_row["sha256"] = val_row["sha256"]

        report, checks = exact_duplicate_report(rows, assignments)
        self.assertEqual(report["cross_split_count"], 1)
        self.assertFalse(checks[0]["passed"])

    def test_near_duplicate_cross_split_is_reported(self):
        rows = copy.deepcopy(self.rows)
        assignments = self.document["assignments"]
        train_row = next(row for row in rows if assignments[row["group_id"]] == "train")
        val_row = next(row for row in rows if assignments[row["group_id"]] == "val")
        train_row["dhash"] = val_row["dhash"]

        report = near_duplicate_report(rows, assignments, max_distance=6)
        self.assertGreaterEqual(report["cross_split_pairs_at_or_below_threshold"], 1)
        self.assertTrue(any(example["distance"] == 0 for example in report["examples"]))
        self.assertEqual(report["same_stem_pairs"], 0)

    def test_stem_crossing_splits_is_detected(self):
        rows = copy.deepcopy(self.rows)
        assignments = self.document["assignments"]
        train_row = next(row for row in rows if assignments[row["group_id"]] == "train")
        val_row = next(row for row in rows if assignments[row["group_id"]] == "val")
        val_row["image_path"] = train_row["image_path"]

        report, checks = stem_leakage_report(rows, assignments)
        self.assertEqual(report["stems_across_splits"], 1)
        self.assertFalse(_by_name(checks, "leakage.stem_across_splits")["passed"])

    def test_official_test_path_overlap_detected(self):
        test_rows = copy.deepcopy(self.test_rows)
        test_rows[0]["image_path"] = self.rows[0]["image_path"]
        checks = check_official_test(test_rows, self.rows)
        self.assertFalse(_by_name(checks, "official_test.no_path_overlap_with_train")["passed"])

    def test_official_test_overlap_flag_mismatch_detected(self):
        test_rows = copy.deepcopy(self.test_rows)
        test_rows[0]["in_official_train"] = not test_rows[0]["in_official_train"]
        checks = check_official_test(test_rows, self.rows)
        self.assertFalse(_by_name(checks, "official_test.overlap_flag_consistency")["passed"])

    def test_official_test_exact_duplicate_of_train_detected(self):
        test_rows = copy.deepcopy(self.test_rows)
        test_rows[0]["sha256"] = self.rows[0]["sha256"]
        checks = check_official_test(test_rows, self.rows)
        self.assertFalse(_by_name(checks, "official_test.no_exact_duplicate_of_train")["passed"])

    def test_train_manifest_class_imbalance_detected(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row["is_attack"] = False
        checks = check_train_manifest(rows)
        self.assertFalse(_by_name(checks, "train.manifest.class_balance")["passed"])
        self.assertFalse(_by_name(checks, "train.manifest.label_consistency")["passed"])


if __name__ == "__main__":
    unittest.main()
