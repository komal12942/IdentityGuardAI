from __future__ import annotations

import unittest

from identityguard_ml import config
from identityguard_ml.split import (
    allocation_sequence,
    build_split_document,
    compute_split_hash,
)

from . import fixtures


class AllocationTests(unittest.TestCase):
    def test_sequence_reproduces_target_counts(self):
        sequence = allocation_sequence(config.SEED)
        self.assertEqual(len(sequence), sum(config.TARGET_GROUP_COUNTS.values()))
        for label, expected in config.TARGET_GROUP_COUNTS.items():
            self.assertEqual(sequence.count(label), expected)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fixtures.make_manifest_rows()
        cls.document = build_split_document(
            cls.rows, seed=config.SEED, manifest_sha256="test-manifest-sha"
        )

    def test_group_and_image_counts(self):
        stats = self.document["stats"]
        for label, expected_groups in config.TARGET_GROUP_COUNTS.items():
            self.assertEqual(stats[label]["group_count"], expected_groups)
            self.assertEqual(stats[label]["images"], expected_groups * config.IMAGES_PER_GROUP)
        self.assertEqual(sum(stats[label]["images"] for label in config.SPLIT_LABELS), 1899)

    def test_identity_isolation(self):
        assignments = self.document["assignments"]
        self.assertEqual(len(assignments), 211)
        for row in self.rows:
            self.assertIn(row["group_id"], assignments)
            self.assertIn(assignments[row["group_id"]], config.SPLIT_LABELS)

    def test_every_split_has_both_classes_and_conditions(self):
        for label in config.SPLIT_LABELS:
            stats = self.document["stats"][label]
            self.assertGreater(stats["bonafide"], 0)
            self.assertGreater(stats["attack"], 0)
            self.assertEqual(
                set(stats["families"]), {"bonafide", "digital_1", "digital_2"}
            )
            self.assertEqual(set(stats["devices"]), {"huawei", "iphone15pro", "scan"})
            self.assertEqual(
                set(stats["face_dbs"]), {"AMFD_Faces_Final", "facelab_london"}
            )
            self.assertEqual(len(stats["countries"]), 10)

    def test_split_is_deterministic(self):
        rebuilt = build_split_document(
            self.rows, seed=config.SEED, manifest_sha256="test-manifest-sha"
        )
        self.assertEqual(rebuilt["assignments"], self.document["assignments"])
        self.assertEqual(rebuilt["split_sha256"], self.document["split_sha256"])
        self.assertEqual(
            self.document["split_sha256"],
            compute_split_hash(
                config.SEED,
                "test-manifest-sha",
                self.document["assignments"],
                config.TARGET_GROUP_COUNTS,
            ),
        )

    def test_seed_changes_assignment(self):
        other = build_split_document(
            self.rows, seed=config.SEED + 1, manifest_sha256="test-manifest-sha"
        )
        self.assertNotEqual(other["assignments"], self.document["assignments"])
        self.assertNotEqual(other["split_sha256"], self.document["split_sha256"])

    def test_manifest_hash_changes_split_hash(self):
        other = build_split_document(
            self.rows, seed=config.SEED, manifest_sha256="different-manifest"
        )
        self.assertNotEqual(other["split_sha256"], self.document["split_sha256"])


if __name__ == "__main__":
    unittest.main()
