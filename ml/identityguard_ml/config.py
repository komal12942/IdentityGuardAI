"""Central configuration for the Stage 1 dataset pipeline.

All paths are derived from this file's location so the pipeline can be run
from any working directory.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ML_DIR = PACKAGE_DIR.parent
REPO_ROOT = ML_DIR.parent

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
DATASETS_DIR = REPO_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
ARCHIVE_PATH = RAW_DIR / "FantasyID.tgz"
DATASET_DIR = DATASETS_DIR / "FantasyID"

ARCHIVE_ROOT = "FantasyID"
TRAIN_CSV_MEMBER = "FantasyID/train.csv"
TEST_CSV_MEMBER = "FantasyID/test.csv"
TRAIN_DIR_MEMBER = "FantasyID/train/"
TEST_DIR_MEMBER = "FantasyID/test/"

# ---------------------------------------------------------------------------
# Outputs (gitignored)
# ---------------------------------------------------------------------------
ML_OUTPUTS_DIR = REPO_ROOT / "ml_outputs"
MANIFESTS_DIR = ML_OUTPUTS_DIR / "manifests"
SPLITS_DIR = ML_OUTPUTS_DIR / "splits"
REPORTS_DIR = ML_OUTPUTS_DIR / "reports"

TRAIN_MANIFEST_CSV = MANIFESTS_DIR / "fantasyid_train_manifest.csv"
TRAIN_MANIFEST_META = MANIFESTS_DIR / "fantasyid_train_manifest.meta.json"
OFFICIAL_TEST_MANIFEST_CSV = MANIFESTS_DIR / "fantasyid_official_test_manifest.csv"
OFFICIAL_TEST_MANIFEST_META = MANIFESTS_DIR / "fantasyid_official_test_manifest.meta.json"
SPLIT_JSON = SPLITS_DIR / "track1_grouped_v1.json"
SPLIT_SHA256 = SPLITS_DIR / "track1_grouped_v1.sha256"
STAGE1_REPORT = REPORTS_DIR / "stage1_validation.json"

# ---------------------------------------------------------------------------
# Split protocol (approved)
# ---------------------------------------------------------------------------
SEED = 0
SPLIT_NAME = "track1_grouped_v1"
SPLIT_ALGORITHM = "track1-identity-grouped-v1"

# Internal labels deliberately use ``val`` (not ``validation``) so the
# approved seed-0 allocation algorithm reproduces exactly.
SPLIT_LABELS = ("train", "val", "test")
SPLIT_DISPLAY = {"train": "train", "val": "validation", "test": "custom_test"}
TARGET_GROUP_COUNTS = {"train": 148, "val": 32, "test": 31}
IMAGES_PER_GROUP = 9

EXPECTED_TRAIN_ROWS = 1899
EXPECTED_TRAIN_GROUPS = 211
EXPECTED_OFFICIAL_TEST_ROWS = 1385
EXPECTED_OFFICIAL_TEST_IDENTITIES = 362
EXPECTED_OVERLAP_IDENTITIES = 211
EXPECTED_OVERLAP_IMAGES = 633
EXPECTED_TEST_ONLY_IDENTITIES = 151
EXPECTED_TEST_ONLY_IMAGES = 752
EXPECTED_OFFICIAL_TEST_BONAFIDE = 300
EXPECTED_OFFICIAL_TEST_ATTACK = 1085

NEAR_DUPLICATE_HAMMING = 6

# ---------------------------------------------------------------------------
# Manifest schemas
# ---------------------------------------------------------------------------
TRAIN_MANIFEST_COLUMNS = [
    "image_path",
    "json_path",
    "split",
    "kind",
    "family",
    "device",
    "is_attack",
    "attack_type",
    "face_db",
    "face_id",
    "gender",
    "country",
    "width",
    "height",
    "sha256",
    "dhash",
    "group_id",
]

OFFICIAL_TEST_MANIFEST_COLUMNS = TRAIN_MANIFEST_COLUMNS + ["in_official_train"]


def rel_to_repo(path: Path) -> str:
    """Return a repository-relative POSIX path when possible."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()
