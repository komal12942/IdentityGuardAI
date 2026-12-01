"""Extract the official training data and build Stage 1 manifests.

Usage (from the repository root, using the ML environment):

    .\\ml_env\\Scripts\\python.exe ml\\scripts\\build_manifest.py

The official test images are streamed from the archive for fingerprints but
are never extracted to disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityguard_ml import config  # noqa: E402
from identityguard_ml.config import rel_to_repo  # noqa: E402
from identityguard_ml.manifest import (  # noqa: E402
    build_official_test_rows,
    build_train_rows,
    extract_train_tree,
    write_manifest_csv,
)
from identityguard_ml.stats import summarize_rows  # noqa: E402
from identityguard_ml.utils import (  # noqa: E402
    utc_now_iso,
    write_json_atomic,
)


def _identity_overlap(test_rows: list[dict], train_rows: list[dict]) -> dict:
    train_ids = {row["group_id"] for row in train_rows}
    overlap_rows = [row for row in test_rows if row["group_id"] in train_ids]
    only_rows = [row for row in test_rows if row["group_id"] not in train_ids]
    return {
        "overlap_identities": len({row["group_id"] for row in overlap_rows}),
        "overlap_images": len(overlap_rows),
        "overlap_summary": summarize_rows(overlap_rows),
        "test_only_identities": len({row["group_id"] for row in only_rows}),
        "test_only_images": len(only_rows),
        "test_only_summary": summarize_rows(only_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=str(config.ARCHIVE_PATH))
    parser.add_argument("--dataset-dir", default=str(config.DATASET_DIR))
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument(
        "--no-test-fingerprints",
        action="store_true",
        help="Skip SHA-256/dHash for official test images (faster, fewer diagnostics).",
    )
    args = parser.parse_args(argv)

    archive = Path(args.archive)
    dataset_dir = Path(args.dataset_dir)

    if not args.skip_extract:
        print(f"[1/4] Extracting official train tree from {rel_to_repo(archive)}")
        extract_stats = extract_train_tree(archive, dataset_dir, log=print)
    else:
        extract_stats = {"skipped": True}

    print("[2/4] Building training manifest")
    train_rows = build_train_rows(dataset_dir)
    train_sha = write_manifest_csv(
        config.TRAIN_MANIFEST_CSV, train_rows, config.TRAIN_MANIFEST_COLUMNS
    )
    train_summary = summarize_rows(train_rows)
    train_meta = {
        "dataset": "FantasyID",
        "stage": "stage1",
        "split": "train",
        "source_archive": rel_to_repo(archive),
        "source_archive_bytes": archive.stat().st_size,
        "extraction": extract_stats,
        "columns": config.TRAIN_MANIFEST_COLUMNS,
        "manifest_sha256": train_sha,
        "row_count": len(train_rows),
        "summary": train_summary,
        "dhash_method": "dhash-64: grayscale 9x8 (JPEG draft decode), adjacent-pixel comparison",
        "generated_at": utc_now_iso(),
    }
    write_json_atomic(config.TRAIN_MANIFEST_META, train_meta)
    print(
        f"      rows={len(train_rows)} groups={train_summary['groups']} "
        f"sha256={train_sha}"
    )

    print("[3/4] Building official test metadata manifest (streaming, no extraction)")
    test_rows = build_official_test_rows(
        archive,
        train_group_ids={row["group_id"] for row in train_rows},
        compute_fingerprints=not args.no_test_fingerprints,
    )
    test_sha = write_manifest_csv(
        config.OFFICIAL_TEST_MANIFEST_CSV, test_rows, config.OFFICIAL_TEST_MANIFEST_COLUMNS
    )
    test_summary = summarize_rows(test_rows)
    test_meta = {
        "dataset": "FantasyID",
        "stage": "stage1",
        "split": "test",
        "source_archive": rel_to_repo(archive),
        "columns": config.OFFICIAL_TEST_MANIFEST_COLUMNS,
        "manifest_sha256": test_sha,
        "row_count": len(test_rows),
        "summary": test_summary,
        "identity_overlap": _identity_overlap(test_rows, train_rows),
        "fingerprints_computed": not args.no_test_fingerprints,
        "dhash_method": "dhash-64: grayscale 9x8 (JPEG draft decode), adjacent-pixel comparison",
        "labels_preserved_from": "FantasyID/test.csv",
        "generated_at": utc_now_iso(),
    }
    write_json_atomic(config.OFFICIAL_TEST_MANIFEST_META, test_meta)
    overlap = test_meta["identity_overlap"]
    print(
        f"      rows={len(test_rows)} identities={test_summary['groups']} "
        f"overlap={overlap['overlap_identities']}/{overlap['overlap_images']} "
        f"test_only={overlap['test_only_identities']}/{overlap['test_only_images']}"
    )

    print("[4/4] Manifests written")
    print(
        json.dumps(
            {
                "train_manifest": rel_to_repo(config.TRAIN_MANIFEST_CSV),
                "train_manifest_sha256": train_sha,
                "official_test_manifest": rel_to_repo(config.OFFICIAL_TEST_MANIFEST_CSV),
                "official_test_manifest_sha256": test_sha,
                "train_rows": len(train_rows),
                "train_groups": train_summary["groups"],
                "test_rows": len(test_rows),
                "test_identities": test_summary["groups"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
