"""Run all Stage 1 integrity/leakage checks and write a validation report.

Usage (from the repository root):

    .\\ml_env\\Scripts\\python.exe ml\\scripts\\verify_artifacts.py

Exits non-zero if any hard check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityguard_ml import config  # noqa: E402
from identityguard_ml.config import rel_to_repo  # noqa: E402
from identityguard_ml.checks import (  # noqa: E402
    check_official_test,
    check_split,
    check_train_manifest,
    exact_duplicate_report,
    hard_failures,
    make_check,
    near_duplicate_report,
    stem_leakage_report,
)
from identityguard_ml.manifest import load_manifest_csv  # noqa: E402
from identityguard_ml.split import build_split_document, compute_split_hash  # noqa: E402
from identityguard_ml.stats import summarize_rows  # noqa: E402
from identityguard_ml.utils import (  # noqa: E402
    read_json,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)


def _load_split(path: Path) -> dict:
    return read_json(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", default=str(config.TRAIN_MANIFEST_CSV))
    parser.add_argument("--test-manifest", default=str(config.OFFICIAL_TEST_MANIFEST_CSV))
    parser.add_argument("--split", default=str(config.SPLIT_JSON))
    parser.add_argument("--report", default=str(config.STAGE1_REPORT))
    parser.add_argument("--skip-near-duplicates", action="store_true")
    args = parser.parse_args(argv)

    train_path = Path(args.train_manifest)
    test_path = Path(args.test_manifest)
    split_path = Path(args.split)
    for path, label in (
        (train_path, "training manifest"),
        (test_path, "official test manifest"),
        (split_path, "frozen split"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    checks: list[dict] = []

    train_rows = load_manifest_csv(train_path)
    test_rows = load_manifest_csv(test_path)
    split_document = _load_split(split_path)
    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)

    train_meta = read_json(train_path.with_suffix(".meta.json"))
    test_meta = read_json(test_path.with_suffix(".meta.json"))

    checks.append(
        make_check(
            "artifacts.train_manifest_sha256",
            train_meta.get("manifest_sha256") == train_sha,
            recorded=train_meta.get("manifest_sha256"),
            observed=train_sha,
        )
    )
    checks.append(
        make_check(
            "artifacts.official_test_manifest_sha256",
            test_meta.get("manifest_sha256") == test_sha,
            recorded=test_meta.get("manifest_sha256"),
            observed=test_sha,
        )
    )
    checks.append(
        make_check(
            "artifacts.train_manifest_rows_meta",
            train_meta.get("row_count") == len(train_rows),
            recorded=train_meta.get("row_count"),
            observed=len(train_rows),
        )
    )
    checks.append(
        make_check(
            "artifacts.official_test_manifest_rows_meta",
            test_meta.get("row_count") == len(test_rows),
            recorded=test_meta.get("row_count"),
            observed=len(test_rows),
        )
    )
    checks.append(
        make_check(
            "artifacts.split_manifest_binding",
            split_document.get("manifest_sha256") == train_sha,
            recorded=split_document.get("manifest_sha256"),
            observed=train_sha,
        )
    )

    recorded_split_hash = split_document.get("split_sha256")
    current_split_hash = compute_split_hash(
        split_document["seed"],
        split_document["manifest_sha256"],
        split_document["assignments"],
        split_document["target_group_counts"],
    )
    checks.append(
        make_check(
            "artifacts.split_document_sha256",
            recorded_split_hash == current_split_hash,
            recorded=recorded_split_hash,
            observed=current_split_hash,
        )
    )

    sha_sidecar = Path(str(split_path).replace(".json", ".sha256"))
    if sha_sidecar.is_file():
        recorded = sha_sidecar.read_text(encoding="utf-8").split()[0]
        checks.append(
            make_check(
                "artifacts.split_sidecar_sha256",
                recorded == current_split_hash,
                recorded=recorded,
                observed=current_split_hash,
            )
        )

    rebuilt = build_split_document(
        train_rows,
        seed=split_document["seed"],
        manifest_sha256=split_document["manifest_sha256"],
        targets=split_document["target_group_counts"],
    )
    checks.append(
        make_check(
            "split.deterministic_regeneration",
            rebuilt["split_sha256"] == current_split_hash
            and rebuilt["assignments"] == split_document["assignments"],
            expected=current_split_hash,
            observed=rebuilt["split_sha256"],
        )
    )

    checks.extend(check_train_manifest(train_rows, dataset_dir=config.DATASET_DIR))
    checks.extend(check_split(split_document, train_rows))
    checks.extend(check_official_test(test_rows, train_rows))

    assignments = split_document["assignments"]
    duplicate_report, duplicate_checks = exact_duplicate_report(train_rows, assignments)
    checks.extend(duplicate_checks)
    stem_report, stem_checks = stem_leakage_report(train_rows, assignments)
    checks.extend(stem_checks)

    near_duplicates = None
    if not args.skip_near_duplicates:
        near_duplicates = near_duplicate_report(train_rows, assignments)

    # Meta summaries must reflect the files actually checked.
    checks.append(
        make_check(
            "metadata.train_summary_matches",
            train_meta.get("summary") == summarize_rows(train_rows),
            recorded=train_meta.get("summary"),
            observed=summarize_rows(train_rows),
        )
    )
    checks.append(
        make_check(
            "metadata.official_test_summary_matches",
            test_meta.get("summary") == summarize_rows(test_rows),
            recorded=test_meta.get("summary"),
            observed=summarize_rows(test_rows),
        )
    )

    failed = hard_failures(checks)
    report = {
        "stage": "stage1",
        "generated_at": utc_now_iso(),
        "artifacts": {
            "train_manifest": rel_to_repo(train_path),
            "train_manifest_sha256": train_sha,
            "official_test_manifest": rel_to_repo(test_path),
            "official_test_manifest_sha256": test_sha,
            "split": rel_to_repo(split_path),
            "split_sha256": current_split_hash,
        },
        "counts": {
            "train_rows": len(train_rows),
            "train_groups": len({row["group_id"] for row in train_rows}),
            "official_test_rows": len(test_rows),
            "official_test_groups": len({row["group_id"] for row in test_rows}),
            "split": {
                label: split_document["stats"][label] for label in config.SPLIT_LABELS
            },
        },
        "checks": checks,
        "near_duplicates": near_duplicates,
        "stem_leakage": stem_report,
        "exact_duplicates": {
            "cross_split_count": duplicate_report["cross_split_count"],
            "within_split_count": duplicate_report["within_split_count"],
        },
        "passed": not failed,
        "hard_failures": [check["name"] for check in failed],
    }
    write_json_atomic(args.report, report)

    print("Stage 1 validation")
    print(f"  train rows/groups     : {len(train_rows)} / {len({r['group_id'] for r in train_rows})}")
    print(f"  official test rows    : {len(test_rows)}")
    print(f"  split sha256          : {current_split_hash}")
    print(f"  checks passed         : {sum(1 for c in checks if c['passed'])}/{len(checks)}")
    print(f"  report                : {rel_to_repo(Path(args.report))}")

    soft = [c for c in checks if not c["hard"] and not c["passed"]]
    if soft:
        print("  soft warnings         : " + ", ".join(c["name"] for c in soft))
    if near_duplicates is not None:
        print(
            "  near-dup cross-split  : "
            f"{near_duplicates['cross_split_pairs_at_or_below_threshold']} pair(s) "
            f"at dHash <= {near_duplicates['threshold']} "
            f"(same-country={near_duplicates['same_country_pairs']}, "
            f"cross-country={near_duplicates['cross_country_pairs']}, "
            f"same-stem={near_duplicates['same_stem_pairs']})"
        )
        print(
            "  near-dup distinct imgs: "
            f"{near_duplicates['distinct_images_involved']} "
            "(template similarity dominates; see report)"
        )

    if failed:
        print("  HARD FAILURES         : " + ", ".join(c["name"] for c in failed))
        for check in failed:
            print(f"    - {check['name']}: {json.dumps(check['details'], default=str)}")
        return 1

    print("  result                : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
