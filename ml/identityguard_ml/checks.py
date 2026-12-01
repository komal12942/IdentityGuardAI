"""Automated integrity, leakage and balance checks for Stage 1 artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from . import config
from .stats import group_counts, summarize_rows


class CheckFailure(AssertionError):
    """Raised when a hard Stage 1 check fails."""


def make_check(name: str, passed: bool, hard: bool = True, **details) -> dict:
    return {
        "name": name,
        "passed": bool(passed),
        "hard": bool(hard),
        "details": details,
    }


def hard_failures(checks: list[dict]) -> list[dict]:
    return [check for check in checks if check["hard"] and not check["passed"]]


def ensure_passed(checks: list[dict]) -> None:
    failed = hard_failures(checks)
    if failed:
        names = ", ".join(check["name"] for check in failed)
        raise CheckFailure(f"Stage 1 checks failed: {names}")


# ---------------------------------------------------------------------------
# Train manifest
# ---------------------------------------------------------------------------
def check_train_manifest(rows: list[dict], dataset_dir: Path | str | None = None) -> list[dict]:
    checks: list[dict] = []
    checks.append(
        make_check(
            "train.manifest.row_count",
            len(rows) == config.EXPECTED_TRAIN_ROWS,
            observed=len(rows),
            expected=config.EXPECTED_TRAIN_ROWS,
        )
    )

    group_ids = {row.get("group_id") for row in rows}
    checks.append(
        make_check(
            "train.manifest.group_count",
            len(group_ids) == config.EXPECTED_TRAIN_GROUPS,
            observed=len(group_ids),
            expected=config.EXPECTED_TRAIN_GROUPS,
        )
    )

    unique_paths = len({row["image_path"] for row in rows})
    checks.append(
        make_check(
            "train.manifest.unique_image_paths",
            unique_paths == len(rows),
            unique=unique_paths,
            rows=len(rows),
        )
    )

    sizes = Counter(group_counts(rows).values())
    checks.append(
        make_check(
            "train.manifest.images_per_group",
            set(sizes) == {config.IMAGES_PER_GROUP},
            observed=dict(sorted(sizes.items())),
            expected=config.IMAGES_PER_GROUP,
        )
    )

    missing_identity = [
        row["image_path"]
        for row in rows
        if not row.get("face_db") or not row.get("face_id") or not row.get("group_id")
    ]
    checks.append(
        make_check(
            "train.manifest.identity_fields_complete",
            not missing_identity,
            missing=missing_identity[:10],
            missing_count=len(missing_identity),
        )
    )

    bad_split = [row["image_path"] for row in rows if row.get("split") != "train"]
    checks.append(
        make_check(
            "train.manifest.split_is_train_only",
            not bad_split,
            offending=bad_split[:10],
            offending_count=len(bad_split),
        )
    )

    bad_kind = [row["image_path"] for row in rows if row.get("kind") not in {"attack", "bonafide"}]
    checks.append(
        make_check(
            "train.manifest.kind_values",
            not bad_kind,
            offending=bad_kind[:10],
            offending_count=len(bad_kind),
        )
    )

    inconsistent = []
    for row in rows:
        if row["is_attack"] and row.get("attack_type") in {"", "none"}:
            inconsistent.append(row["image_path"])
        if not row["is_attack"] and row.get("attack_type") not in {"", "none"}:
            inconsistent.append(row["image_path"])
    checks.append(
        make_check(
            "train.manifest.label_consistency",
            not inconsistent,
            offending=inconsistent[:10],
            offending_count=len(inconsistent),
        )
    )

    if dataset_dir is not None:
        dataset_dir = Path(dataset_dir)
        missing_images = [
            row["image_path"] for row in rows if not (dataset_dir / row["image_path"]).is_file()
        ]
        missing_json = [
            row["json_path"] for row in rows if not (dataset_dir / row["json_path"]).is_file()
        ]
        checks.append(
            make_check(
                "train.manifest.images_exist",
                not missing_images,
                missing=missing_images[:10],
                missing_count=len(missing_images),
            )
        )
        checks.append(
            make_check(
                "train.manifest.json_exist",
                not missing_json,
                missing=missing_json[:10],
                missing_count=len(missing_json),
            )
        )

    summary = summarize_rows(rows)
    checks.append(
        make_check(
            "train.manifest.class_balance",
            summary["bonafide"] == 633 and summary["attack"] == 1266,
            bonafide=summary["bonafide"],
            attack=summary["attack"],
        )
    )
    return checks


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def check_split(split_document: dict, rows: list[dict]) -> list[dict]:
    checks: list[dict] = []
    assignments = split_document.get("assignments", {})
    targets = split_document.get("target_group_counts", config.TARGET_GROUP_COUNTS)
    groups = group_counts(rows)

    missing = sorted(set(groups) - set(assignments))
    extra = sorted(set(assignments) - set(groups))
    checks.append(
        make_check(
            "split.group_coverage",
            not missing and not extra,
            missing=missing[:10],
            missing_count=len(missing),
            extra=extra[:10],
            extra_count=len(extra),
        )
    )

    invalid_labels = sorted(
        {label for label in assignments.values() if label not in config.SPLIT_LABELS}
    )
    checks.append(
        make_check(
            "split.label_values",
            not invalid_labels,
            invalid=invalid_labels,
        )
    )

    # Identity isolation: each group maps to exactly one label, and no row can
    # carry a different label because labels live only in the group map.
    seen: dict[str, str] = {}
    conflicts: list[str] = []
    for group_id in groups:
        label = assignments.get(group_id)
        if label is None:
            conflicts.append(group_id)
            continue
        if group_id in seen and seen[group_id] != label:
            conflicts.append(group_id)
        seen[group_id] = label
    checks.append(
        make_check(
            "split.identity_isolation",
            not conflicts,
            conflicts=conflicts[:10],
            conflict_count=len(conflicts),
        )
    )

    for label in config.SPLIT_LABELS:
        split_rows = [row for row in rows if assignments.get(row["group_id"]) == label]
        expected_groups = int(targets[label])
        observed_groups = len({row["group_id"] for row in split_rows})
        observed_images = len(split_rows)
        expected_images = expected_groups * config.IMAGES_PER_GROUP
        detail = {
            "display_name": config.SPLIT_DISPLAY[label],
            "groups": observed_groups,
            "images": observed_images,
            "expected_groups": expected_groups,
            "expected_images": expected_images,
        }
        checks.append(
            make_check(
                f"split.{label}.counts",
                observed_groups == expected_groups and observed_images == expected_images,
                **detail,
            )
        )

        summary = summarize_rows(split_rows)
        checks.append(
            make_check(
                f"split.{label}.both_classes",
                summary["bonafide"] > 0 and summary["attack"] > 0,
                bonafide=summary["bonafide"],
                attack=summary["attack"],
            )
        )

        expected_families = set(summarize_rows(rows)["families"])
        expected_devices = set(summarize_rows(rows)["devices"])
        expected_face_dbs = set(summarize_rows(rows)["face_dbs"])

        checks.append(
            make_check(
                f"split.{label}.families",
                set(summary["families"]) == expected_families,
                observed=sorted(summary["families"]),
                expected=sorted(expected_families),
            )
        )
        checks.append(
            make_check(
                f"split.{label}.devices",
                set(summary["devices"]) == expected_devices,
                observed=sorted(summary["devices"]),
                expected=sorted(expected_devices),
            )
        )
        checks.append(
            make_check(
                f"split.{label}.face_dbs",
                set(summary["face_dbs"]) == expected_face_dbs,
                observed=sorted(summary["face_dbs"]),
                expected=sorted(expected_face_dbs),
            )
        )

        # Country coverage is a balance objective, not a hard protocol rule.
        checks.append(
            make_check(
                f"split.{label}.countries",
                set(summary["countries"]) == set(summarize_rows(rows)["countries"]),
                hard=False,
                observed=sorted(summary["countries"]),
                expected=sorted(summarize_rows(rows)["countries"]),
            )
        )

        recorded = split_document.get("stats", {}).get(label, {})
        checks.append(
            make_check(
                f"split.{label}.stats_recorded",
                recorded.get("groups", recorded.get("group_count")) == observed_groups
                and recorded.get("images") == observed_images,
                recorded_groups=recorded.get("groups", recorded.get("group_count")),
                observed_groups=observed_groups,
                recorded_images=recorded.get("images"),
                observed_images=observed_images,
            )
        )

    return checks


# ---------------------------------------------------------------------------
# Official test manifest
# ---------------------------------------------------------------------------
def check_official_test(test_rows: list[dict], train_rows: list[dict]) -> list[dict]:
    checks: list[dict] = []
    train_ids = {row["group_id"] for row in train_rows}
    test_ids = {row["group_id"] for row in test_rows}
    overlap_rows = [row for row in test_rows if row["group_id"] in train_ids]
    only_rows = [row for row in test_rows if row["group_id"] not in train_ids]

    checks.append(
        make_check(
            "official_test.row_count",
            len(test_rows) == config.EXPECTED_OFFICIAL_TEST_ROWS,
            observed=len(test_rows),
            expected=config.EXPECTED_OFFICIAL_TEST_ROWS,
        )
    )
    checks.append(
        make_check(
            "official_test.identity_count",
            len(test_ids) == config.EXPECTED_OFFICIAL_TEST_IDENTITIES,
            observed=len(test_ids),
            expected=config.EXPECTED_OFFICIAL_TEST_IDENTITIES,
        )
    )

    summary = summarize_rows(test_rows)
    checks.append(
        make_check(
            "official_test.class_counts",
            summary["bonafide"] == config.EXPECTED_OFFICIAL_TEST_BONAFIDE
            and summary["attack"] == config.EXPECTED_OFFICIAL_TEST_ATTACK,
            bonafide=summary["bonafide"],
            attack=summary["attack"],
        )
    )

    overlap_summary = summarize_rows(overlap_rows)
    overlap_identities = len({row["group_id"] for row in overlap_rows})
    checks.append(
        make_check(
            "official_test.overlap_counts",
            overlap_identities == config.EXPECTED_OVERLAP_IDENTITIES
            and len(overlap_rows) == config.EXPECTED_OVERLAP_IMAGES
            and overlap_summary["bonafide"] == 0,
            identities=overlap_identities,
            images=len(overlap_rows),
            bonafide=overlap_summary["bonafide"],
            expected_identities=config.EXPECTED_OVERLAP_IDENTITIES,
            expected_images=config.EXPECTED_OVERLAP_IMAGES,
        )
    )

    only_summary = summarize_rows(only_rows)
    only_identities = len({row["group_id"] for row in only_rows})
    checks.append(
        make_check(
            "official_test.test_only_counts",
            only_identities == config.EXPECTED_TEST_ONLY_IDENTITIES
            and len(only_rows) == config.EXPECTED_TEST_ONLY_IMAGES,
            identities=only_identities,
            images=len(only_rows),
            expected_identities=config.EXPECTED_TEST_ONLY_IDENTITIES,
            expected_images=config.EXPECTED_TEST_ONLY_IMAGES,
        )
    )

    flag_errors = [
        row["image_path"]
        for row in test_rows
        if bool(row.get("in_official_train")) != (row["group_id"] in train_ids)
    ]
    checks.append(
        make_check(
            "official_test.overlap_flag_consistency",
            not flag_errors,
            offending=flag_errors[:10],
            offending_count=len(flag_errors),
        )
    )

    path_overlap = sorted(
        {row["image_path"] for row in test_rows}
        & {row["image_path"] for row in train_rows}
    )
    checks.append(
        make_check(
            "official_test.no_path_overlap_with_train",
            not path_overlap,
            offending=path_overlap[:10],
            offending_count=len(path_overlap),
        )
    )

    # Official-test labels and metadata must be preserved, not synthesised.
    bad_metadata = [
        row["image_path"]
        for row in test_rows
        if not row.get("family") or not row.get("device") or not row.get("attack_type")
    ]
    checks.append(
        make_check(
            "official_test.metadata_present",
            not bad_metadata,
            offending=bad_metadata[:10],
            offending_count=len(bad_metadata),
        )
    )

    # Cross-manifest byte-identical images would be a genuine dataset leak.
    train_hashes = {row["sha256"]: row["image_path"] for row in train_rows if row.get("sha256")}
    collisions = [
        {"test": row["image_path"], "train": train_hashes[row["sha256"]]}
        for row in test_rows
        if row.get("sha256") in train_hashes
    ]
    checks.append(
        make_check(
            "official_test.no_exact_duplicate_of_train",
            not collisions,
            collisions=collisions[:10],
            collision_count=len(collisions),
        )
    )

    # Subgroup metadata required by the Track 2 reporting plan.
    checks.append(
        make_check(
            "official_test.attack_type_values",
            set(summary["attack_types"]) <= {"none", "text", "face"},
            observed=sorted(summary["attack_types"]),
        )
    )
    checks.append(
        make_check(
            "official_test.expected_families",
            set(summary["families"])
            == {"bonafide", "digital_3", "facedancer", "textdiffuserft_bfei"},
            observed=sorted(summary["families"]),
        )
    )
    checks.append(
        make_check(
            "official_test.expected_devices",
            set(summary["devices"]) == {"huawei", "iphone15", "iphone15pro", "scan"},
            observed=sorted(summary["devices"]),
        )
    )
    return checks


# ---------------------------------------------------------------------------
# Duplicate and near-duplicate diagnostics
# ---------------------------------------------------------------------------
def exact_duplicate_report(rows: list[dict], assignments: dict[str, str]) -> tuple[dict, list[dict]]:
    """Find byte-identical images. Cross-split duplicates are a hard failure."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("sha256"):
            by_hash[row["sha256"]].append(row)

    cross_split: list[dict] = []
    within_split: list[dict] = []
    for digest, group in by_hash.items():
        if len(group) < 2:
            continue
        labels = {assignments[row["group_id"]] for row in group}
        entry = {
            "sha256": digest,
            "count": len(group),
            "groups": sorted({row["group_id"] for row in group}),
            "splits": sorted(labels),
            "paths": sorted(row["image_path"] for row in group),
        }
        if len(labels) > 1:
            cross_split.append(entry)
        else:
            within_split.append(entry)

    checks = [
        make_check(
            "leakage.exact_duplicate_across_splits",
            not cross_split,
            duplicates=cross_split[:10],
            duplicate_count=len(cross_split),
        )
    ]
    report = {
        "cross_split": cross_split,
        "within_split": within_split,
        "cross_split_count": len(cross_split),
        "within_split_count": len(within_split),
    }
    return report, checks


def stem_leakage_report(rows: list[dict], assignments: dict[str, str]) -> tuple[dict, list[dict]]:
    """Filename stems are a second identity proxy in FantasyID.

    All nine images of an identity share one stem (only the folder/family/device
    changes). A stem crossing splits therefore indicates identity leakage even
    if the JSON group key were wrong.
    """
    stems_by_group: dict[str, set[str]] = defaultdict(set)
    groups_by_stem: dict[str, set[str]] = defaultdict(set)
    labels_by_stem: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        stem = Path(row["image_path"]).stem
        stems_by_group[row["group_id"]].add(stem)
        groups_by_stem[stem].add(row["group_id"])
        labels_by_stem[stem].add(assignments[row["group_id"]])

    inconsistent_groups = {
        group_id: sorted(stems)
        for group_id, stems in stems_by_group.items()
        if len(stems) != 1
    }
    stem_collisions = {
        stem: sorted(groups)
        for stem, groups in groups_by_stem.items()
        if len(groups) > 1
    }
    cross_split = {
        stem: sorted(labels) for stem, labels in labels_by_stem.items() if len(labels) > 1
    }

    checks = [
        make_check(
            "leakage.stem_matches_identity_group",
            not inconsistent_groups,
            inconsistent=dict(list(inconsistent_groups.items())[:10]),
            count=len(inconsistent_groups),
        ),
        make_check(
            "leakage.stem_maps_to_one_group",
            not stem_collisions,
            collisions=dict(list(stem_collisions.items())[:10]),
            count=len(stem_collisions),
        ),
        make_check(
            "leakage.stem_across_splits",
            not cross_split,
            collisions=dict(list(cross_split.items())[:10]),
            count=len(cross_split),
        ),
    ]
    report = {
        "unique_stems": len(groups_by_stem),
        "groups_with_multiple_stems": len(inconsistent_groups),
        "stems_with_multiple_groups": len(stem_collisions),
        "stems_across_splits": len(cross_split),
    }
    return report, checks


def near_duplicate_report(
    rows: list[dict],
    assignments: dict[str, str],
    max_distance: int = config.NEAR_DUPLICATE_HAMMING,
) -> dict:
    """Cross-split dHash pairs within ``max_distance`` (report-only)."""
    by_label: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for row in rows:
        dhash = row.get("dhash")
        if not dhash:
            continue
        label = assignments[row["group_id"]]
        by_label[label].append((int(dhash, 16), row))

    pairs: list[dict] = []
    evaluated = 0
    same_country = 0
    cross_country = 0
    same_stem = 0
    involved: set[str] = set()
    for left_label, right_label in combinations(sorted(by_label), 2):
        for left_hash, left_row in by_label[left_label]:
            for right_hash, right_row in by_label[right_label]:
                evaluated += 1
                distance = (left_hash ^ right_hash).bit_count()
                if distance <= max_distance:
                    if left_row["country"] == right_row["country"]:
                        same_country += 1
                    else:
                        cross_country += 1
                    same_stem_pair = (
                        Path(left_row["image_path"]).stem
                        == Path(right_row["image_path"]).stem
                    )
                    if same_stem_pair:
                        same_stem += 1
                    involved.add(left_row["image_path"])
                    involved.add(right_row["image_path"])
                    pairs.append(
                        {
                            "distance": distance,
                            "left": left_row["image_path"],
                            "right": right_row["image_path"],
                            "left_split": left_label,
                            "right_split": right_label,
                            "left_group": left_row["group_id"],
                            "right_group": right_row["group_id"],
                            "left_country": left_row["country"],
                            "right_country": right_row["country"],
                            "same_stem": same_stem_pair,
                        }
                    )

    pairs.sort(key=lambda item: (item["distance"], item["left"], item["right"]))
    histogram = Counter(pair["distance"] for pair in pairs)
    return {
        "method": "dhash-64",
        "threshold": max_distance,
        "cross_split_pairs_evaluated": evaluated,
        "cross_split_pairs_at_or_below_threshold": len(pairs),
        "same_country_pairs": same_country,
        "cross_country_pairs": cross_country,
        "same_stem_pairs": same_stem,
        "distinct_images_involved": len(involved),
        "distance_histogram": dict(sorted(histogram.items())),
        "examples": pairs[:20],
        "note": (
            "Report-only. Whole-document dHash is dominated by the shared ID-card "
            "template, so same-country pairs are expected between different "
            "identities. Cross-country or same-stem pairs would be the real leak "
            "signal; both are counted separately."
        ),
    }
