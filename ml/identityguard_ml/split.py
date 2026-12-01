"""Deterministic identity-grouped train/validation/test allocation.

The algorithm reproduces the approved seed-0 candidate:

* group by ``(face_db, face_id)``;
* order groups by face DB, country, then a SHA-256 tie-break of
  ``str(seed) + str((face_db, face_id))``;
* build a 148/32/31 label sequence with a proportional max-ratio rule;
* rotate and locally shuffle the label sequence in blocks of four.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter

from . import config
from .stats import summarize_rows
from .utils import canonical_json_bytes, sha256_bytes


def group_table(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        group_id = row.get("group_id", "")
        if not group_id:
            raise ValueError(f"Row without group_id: {row.get('image_path')!r}")
        groups.setdefault(group_id, []).append(row)
    return groups


def allocation_sequence(seed: int, targets: dict[str, int] | None = None) -> list[str]:
    """Return the deterministic label sequence for the given seed."""
    targets = dict(targets or config.TARGET_GROUP_COUNTS)
    remaining = dict(targets)
    sequence: list[str] = []
    while sum(remaining.values()) > 0:
        label = max(remaining, key=lambda key: (remaining[key] / targets[key], key))
        sequence.append(label)
        remaining[label] -= 1

    rng = random.Random(seed)
    if sequence:
        offset = rng.randrange(len(sequence))
        sequence = sequence[offset:] + sequence[:offset]
        for start in range(0, len(sequence) - 1, 4):
            block = sequence[start : start + 4]
            rng.shuffle(block)
            sequence[start : start + 4] = block
    return sequence


def assign_groups(
    groups: dict[str, list[dict]],
    seed: int = config.SEED,
    targets: dict[str, int] | None = None,
) -> dict[str, str]:
    targets = dict(targets or config.TARGET_GROUP_COUNTS)
    expected_groups = sum(targets.values())
    if len(groups) != expected_groups:
        raise ValueError(
            f"Split expects exactly {expected_groups} identity groups, found {len(groups)}"
        )

    def order_key(item: tuple[str, list[dict]]) -> tuple[str, str, str]:
        rows = item[1]
        row = rows[0]
        identity_repr = (row["face_db"], row["face_id"])
        digest = hashlib.sha256(
            (str(seed) + str(identity_repr)).encode("utf-8")
        ).hexdigest()
        return (row["face_db"], row["country"], digest)

    ordered = sorted(groups.items(), key=order_key)
    sequence = allocation_sequence(seed, targets)
    return {group_id: label for (group_id, _rows), label in zip(ordered, sequence)}


def compute_split_hash(
    seed: int,
    manifest_sha256: str,
    assignments: dict[str, str],
    targets: dict[str, int] | None = None,
) -> str:
    targets = dict(targets or config.TARGET_GROUP_COUNTS)
    payload = {
        "algorithm": config.SPLIT_ALGORITHM,
        "seed": seed,
        "manifest_sha256": manifest_sha256,
        "target_group_counts": targets,
        "assignments": assignments,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def build_split_document(
    rows: list[dict],
    seed: int = config.SEED,
    manifest_sha256: str = "",
    targets: dict[str, int] | None = None,
) -> dict:
    targets = dict(targets or config.TARGET_GROUP_COUNTS)
    groups = group_table(rows)

    sizes = Counter(len(group_rows) for group_rows in groups.values())
    if set(sizes) != {config.IMAGES_PER_GROUP}:
        raise ValueError(
            "Every identity group must contain exactly "
            f"{config.IMAGES_PER_GROUP} images; observed sizes: {dict(sizes)}"
        )

    for group_id, group_rows in groups.items():
        countries = {row.get("country") for row in group_rows}
        if len(countries) != 1:
            raise ValueError(f"Group {group_id} spans multiple countries: {sorted(countries)}")

    assignments = assign_groups(groups, seed=seed, targets=targets)
    assignments = dict(sorted(assignments.items()))

    stats: dict[str, dict] = {}
    for label in config.SPLIT_LABELS:
        split_rows = [row for row in rows if assignments[row["group_id"]] == label]
        summary = summarize_rows(split_rows)
        summary["group_count"] = len(
            {row["group_id"] for row in split_rows}
        )
        summary["target_group_count"] = targets[label]
        summary["display_name"] = config.SPLIT_DISPLAY[label]
        stats[label] = summary

    document = {
        "name": config.SPLIT_NAME,
        "algorithm": config.SPLIT_ALGORITHM,
        "seed": seed,
        "group_key": ["face_db", "face_id"],
        "group_id_format": "{face_db}::{face_id}",
        "images_per_group": config.IMAGES_PER_GROUP,
        "target_group_counts": targets,
        "label_display": dict(config.SPLIT_DISPLAY),
        "manifest_sha256": manifest_sha256,
        "manifest_rows": len(rows),
        "group_count": len(groups),
        "assignments": assignments,
        "stats": stats,
    }
    document["split_sha256"] = compute_split_hash(
        seed, manifest_sha256, assignments, targets
    )
    return document


def assignments_for_rows(rows: list[dict], assignments: dict[str, str]) -> dict[str, str]:
    """Map each group to its split and verify every row's group is known."""
    result: dict[str, str] = {}
    for row in rows:
        group_id = row["group_id"]
        if group_id not in assignments:
            raise KeyError(f"Group {group_id!r} has no split assignment")
        result[group_id] = assignments[group_id]
    return result
