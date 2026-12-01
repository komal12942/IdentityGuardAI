"""Row-level summaries used by manifests, splits and checks."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from .utils import sorted_counter


def _count(rows: Iterable[Mapping], field: str) -> dict[str, int]:
    return sorted_counter(Counter(str(row.get(field, "")) for row in rows))


def summarize_rows(rows: list[dict]) -> dict:
    """Summarise a list of typed manifest rows.

    The output is JSON-serialisable and sorted so it can be embedded in frozen
    artifacts without spurious diffs.
    """
    total = len(rows)
    attacks = sum(1 for row in rows if row.get("is_attack"))
    bonafide = total - attacks
    return {
        "images": total,
        "groups": len({row.get("group_id") for row in rows if row.get("group_id")}),
        "bonafide": bonafide,
        "attack": attacks,
        "attack_ratio": round(attacks / total, 6) if total else None,
        "families": _count(rows, "family"),
        "devices": _count(rows, "device"),
        "face_dbs": _count(rows, "face_db"),
        "countries": _count(rows, "country"),
        "attack_types": _count(rows, "attack_type"),
    }


def group_counts(rows: Iterable[Mapping]) -> dict[str, int]:
    return {
        group_id: count
        for group_id, count in sorted(Counter(row["group_id"] for row in rows).items())
    }
