"""
Review-priority triage (decision support).

What this module is
-------------------
A small, fully transparent rule engine that turns the outputs of the modules
that actually ran (tampering indicators, the experimental ONNX attack
indicator, OCR field extraction) into a single *review priority* so an operator
knows which documents to look at first.

What this module is NOT
-----------------------
It is not a decision system, not a classifier and not evidence. It never
labels a document "genuine" or "forged", it has no trained weights, and its
score is not validated against any ground truth. The weights are plain
constants, published in ``WEIGHTS`` so anybody can audit or change them.

Design rules
------------
- Every contribution is recorded, with the inputs that produced it, so the
  score can be explained line by line.
- A module that produced no result adds a small "unknown" contribution instead
  of silently improving or worsening the score.
- A low score is never a clearance: text always says manual verification is
  still required.
- A high score is never a finding: text always says a human must review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

REVIEW_NOTICE = (
    "Review priority is a transparent rule-based triage of the modules that "
    "ran. It is not a validated decision system and it never labels a document "
    "genuine or forged. A low score does not clear a document; a high score "
    "only means a human should review it first. Every document still needs "
    "verification against the issuing authority."
)

# Published constants. Changing these changes the triage, not the model.
WEIGHTS = {
    "tampering_potential_anomalies": 45,
    "tampering_inconclusive": 20,
    "tampering_no_significant_anomalies": 0,
    "tampering_unavailable": 10,
    "attack_at_or_above_threshold": 40,
    "attack_below_threshold": 0,
    "attack_unavailable": 10,
    "ocr_failed": 10,
    "ocr_no_text": 5,
    "ocr_ok": 0,
    "maximum_score": 100,
}

LEVELS = ("low", "medium", "high", "unavailable")

REVIEW_LEVEL_LABELS = {
    "low": "Low review priority",
    "medium": "Medium review priority",
    "high": "High review priority",
    "unavailable": "Review priority not available",
}

LIMITATIONS = [
    "The score is a sum of fixed rule weights, not a probabilistic model; it "
    "has not been calibrated or validated on labelled data.",
    "It only reflects the modules that ran. Face matching, liveness detection "
    "and issuer-database verification are not implemented, so their absence "
    "is not a positive signal.",
    "The experimental attack indicator has a validation sensitivity of 28.1% "
    "at 95.8% specificity, so most manipulations will not raise the score.",
    "Synthetic or heavily compressed inputs can move the tampering indicators "
    "in either direction without any real alteration taking place.",
]


def _level_for(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


@dataclass
class ReviewAssessment:
    """Explainable triage result. ``score`` is None when nothing ran."""

    score: Optional[int]
    level: str
    findings: List[str] = field(default_factory=list)
    components: List[Dict[str, Any]] = field(default_factory=list)
    recommendation: str = ""
    notice: str = REVIEW_NOTICE
    limitations: List[str] = field(default_factory=lambda: list(LIMITATIONS))

    @property
    def label(self) -> str:
        return REVIEW_LEVEL_LABELS.get(self.level, "Review priority not available")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "level": self.level,
            "label": self.label,
            "findings": list(self.findings),
            "components": [dict(item) for item in self.components],
            "recommendation": self.recommendation,
            "notice": self.notice,
            "limitations": list(self.limitations),
            "weights": dict(WEIGHTS),
        }


def _component(
    name: str,
    status: str,
    contribution: int,
    note: str,
) -> Dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "contribution": contribution,
        "note": note,
    }


def assess_review_priority(
    tampering_payload: Optional[Dict[str, Any]] = None,
    attack_payload: Optional[Dict[str, Any]] = None,
    ocr_status: Optional[str] = None,
) -> ReviewAssessment:
    """Combine module outputs into an explainable review priority.

    ``tampering_payload`` is the dict returned by the tampering analysis
    (``TamperingResult.to_dict()``) or None when that module failed.
    ``attack_payload`` is ``AttackIndicatorResult.to_dict()`` or None.
    ``ocr_status`` is one of "ok", "no_text", "error", or None when OCR never
    ran.
    """
    components: List[Dict[str, Any]] = []
    findings: List[str] = []

    # --- Tampering indicators -------------------------------------------
    assessment = None
    if isinstance(tampering_payload, dict):
        assessment = tampering_payload.get("assessment")

    if assessment == "potential_anomalies":
        components.append(
            _component(
                "tampering_indicators",
                "potential_anomalies",
                WEIGHTS["tampering_potential_anomalies"],
                "Error-level, noise or compression indicators flagged regions "
                "that merit human review.",
            )
        )
        findings.append(
            "Tampering indicators suggest potential local anomalies; the "
            "flagged regions need review by a qualified human."
        )
    elif assessment == "analysis_inconclusive":
        components.append(
            _component(
                "tampering_indicators",
                "analysis_inconclusive",
                WEIGHTS["tampering_inconclusive"],
                "The tampering techniques could not reach a clear assessment.",
            )
        )
        findings.append(
            "Tampering analysis was inconclusive, so the document could not be "
            "assessed with the current indicators."
        )
    elif assessment == "no_significant_anomalies":
        components.append(
            _component(
                "tampering_indicators",
                "no_significant_anomalies",
                WEIGHTS["tampering_no_significant_anomalies"],
                "No indicator crossed its review threshold.",
            )
        )
        findings.append(
            "No tampering indicator crossed its review threshold. This does "
            "not show that the document is authentic."
        )
    else:
        components.append(
            _component(
                "tampering_indicators",
                "unavailable",
                WEIGHTS["tampering_unavailable"],
                "The tampering module produced no usable result.",
            )
        )
        findings.append(
            "Tampering analysis produced no usable result, so its contribution "
            "is unknown rather than absent."
        )

    # --- Experimental attack indicator ----------------------------------
    attack_status = None
    attack_above = None
    attack_threshold = None
    if isinstance(attack_payload, dict):
        attack_status = attack_payload.get("status")
        attack_above = attack_payload.get("above_threshold")
        attack_threshold = attack_payload.get("threshold")

    if attack_status == "ok" and attack_above is True:
        threshold_text = (
            f"{attack_threshold:.3f}"
            if isinstance(attack_threshold, (int, float))
            else "the validation threshold"
        )
        components.append(
            _component(
                "attack_indicator",
                "at_or_above_threshold",
                WEIGHTS["attack_at_or_above_threshold"],
                f"Model score is at or above the validation threshold "
                f"({threshold_text}).",
            )
        )
        findings.append(
            "The experimental attack indicator is at or above its validation "
            "threshold, which is a prompt for review, not proof of alteration."
        )
    elif attack_status == "ok" and attack_above is False:
        components.append(
            _component(
                "attack_indicator",
                "below_threshold",
                WEIGHTS["attack_below_threshold"],
                "Model score is below the validation threshold.",
            )
        )
        findings.append(
            "The experimental attack indicator is below its validation "
            "threshold. Validation sensitivity was only 28.1%, so most "
            "manipulations are not detected and this is not a clearance."
        )
    else:
        components.append(
            _component(
                "attack_indicator",
                "unavailable",
                WEIGHTS["attack_unavailable"],
                "The attack indicator could not be computed for this upload.",
            )
        )
        findings.append(
            "The experimental attack indicator could not be computed, so its "
            "contribution is unknown rather than absent."
        )

    # --- OCR extraction --------------------------------------------------
    if ocr_status == "ok":
        components.append(
            _component(
                "ocr_extraction",
                "ok",
                WEIGHTS["ocr_ok"],
                "Text was extracted and parsed into fields.",
            )
        )
    elif ocr_status == "no_text":
        components.append(
            _component(
                "ocr_extraction",
                "no_text",
                WEIGHTS["ocr_no_text"],
                "No readable text was found, so fields could not be checked.",
            )
        )
        findings.append(
            "OCR found no readable text, so document fields could not be "
            "checked for consistency."
        )
    else:
        components.append(
            _component(
                "ocr_extraction",
                "failed",
                WEIGHTS["ocr_failed"],
                "OCR failed, so fields could not be checked.",
            )
        )
        findings.append(
            "OCR did not complete, so document fields could not be checked for "
            "consistency."
        )

    nothing_ran = (
        tampering_payload is None and attack_payload is None and ocr_status is None
    )

    if nothing_ran:
        return ReviewAssessment(
            score=None,
            level="unavailable",
            findings=[
                "No module produced a result, so no review priority could be "
                "computed."
            ],
            components=components,
            recommendation=(
                "Not enough module output to prioritise this document. Run a "
                "new screening and review the module remarks."
            ),
        )

    score = min(
        WEIGHTS["maximum_score"],
        sum(component["contribution"] for component in components),
    )
    level = _level_for(score)

    if level == "high":
        recommendation = (
            "Prioritise manual review. Compare the flagged regions and the "
            "extracted fields with the original record held by the issuing "
            "authority before any decision is taken."
        )
    elif level == "medium":
        recommendation = (
            "Manual review is suggested before this document is accepted. "
            "Check the flagged regions and the extracted fields against the "
            "issuer's records."
        )
    else:
        recommendation = (
            "No automated flag moved this document to the front of the queue. "
            "Verification against the issuing authority is still required: a "
            "low review priority is not a clearance."
        )

    return ReviewAssessment(
        score=score,
        level=level,
        findings=findings,
        components=components,
        recommendation=recommendation,
    )


def describe_components(components: Sequence[Dict[str, Any]]) -> List[str]:
    """Human-readable one-liners for a stored assessment."""
    lines = []
    for item in components or []:
        note = str(item.get("note") or "").strip()
        contribution = item.get("contribution")
        name = str(item.get("name") or "module").replace("_", " ")
        status = str(item.get("status") or "unknown").replace("_", " ")
        lines.append(f"{name}: {status} (+{contribution}) - {note}")
    return lines


__all__ = [
    "REVIEW_NOTICE",
    "REVIEW_LEVEL_LABELS",
    "WEIGHTS",
    "LEVELS",
    "LIMITATIONS",
    "ReviewAssessment",
    "assess_review_priority",
    "describe_components",
]
