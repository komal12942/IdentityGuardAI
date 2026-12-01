"""Unit tests for the rule-based review-priority triage."""

import json

from app.ai_modules.decision_support import (
    LEVELS,
    REVIEW_NOTICE,
    WEIGHTS,
    assess_review_priority,
)


def attack(score=0.1, above=False, status="ok"):
    return {
        "status": status,
        "score": score if status == "ok" else None,
        "threshold": 0.764894,
        "above_threshold": above if status == "ok" else None,
    }


def test_clean_inputs_score_zero_and_stay_cautious():
    review = assess_review_priority(
        {"assessment": "no_significant_anomalies"},
        attack(),
        "ok",
    )

    assert review.score == 0
    assert review.level == "low"
    assert "not a clearance" in review.recommendation
    assert all(item["contribution"] == 0 for item in review.components)


def test_worst_case_sums_weights_and_caps_at_maximum():
    review = assess_review_priority(
        {"assessment": "potential_anomalies"},
        attack(score=0.99, above=True),
        "error",
    )

    expected = (
        WEIGHTS["tampering_potential_anomalies"]
        + WEIGHTS["attack_at_or_above_threshold"]
        + WEIGHTS["ocr_failed"]
    )

    assert review.score == min(WEIGHTS["maximum_score"], expected)
    assert review.level == "high"
    assert review.score == sum(c["contribution"] for c in review.components)


def test_medium_boundary_uses_unknown_contributions():
    review = assess_review_priority(
        {"assessment": "analysis_inconclusive"},
        attack(status="unavailable"),
        "no_text",
    )

    assert review.score == 35
    assert review.level == "medium"
    assert any(c["status"] == "unavailable" for c in review.components)


def test_nothing_ran_reports_unavailable_without_a_score():
    review = assess_review_priority(None, None, None)

    assert review.score is None
    assert review.level == "unavailable"
    assert review.label == "Review priority not available"
    assert review.findings


def test_payload_is_json_serialisable_and_explains_itself():
    review = assess_review_priority(
        {"assessment": "potential_anomalies"},
        attack(score=0.9, above=True),
        "ok",
    )

    payload = review.to_dict()

    assert json.loads(json.dumps(payload))["score"] == review.score
    assert payload["weights"] == WEIGHTS
    assert payload["notice"] == REVIEW_NOTICE
    assert len(payload["components"]) == 3

    for component in payload["components"]:
        assert set(component) == {"name", "status", "contribution", "note"}


def test_recommendation_never_issues_a_verdict():
    cases = [
        ("no_significant_anomalies", attack(), "ok"),
        ("potential_anomalies", attack(score=0.9, above=True), "ok"),
        ("analysis_inconclusive", attack(status="error"), "error"),
    ]

    for assessment, attack_payload, ocr_status in cases:
        review = assess_review_priority(
            {"assessment": assessment}, attack_payload, ocr_status
        )
        text = " ".join([review.recommendation, *review.findings]).lower()

        assert "genuine" not in text
        assert "forged" not in text
        assert "authentic document" not in text


def test_levels_are_the_documented_set():
    review = assess_review_priority({"assessment": "potential_anomalies"}, attack(), "ok")

    assert review.level in LEVELS
    assert review.score is not None
    assert 0 <= review.score <= 100
