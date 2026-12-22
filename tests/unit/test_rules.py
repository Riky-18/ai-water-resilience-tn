"""Unit tests for rule-based recommendation engine R1-R7 (Section 3.5)."""

from __future__ import annotations

import math

from src.recommendation.rules import (
    ADVICE_LABEL,
    RecommendationContext,
    at_least,
    below,
    between,
    greater,
    known,
    recommend,
)


def _ids(items: list[dict]) -> list[str]:
    return [r["rule_id"] for r in items]


def test_missing_helpers_return_false_never_zero():
    assert known(None) is False
    assert known(float("nan")) is False
    assert known(0.0) is True
    assert greater(None, -1.0) is False
    assert at_least(None, 0.0) is False
    assert at_least(float("nan"), 0.0) is False  # NaN rain departure must NOT fire R5!
    assert below(None, 35.0) is False  # Missing storage must NOT look like 0% (<35%)!
    assert between(None, 35.0, 60.0) is False


def test_r1_critical_drought_high_and_storage_below_35():
    ctx = RecommendationContext(
        rain_departure_pct=-25.0,
        drought="High",
        storage_pct=30.0,
        demand_change_pct=5.0,
        gw_category="Safe",
        agricultural=False,
    )
    out = recommend(ctx)
    assert _ids(out) == ["R1"]
    assert out[0]["severity"] == "critical"
    assert out[0]["label"] == ADVICE_LABEL


def test_r2_cases():
    # Drought High alone (storage missing) -> R2 (NOT R1), plus R7
    out_high_only = recommend(
        RecommendationContext(
            rain_departure_pct=-10.0,
            drought="High",
            storage_pct=None,
            demand_change_pct=0.0,
            gw_category="Safe",
            agricultural=False,
        )
    )
    assert "R2" in _ids(out_high_only)
    assert "R1" not in _ids(out_high_only)
    assert "R7" in _ids(out_high_only)

    # Storage below 35 alone (drought Low) -> R2 (NOT R1)
    out_low_storage = recommend(
        RecommendationContext(
            rain_departure_pct=-5.0,
            drought="Low",
            storage_pct=20.0,
            demand_change_pct=0.0,
            gw_category="Safe",
            agricultural=False,
        )
    )
    assert _ids(out_low_storage) == ["R2"]

    # Medium drought + storage 50% -> R2
    out_med = recommend(
        RecommendationContext(
            rain_departure_pct=-5.0,
            drought="Medium",
            storage_pct=50.0,
            demand_change_pct=0.0,
            gw_category="Safe",
            agricultural=False,
        )
    )
    assert _ids(out_med) == ["R2"]


def test_r3_r4_r5_r6_r7_and_severity_ordering():
    ctx = RecommendationContext(
        rain_departure_pct=0.0,  # R5
        drought="Medium",  # R2, R4
        storage_pct=75.0,
        demand_change_pct=12.5,  # R3
        gw_category="Over-Exploited",  # R6
        agricultural=True,  # R4
        stale=True,  # R7
    )
    out = recommend(ctx)
    assert set(_ids(out)) == {"R2", "R3", "R4", "R5", "R6", "R7"}
    severities = [r["severity"] for r in out]
    # All warnings before info
    assert severities == ["warning", "warning", "warning", "warning", "info", "info"]
    assert all(r["label"] == ADVICE_LABEL for r in out)


def test_all_missing_triggers_only_r7_never_r1_r2_r5():
    out = recommend(RecommendationContext())
    assert _ids(out) == ["R7"]
    assert out[0]["severity"] == "info"
    assert len(out[0]["triggers"]["missing_inputs"]) == 6


def test_nan_rain_departure_does_not_trigger_r5():
    out = recommend(
        RecommendationContext(
            rain_departure_pct=math.nan,
            drought="Low",
            storage_pct=80.0,
            demand_change_pct=2.0,
            gw_category="Safe",
            agricultural=False,
        )
    )
    assert _ids(out) == ["R7"]
