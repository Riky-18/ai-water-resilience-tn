"""Rule-based water management recommendation engine (Section 3.5).

Missing inputs MUST stay missing (None/NaN), never coerced to zero.
Every helper comparator returns False when its value is missing.
Every returned item includes rule_id, severity, message, triggers, and
label = "Rule-based advice".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RULES_YAML_PATH = Path(__file__).resolve().parent / "rules.yaml"
SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
ADVICE_LABEL = "Rule-based advice"


def known(val: Any) -> bool:
    """Return True iff val is present and not NaN."""
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    return True


def greater(val: float | None, threshold: float) -> bool:
    return known(val) and float(val) > threshold


def at_least(val: float | None, threshold: float) -> bool:
    return known(val) and float(val) >= threshold


def below(val: float | None, threshold: float) -> bool:
    return known(val) and float(val) < threshold


def between(val: float | None, low: float, high: float) -> bool:
    """True if low <= val < high (storage 35% to below 60%)."""
    return known(val) and low <= float(val) < high


@dataclass
class RecommendationContext:
    rain_departure_pct: float | None = None
    drought: str | None = None  # "Low" | "Medium" | "High"
    storage_pct: float | None = None
    days_of_supply: float | None = None
    demand_change_pct: float | None = None
    gw_category: str | None = None  # e.g. "Over-Exploited", "Safe", ...
    agricultural: bool | None = None
    stale: bool = False
    extra_missing: list[str] = field(default_factory=list)

    @property
    def missing_inputs(self) -> list[str]:
        missing = list(self.extra_missing)
        for name in (
            "rain_departure_pct",
            "drought",
            "storage_pct",
            "demand_change_pct",
            "gw_category",
            "agricultural",
        ):
            if not known(getattr(self, name)):
                missing.append(name)
        return missing

    @property
    def missing_or_stale(self) -> bool:
        return bool(self.stale or self.missing_inputs)


def load_rules(path: Path = RULES_YAML_PATH) -> dict[str, dict[str, str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["rules"]


def _make_rule(
    rules: dict[str, dict[str, str]],
    rule_id: str,
    triggers: dict[str, Any],
) -> dict[str, Any]:
    spec = rules[rule_id]
    return {
        "rule_id": rule_id,
        "severity": spec["severity"],
        "message": spec["recommendation"],
        "condition": spec["condition"],
        "triggers": triggers,
        "label": ADVICE_LABEL,
    }


def sort_by_severity(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda r: (SEVERITY_ORDER.get(r["severity"], 99), r["rule_id"]))


def recommend(ctx: RecommendationContext, rules_path: Path = RULES_YAML_PATH) -> list[dict[str, Any]]:
    """Evaluate R1-R7 against context and return severity-sorted advice cards."""
    rules = load_rules(rules_path)
    out: list[dict[str, Any]] = []

    if ctx.missing_or_stale:
        out.append(
            _make_rule(
                rules,
                "R7",
                {"stale": ctx.stale, "missing_inputs": ctx.missing_inputs},
            )
        )

    if ctx.drought == "High" and below(ctx.storage_pct, 35.0):
        out.append(
            _make_rule(
                rules,
                "R1",
                {"drought": ctx.drought, "storage_pct": ctx.storage_pct},
            )
        )
    elif ctx.drought == "Medium" or between(ctx.storage_pct, 35.0, 60.0):
        out.append(
            _make_rule(
                rules,
                "R2",
                {"drought": ctx.drought, "storage_pct": ctx.storage_pct},
            )
        )
    elif ctx.drought == "High" or below(ctx.storage_pct, 35.0):
        out.append(
            _make_rule(
                rules,
                "R2",
                {"drought": ctx.drought, "storage_pct": ctx.storage_pct},
            )
        )

    if greater(ctx.demand_change_pct, 10.0):
        out.append(
            _make_rule(
                rules,
                "R3",
                {"demand_change_pct": ctx.demand_change_pct},
            )
        )

    if ctx.drought in ("Medium", "High") and ctx.agricultural is True:
        out.append(
            _make_rule(
                rules,
                "R4",
                {"drought": ctx.drought, "agricultural": ctx.agricultural},
            )
        )

    if at_least(ctx.rain_departure_pct, 0.0):
        out.append(
            _make_rule(
                rules,
                "R5",
                {"rain_departure_pct": ctx.rain_departure_pct},
            )
        )

    if ctx.gw_category == "Over-Exploited":
        out.append(
            _make_rule(
                rules,
                "R6",
                {"gw_category": ctx.gw_category},
            )
        )

    return sort_by_severity(out)
