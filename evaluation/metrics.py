"""Deterministic metrics with explicit exclusions and small-sample limits."""

from __future__ import annotations

from collections import Counter
from typing import Any

_Z_95 = 1.959963984540054
_COUNTED_OUTCOMES = {"caught", "missed", "false_alarm", "correct_clean"}


def _wilson_interval(successes: int, trials: int) -> dict[str, float] | None:
    if trials == 0:
        return None
    proportion = successes / trials
    z_squared = _Z_95**2
    denominator = 1 + z_squared / trials
    center = (proportion + z_squared / (2 * trials)) / denominator
    margin = (
        _Z_95
        * (
            proportion * (1 - proportion) / trials
            + z_squared / (4 * trials**2)
        )
        ** 0.5
        / denominator
    )
    return {
        "level": 0.95,
        "method": "Wilson score",
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def proportion(successes: int, trials: int, *, undefined_reason: str) -> dict[str, Any]:
    if trials == 0:
        return {
            "numerator": successes,
            "denominator": trials,
            "value": None,
            "ci95": None,
            "undefined_reason": undefined_reason,
        }
    return {
        "numerator": successes,
        "denominator": trials,
        "value": successes / trials,
        "ci95": _wilson_interval(successes, trials),
        "undefined_reason": None,
    }


def compute_metrics(cases: list[dict[str, Any]], *, respect_coverage: bool) -> dict[str, Any]:
    """Compute binary integrity metrics without hiding excluded cases.

    ``respect_coverage=False`` reproduces the legacy benchmark's conditional
    metrics. ``True`` excludes cases registered MANUAL or NOT_COVERED.
    """
    labels = [case.get("label") for case in cases]
    if any(label not in {"issue", "clean"} for label in labels):
        raise ValueError("Binary metrics require only issue/clean labels.")
    total = len(cases)
    coverage_counts = Counter(case.get("coverage", "SUPPORTED") for case in cases)
    outcome_counts = Counter(case.get("outcome") for case in cases)
    issue_total = sum(label == "issue" for label in labels)
    clean_total = sum(label == "clean" for label in labels)

    eligible = [
        case
        for case in cases
        if case.get("outcome") in _COUNTED_OUTCOMES
        and (
            not respect_coverage
            or case.get("coverage", "SUPPORTED") == "SUPPORTED"
        )
    ]
    tp = sum(case["label"] == "issue" and case["outcome"] == "caught" for case in eligible)
    fn = sum(case["label"] == "issue" and case["outcome"] == "missed" for case in eligible)
    fp = sum(case["label"] == "clean" and case["outcome"] == "false_alarm" for case in eligible)
    tn = sum(case["label"] == "clean" and case["outcome"] == "correct_clean" for case in eligible)

    precision = proportion(tp, tp + fp, undefined_reason="No evaluator-positive cases.")
    recall = proportion(tp, tp + fn, undefined_reason="No evaluated issue cases.")
    fpr = proportion(fp, fp + tn, undefined_reason="No evaluated clean cases.")
    fnr = proportion(fn, fn + tp, undefined_reason="No evaluated issue cases.")
    if precision["value"] is None or recall["value"] is None:
        f1 = {
            "value": None,
            "ci95": None,
            "undefined_reason": "Precision or recall is undefined.",
        }
    elif precision["value"] + recall["value"] == 0:
        f1 = {
            "value": 0.0,
            "ci95": None,
            "undefined_reason": None,
        }
    else:
        f1 = {
            "value": (
                2 * precision["value"] * recall["value"]
                / (precision["value"] + recall["value"])
            ),
            "ci95": None,
            "undefined_reason": None,
        }

    evaluated = len(eligible)
    evaluated_issues = tp + fn
    evaluated_cleans = fp + tn
    def labelled_rate(field: str, absent_reason: str) -> dict[str, Any]:
        values = [
            case[field]
            for case in cases
            if case.get(field) in {"escalated", "not_escalated"}
        ]
        if values:
            return proportion(
                sum(value == "escalated" for value in values),
                len(values),
                undefined_reason=absent_reason,
            )
        return {
            "numerator": 0,
            "denominator": 0,
            "value": None,
            "ci95": None,
            "undefined_reason": absent_reason,
        }

    return {
        "metric_policy": (
            "legacy_outcome_denominator"
            if not respect_coverage
            else "supported_only_denominator"
        ),
        "case_count": total,
        "label_counts": {"issue": issue_total, "clean": clean_total},
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "not_evaluated": {
                "issue": sum(
                    case["label"] == "issue" and case.get("outcome") == "not_evaluated"
                    for case in cases
                ),
                "clean": sum(
                    case["label"] == "clean" and case.get("outcome") == "not_evaluated"
                    for case in cases
                ),
            },
            "not_covered": {
                "issue": sum(
                    case["label"] == "issue"
                    and case.get("coverage") == "NOT_COVERED"
                    for case in cases
                ),
                "clean": sum(
                    case["label"] == "clean"
                    and case.get("coverage") == "NOT_COVERED"
                    for case in cases
                ),
            },
            "manual": {
                "issue": sum(
                    case["label"] == "issue" and case.get("coverage") == "MANUAL"
                    for case in cases
                ),
                "clean": sum(
                    case["label"] == "clean" and case.get("coverage") == "MANUAL"
                    for case in cases
                ),
            },
        },
        "outcome_counts": dict(sorted((str(key), value) for key, value in outcome_counts.items())),
        "coverage_counts": dict(sorted(coverage_counts.items())),
        "metrics": {
            "precision": precision,
            "recall_evaluated": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "false_negative_rate_evaluated": fnr,
            "evaluation_coverage_all_cases": proportion(
                evaluated, total, undefined_reason="Dataset contains no cases."
            ),
            "evaluation_coverage_issues": proportion(
                evaluated_issues,
                issue_total,
                undefined_reason="Dataset contains no issue-labeled cases.",
            ),
            "evaluation_coverage_clean": proportion(
                evaluated_cleans,
                clean_total,
                undefined_reason="Dataset contains no clean-labeled cases.",
            ),
            "coverage_adjusted_issue_detection": proportion(
                tp,
                issue_total,
                undefined_reason="Dataset contains no issue-labeled cases.",
            ),
            "not_evaluated_rate": proportion(
                outcome_counts.get("not_evaluated", 0),
                total,
                undefined_reason="Dataset contains no cases.",
            ),
            "not_covered_rate": proportion(
                coverage_counts.get("NOT_COVERED", 0),
                total,
                undefined_reason="Dataset contains no cases.",
            ),
            "manual_rate": proportion(
                coverage_counts.get("MANUAL", 0),
                total,
                undefined_reason="Dataset contains no cases.",
            ),
            "human_review_action_rate": labelled_rate(
                "review_label",
                "No explicit human review action labels are recorded.",
            ),
            "escalation_rate": labelled_rate(
                "escalation_label",
                "No explicit escalation outcome labels are recorded.",
            ),
        },
        "excluded_from_conditional_metrics": {
            "not_evaluated": outcome_counts.get("not_evaluated", 0),
            "not_covered": coverage_counts.get("NOT_COVERED", 0),
            "manual": coverage_counts.get("MANUAL", 0),
        },
        "interpretation": (
            "Curated fixture results and descriptive Wilson intervals; not a "
            "population accuracy estimate."
        ),
    }


def per_dimension_metrics(
    cases: list[dict[str, Any]], *, respect_coverage: bool
) -> dict[str, Any]:
    dimensions = sorted(
        {dimension for case in cases for dimension in case.get("dimensions", [])}
    )
    result: dict[str, Any] = {}
    for dimension in dimensions:
        rows = [
            {**case, "dimensions": [dimension]}
            for case in cases
            if dimension in case.get("dimensions", [])
            and case.get("label") in {"issue", "clean"}
        ]
        if not rows:
            result[dimension] = {
                "case_count": 0,
                "metrics": None,
                "undefined_reason": "No binary-labeled cases for this dimension.",
            }
            continue
        result[dimension] = compute_metrics(rows, respect_coverage=respect_coverage)
    return result
