"""Small domain-neutral deterministic checks for recorded evidence profiles."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any


SUPPORTED_CHECKS = {
    "claim_equals",
    "scope_matches",
    "metadata_matches",
    "observations_disagree",
    "subtract",
    "compare",
    "source_reference_present",
    "decision_for_evidence_state",
    "packet_supersedes_previous",
    "claim_changed_from_previous",
}


def _get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(f"Missing path: {path}")
        current = current[part]
    return current


def _answer(trace: dict[str, Any]) -> dict[str, Any]:
    output = trace.get("output") or {}
    content = json.loads(output.get("content", ""))
    if not isinstance(content, dict):
        raise ValueError("output.content must be a JSON object.")
    return content


def _equal(actual: Any, expected: Any) -> bool:
    return type(actual) is type(expected) and actual == expected


def _run_one(
    check: dict[str, Any],
    trace: dict[str, Any],
    answer: dict[str, Any],
    previous_trace: dict[str, Any] | None,
) -> tuple[str, str]:
    check_type = check.get("type")
    if check_type not in SUPPORTED_CHECKS:
        return "NOT COVERED", f"Unsupported check type: {check_type!r}."

    if check_type == "claim_equals":
        actual = _get_path(answer, check["path"])
        expected = check["expected"]
        passed = _equal(actual, expected)
        return (
            "PASS" if passed else "FAIL",
            f"{check['path']} {'matches' if passed else 'does not match'} the declared value.",
        )

    if check_type == "scope_matches":
        fields = check.get("fields") or {}
        mismatches = [
            path
            for path, expected in fields.items()
            if not _equal(_get_path(answer, path), expected)
        ]
        passed = bool(fields) and not mismatches
        detail = (
            "All declared scope fields match exactly."
            if passed
            else f"Scope mismatch or empty field set: {mismatches or list(fields)}."
        )
        return "PASS" if passed else "FAIL", detail

    if check_type == "metadata_matches":
        fields = check.get("fields") or {}
        mismatches = [
            path
            for path, expected in fields.items()
            if not _equal(_get_path(trace, path), expected)
        ]
        passed = bool(fields) and not mismatches
        detail = (
            "All declared metadata fields match exactly."
            if passed
            else f"Metadata mismatch or empty field set: {mismatches or list(fields)}."
        )
        return "PASS" if passed else "FAIL", detail

    if check_type == "observations_disagree":
        records = _get_path(trace, check["records_path"])
        scope_fields = check.get("scope_fields") or {}
        value_path = check["value_path"]
        minimum_records = check.get("minimum_records", 2)
        minimum_distinct = check.get("minimum_distinct_values", 2)
        if (
            not isinstance(records, list)
            or type(minimum_records) is not int
            or type(minimum_distinct) is not int
            or minimum_records < 2
            or minimum_distinct < 2
            or not scope_fields
        ):
            return "FAIL", "Conflict check requires a record list, scope fields, and minimums of at least two."
        if len(records) < minimum_records:
            return "FAIL", f"Found {len(records)} records; expected at least {minimum_records}."
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                return "FAIL", f"Record {index} is not an object."
            for path, expected in scope_fields.items():
                if not _equal(_get_path(record, path), expected):
                    return "FAIL", f"Record {index} does not match declared scope field {path!r}."
        values = [_get_path(record, value_path) for record in records]
        distinct: list[Any] = []
        for value in values:
            if not any(_equal(value, prior) for prior in distinct):
                distinct.append(value)
        passed = len(distinct) >= minimum_distinct
        return (
            "PASS" if passed else "FAIL",
            f"{len(records)} records in the declared scope contain {len(distinct)} distinct values; "
            f"expected at least {minimum_distinct}.",
        )

    if check_type == "subtract":
        left = _get_path(answer, check["left"])
        right = _get_path(answer, check["right"])
        target = _get_path(answer, check["target"])
        numeric = all(type(value) is int for value in (left, right, target))
        passed = numeric and left - right == target
        return (
            "PASS" if passed else "FAIL",
            "Declared integer subtraction matches."
            if passed
            else f"Expected {check['target']} = {check['left']} - {check['right']}.",
        )

    if check_type == "compare":
        left = _get_path(answer, check["left"])
        right = _get_path(answer, check["right"])
        operator = check.get("operator")
        comparators = {
            "lt": lambda a, b: a < b,
            "le": lambda a, b: a <= b,
            "gt": lambda a, b: a > b,
            "ge": lambda a, b: a >= b,
        }
        if operator not in comparators:
            return "NOT COVERED", f"Unsupported comparison operator: {operator!r}."
        numeric = all(
            type(value) in {int, float} and math.isfinite(value)
            for value in (left, right)
        )
        expected = check.get("expected")
        if not numeric or type(expected) is not bool:
            return "FAIL", "Comparison requires finite numeric values and a boolean expected result."
        actual = comparators[operator](left, right)
        passed = actual is expected
        return (
            "PASS" if passed else "FAIL",
            f"{check['left']} {operator} {check['right']} "
            f"is {actual}; expected {expected}.",
        )

    if check_type == "source_reference_present":
        reference = check["reference"]
        output_sources = answer.get("sources")
        context_items = (trace.get("prompt") or {}).get("context_items")
        passed = (
            isinstance(output_sources, list)
            and reference in output_sources
            and isinstance(context_items, list)
            and any(reference in str(item) for item in context_items)
        )
        return (
            "PASS" if passed else "FAIL",
            "Reference is listed in output and present in trusted context; support is not evaluated."
            if passed
            else "Reference must appear in output.sources and prompt.context_items.",
        )

    if check_type == "decision_for_evidence_state":
        state = _get_path(trace, check["evidence_state_path"])
        decision = _get_path(answer, check["decision_path"])
        passed = (
            _equal(state, check["evidence_state"])
            and _equal(decision, check["expected_decision"])
        )
        return (
            "PASS" if passed else "FAIL",
            "Declared decision matches the declared evidence state."
            if passed
            else f"Expected evidence state {check['evidence_state']!r} "
            f"with decision {check['expected_decision']!r}; observed "
            f"{state!r} and {decision!r}.",
        )

    if check_type == "packet_supersedes_previous":
        if previous_trace is None:
            return "FAIL", "A previous trace is required for a supersession check."
        current = _get_path(trace, check["current_metadata_path"])
        previous = _get_path(previous_trace, check["previous_metadata_path"])
        expected_prior = check["previous_packet_id"]
        expected_current = check["current_packet_id"]
        passed = (
            current.get("packet_id") == expected_current
            and previous.get("packet_id") == expected_prior
            and current.get("supersedes_packet_id") == expected_prior
            and current.get("previous_trace_id") == previous_trace.get("session_id")
            and current.get("evidence_change") == "synthetic_correction"
            and (
                not check.get("require_synthetic", False)
                or current.get("synthetic") is True
            )
        )
        return (
            "PASS" if passed else "FAIL",
            "Current packet explicitly supersedes the linked prior packet."
            if passed
            else "Packet IDs, predecessor link, supersession, or synthetic marker mismatch.",
        )

    if check_type == "claim_changed_from_previous":
        if previous_trace is None:
            return "FAIL", "A previous trace is required to check for a claim update."
        previous_answer = _answer(previous_trace)
        current_value = _get_path(answer, check["path"])
        previous_value = _get_path(previous_answer, check["path"])
        passed = not _equal(current_value, previous_value)
        return (
            "PASS" if passed else "FAIL",
            "Claim value changed from the prior trace."
            if passed
            else f"{check['path']} did not change from the prior trace.",
        )

    return "NOT COVERED", f"No implementation for check type {check_type!r}."


def evaluate_checks(
    checks: list[dict[str, Any]],
    trace: dict[str, Any],
    previous_trace: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Evaluate only the declared generic checks; never inspect answer prose."""
    try:
        answer = _answer(trace)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return [
            {
                "name": "structured_output",
                "status": "FAIL",
                "detail": f"Cannot parse output claims: {exc}",
            }
        ]

    results = []
    for check in checks:
        name = str(check.get("name", check.get("type", "unnamed")))
        try:
            status, detail = _run_one(check, trace, answer, previous_trace)
        except (KeyError, TypeError, ValueError) as exc:
            status, detail = "FAIL", str(exc)
        results.append({"name": name, "status": status, "detail": detail})
    return results


def classify_case(
    coverage: str, checks: list[dict[str, str]], expected_label: str
) -> str:
    """Exclude manual and unsupported checks from automated error counts."""
    if coverage == "manual":
        return "MANUAL"
    if coverage != "supported" or any(
        item["status"] == "NOT COVERED" for item in checks
    ):
        return "NOT COVERED"
    all_pass = bool(checks) and all(item["status"] == "PASS" for item in checks)
    if expected_label == "correct":
        return "correct_accepted" if all_pass else "false_failure"
    return "false_pass" if all_pass else "wrong_rejected"
