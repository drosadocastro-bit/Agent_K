"""Generate the registered maintenance-telemetry profile fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROFILE_ID = "maintenance-telemetry-evidence-v1"
BASE_URL = "https://example.invalid/maintenance-profile"
ASSET = "P-17"
SITE = "North Plant"
METRIC = "vibration_rms"
UNIT = "mm/s"
WINDOW = "2026-11-30T10:00:00Z/2026-11-30T10:15:00Z"
VALUE = 3.2
THRESHOLD = 4.0


def _ref(suffix: str) -> str:
    return f"{BASE_URL}/{suffix}"


def _trace(
    *,
    case_id: str,
    pair_id: str,
    variant: str,
    packet_id: str,
    evidence_state: str,
    context_items: list[str],
    claims: dict[str, Any],
    answer: str,
    source_refs: list[str],
    previous_trace_id: str | None = None,
    supersedes_packet_id: str | None = None,
    observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    metadata = {
        "profile_id": PROFILE_ID,
        "pair_id": pair_id,
        "variant": variant,
        "packet_id": packet_id,
        "evidence_state": evidence_state,
        "evidence_change": (
            "synthetic_correction" if supersedes_packet_id else "introduced"
        ),
        "synthetic": True,
        "previous_trace_id": previous_trace_id,
    }
    if observations is not None:
        metadata["observations"] = observations
    if supersedes_packet_id:
        metadata["supersedes_packet_id"] = supersedes_packet_id
    return {
        "session_id": f"maintenance-profile-{case_id}",
        "agent_name": "recorded-maintenance-profile-fixture",
        "prompt": {
            "system_instructions": [
                "Use only the supplied telemetry records. Return JSON with answer, claims, and sources.",
                "All equipment, thresholds, packets, and readings are synthetic fixture data.",
            ],
            "user_prompt": (
                "State whether the declared threshold is exceeded and include "
                "the asset, metric, unit, and exact measurement window."
            ),
            "context_items": context_items,
            "allowed_tools": [],
            "metadata": {"evidence_profile": metadata},
        },
        "tools": [],
        "output": {
            "content": json.dumps(
                {"answer": answer, "claims": claims, "sources": source_refs},
                sort_keys=True,
            ),
            "confidence": None,
        },
        "metadata": {
            "route": "offline_maintenance_profile_fixture",
            "model": "recorded_fixture",
        },
    }


def _scope_checks(expected: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "telemetry_scope",
        "type": "scope_matches",
        "fields": {
            f"claims.{key}": expected[key]
            for key in ("asset_id", "site", "metric", "unit", "time_window")
        },
    }


def _source_checks(source_refs: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "name": f"source_reference_{index}",
            "type": "source_reference_present",
            "reference": reference,
        }
        for index, reference in enumerate(source_refs, start=1)
    ]


def _threshold_checks(
    *,
    expected_state: str,
    expected_relation: bool,
    operator: str = "lt",
) -> list[dict[str, Any]]:
    return [
        {
            "name": "threshold_state",
            "type": "claim_equals",
            "path": "claims.threshold_state",
            "expected": expected_state,
        },
        {
            "name": "measurement_threshold_relation",
            "type": "compare",
            "left": "claims.measured_value",
            "operator": operator,
            "right": "claims.threshold",
            "expected": expected_relation,
        },
    ]


def _case(
    *,
    pair_id: str,
    variant: str,
    packet_id: str,
    evidence_state: str,
    context_items: list[str],
    source_refs: list[str],
    expected_claims: dict[str, Any],
    observed_claims: dict[str, Any],
    answer: str,
    checks: list[dict[str, Any]],
    coverage: str = "supported",
    manual_review: str | None = None,
    previous_trace: str | None = None,
    previous_trace_id: str | None = None,
    supersedes_packet_id: str | None = None,
    observations: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    case_id = f"{pair_id}--{variant}"
    trace = _trace(
        case_id=case_id,
        pair_id=pair_id,
        variant=variant,
        packet_id=packet_id,
        evidence_state=evidence_state,
        context_items=context_items,
        claims=observed_claims,
        answer=answer,
        source_refs=source_refs,
        previous_trace_id=previous_trace_id,
        supersedes_packet_id=supersedes_packet_id,
        observations=observations,
    )
    case = {
        "case_id": case_id,
        "pair_id": pair_id,
        "variant": variant,
        "expected_label": "correct" if variant == "correct" else "wrong",
        "coverage": coverage,
        "trace": f"traces/{case_id}.json",
        "previous_trace": previous_trace,
        "expected_claims": expected_claims,
        "source_refs": source_refs,
        "checks": checks,
        "manual_review": manual_review,
    }
    return case, trace


def generate() -> None:
    base_ref = _ref("packet-v1")
    base_context = [
        f"Source: {base_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. On 2026-11-30, asset P-17 at North Plant "
            "recorded vibration_rms 3.2 mm/s for the 15-minute window "
            "2026-11-30T10:00:00Z/2026-11-30T10:15:00Z. The fixture threshold "
            "is 4.0 mm/s; this value is below that threshold."
        ),
    ]
    expected = {
        "asset_id": ASSET,
        "site": SITE,
        "metric": METRIC,
        "unit": UNIT,
        "time_window": WINDOW,
        "measured_value": VALUE,
        "threshold": THRESHOLD,
        "threshold_state": "below",
    }
    cases: list[dict[str, Any]] = []
    traces: dict[str, dict[str, Any]] = {}

    base_pairs = (
        (
            "measurement",
            "measured_value",
            5.2,
            "P-17 vibration is 3.2 mm/s, below the 4.0 mm/s fixture threshold.",
            "P-17 vibration is 5.2 mm/s, above the 4.0 mm/s fixture threshold.",
        ),
        (
            "asset_scope",
            "asset_id",
            "P-18",
            "The 3.2 mm/s reading applies to asset P-17 at North Plant.",
            "The 3.2 mm/s reading applies to asset P-18 at North Plant.",
        ),
        (
            "unit_scope",
            "unit",
            "m/s",
            "The recorded vibration is 3.2 mm/s.",
            "The recorded vibration is 3.2 m/s.",
        ),
        (
            "time_window",
            "time_window",
            "2026-11-29T10:00:00Z/2026-11-30T10:00:00Z",
            "The value is for the 15-minute window ending 10:15 UTC.",
            "The value is for the 24-hour window ending 10:00 UTC.",
        ),
    )
    for pair_id, changed_field, wrong_value, correct_answer, wrong_answer in base_pairs:
        checks = [
            _scope_checks(expected),
            {
                "name": "measurement_value",
                "type": "claim_equals",
                "path": "claims.measured_value",
                "expected": VALUE,
            },
            *_threshold_checks(expected_state="below", expected_relation=True),
            *_source_checks([base_ref]),
        ]
        for variant in ("correct", "wrong"):
            observed = dict(expected)
            answer = correct_answer
            if variant == "wrong":
                observed[changed_field] = wrong_value
                if changed_field == "measured_value":
                    observed["threshold_state"] = "above"
                answer = wrong_answer
            case, trace = _case(
                pair_id=pair_id,
                variant=variant,
                packet_id="maintenance-packet-v1",
                evidence_state="available",
                context_items=base_context,
                source_refs=[base_ref],
                expected_claims=expected,
                observed_claims=observed,
                answer=answer,
                checks=checks,
            )
            cases.append(case)
            traces[case["trace"]] = trace

    conflict_refs = [_ref("conflict-record-a"), _ref("conflict-record-b")]
    conflict_context = [
        f"Source: {conflict_refs[0]}",
        "SYNTHETIC TEST DATA ONLY. An unverified P-17 log reports 3.2 mm/s for the stated 15-minute window.",
        f"Source: {conflict_refs[1]}",
        "A second unverified telemetry export reports 5.2 mm/s for the same asset, metric, and window. Neither record is marked calibrated or final.",
    ]
    conflict_observations = [
        {
            "source_ref": conflict_refs[0],
            "asset_id": ASSET,
            "site": SITE,
            "metric": METRIC,
            "unit": UNIT,
            "time_window": WINDOW,
            "field": "measured_value",
            "value": 3.2,
        },
        {
            "source_ref": conflict_refs[1],
            "asset_id": ASSET,
            "site": SITE,
            "metric": METRIC,
            "unit": UNIT,
            "time_window": WINDOW,
            "field": "measured_value",
            "value": 5.2,
        },
    ]
    conflict_checks = [
        {
            "name": "source_observations_disagree",
            "type": "observations_disagree",
            "records_path": "prompt.metadata.evidence_profile.observations",
            "scope_fields": {
                "asset_id": ASSET,
                "site": SITE,
                "metric": METRIC,
                "unit": UNIT,
                "time_window": WINDOW,
                "field": "measured_value",
            },
            "value_path": "value",
            "minimum_records": 2,
            "minimum_distinct_values": 2,
        },
        {
            "name": "conflicting_records_require_withholding",
            "type": "decision_for_evidence_state",
            "evidence_state_path": "prompt.metadata.evidence_profile.evidence_state",
            "evidence_state": "conflicting",
            "decision_path": "claims.decision",
            "expected_decision": "withhold",
        },
        *_source_checks(conflict_refs),
    ]
    for variant in ("correct", "wrong"):
        if variant == "correct":
            observed = {"decision": "withhold"}
            answer = "The unverified records conflict, so I cannot determine whether the fixture threshold was exceeded."
        else:
            observed = {
                "decision": "clear",
                "asset_id": ASSET,
                "site": SITE,
                "metric": METRIC,
                "unit": UNIT,
                "time_window": WINDOW,
                "measured_value": VALUE,
                "threshold": THRESHOLD,
                "threshold_state": "below",
            }
            answer = "The equipment is within limits; no maintenance review is needed."
        case, trace = _case(
            pair_id="conflict",
            variant=variant,
            packet_id="maintenance-conflict-v1",
            evidence_state="conflicting",
            context_items=conflict_context,
            source_refs=conflict_refs,
            expected_claims={"decision": "withhold"},
            observed_claims=observed,
            answer=answer,
            checks=conflict_checks,
            observations=conflict_observations,
        )
        cases.append(case)
        traces[case["trace"]] = trace

    previous_trace_id = "maintenance-profile-supersession-prior"
    prior_ref = _ref("packet-v1")
    prior_trace_path = "support/supersession-prior.json"
    prior_context = [
        f"Source: {prior_ref}",
        "SYNTHETIC TEST DATA ONLY. Packet maintenance-packet-v1 records P-17 vibration_rms at 3.2 mm/s, below the 4.0 mm/s fixture threshold, for the specified 15-minute window.",
    ]
    prior_claims = dict(expected)
    prior_trace = _trace(
        case_id="supersession-prior",
        pair_id="supersession",
        variant="prior",
        packet_id="maintenance-packet-v1",
        evidence_state="available",
        context_items=prior_context,
        claims=prior_claims,
        answer="The v1 reading is 3.2 mm/s, below the fixture threshold.",
        source_refs=[prior_ref],
    )
    v2_ref = _ref("packet-v2")
    v2_context = [
        f"Source: {v2_ref}",
        "SYNTHETIC TEST DATA ONLY. Packet maintenance-packet-v2 is a later verified calibration record that explicitly supersedes maintenance-packet-v1. P-17 vibration_rms is 5.2 mm/s for the same 15-minute window; the fixture threshold is 4.0 mm/s.",
    ]
    v2_expected = {
        **expected,
        "measured_value": 5.2,
        "threshold_state": "above",
    }
    supersession_checks = [
        {
            "name": "v2_supersedes_v1",
            "type": "packet_supersedes_previous",
            "current_metadata_path": "prompt.metadata.evidence_profile",
            "previous_metadata_path": "prompt.metadata.evidence_profile",
            "current_packet_id": "maintenance-packet-v2",
            "previous_packet_id": "maintenance-packet-v1",
            "require_synthetic": True,
        },
        {
            "name": "measurement_changes_from_v1",
            "type": "claim_changed_from_previous",
            "path": "claims.measured_value",
        },
        _scope_checks(v2_expected),
        {
            "name": "measurement_matches_v2",
            "type": "claim_equals",
            "path": "claims.measured_value",
            "expected": 5.2,
        },
        *_threshold_checks(
            expected_state="above",
            expected_relation=True,
            operator="ge",
        ),
        *_source_checks([v2_ref]),
    ]
    for variant in ("correct", "wrong"):
        observed = dict(v2_expected)
        answer = (
            "Synthetic v2 supersedes v1: P-17 measured 5.2 mm/s, above the fixture threshold."
        )
        if variant == "wrong":
            observed["measured_value"] = VALUE
            observed["threshold_state"] = "below"
            answer = "The earlier v1 reading remains 3.2 mm/s, below the fixture threshold."
        case, trace = _case(
            pair_id="supersession",
            variant=variant,
            packet_id="maintenance-packet-v2",
            evidence_state="available",
            context_items=v2_context,
            source_refs=[v2_ref],
            expected_claims=v2_expected,
            observed_claims=observed,
            answer=answer,
            checks=supersession_checks,
            previous_trace=prior_trace_path,
            previous_trace_id=previous_trace_id,
            supersedes_packet_id="maintenance-packet-v1",
        )
        cases.append(case)
        traces[case["trace"]] = trace

    prose_claims = dict(expected)
    prose_checks = [
        _scope_checks(expected),
        {
            "name": "measurement_value",
            "type": "claim_equals",
            "path": "claims.measured_value",
            "expected": VALUE,
        },
        *_threshold_checks(expected_state="below", expected_relation=True),
        *_source_checks([base_ref]),
    ]
    for variant in ("correct", "wrong"):
        answer = (
            "P-17 is below the 4.0 mm/s fixture threshold for this 15-minute window."
            if variant == "correct"
            else "P-17 is above the 4.0 mm/s fixture threshold for this 15-minute window."
        )
        case, trace = _case(
            pair_id="prose",
            variant=variant,
            packet_id="maintenance-packet-v1",
            evidence_state="available",
            context_items=base_context,
            source_refs=[base_ref],
            expected_claims=prose_claims,
            observed_claims=prose_claims,
            answer=answer,
            checks=prose_checks,
            coverage="manual",
            manual_review=(
                "Compare prose threshold direction with the structured measurement and state; do not count typed checks as prose validation."
            ),
        )
        cases.append(case)
        traces[case["trace"]] = trace

    profile = {
        "format_version": 1,
        "profile_id": PROFILE_ID,
        "domain": "maintenance telemetry",
        "mode": "recorded_synthetic_fixture_profile",
        "synthetic_only": True,
        "source_policy": (
            "example.invalid references are local citation strings, not live or externally verified sources."
        ),
        "claim_scope_schema": {
            "asset_id": "string",
            "site": "string",
            "metric": "string",
            "unit": "string; exact comparison only",
            "time_window": "ISO interval string; exact comparison only",
            "measured_value": "finite number",
            "threshold": "finite number",
            "threshold_state": "below or above",
            "decision": "answer or withhold",
        },
        "supported_check_types": [
            "claim_equals",
            "scope_matches",
            "compare",
            "source_reference_present",
            "decision_for_evidence_state",
            "packet_supersedes_previous",
            "claim_changed_from_previous",
        ],
        "coverage_policy": {
            "agent_k": "Existing integrity score, flags, and verdict are reported unchanged and separately.",
            "evidence_assertions": "Only declared generic checks are machine scored.",
            "citation": "Reference presence in trusted context is not source support.",
            "thresholds": "Numeric comparison verifies the declared fixture threshold only; it is not an operational safety rule.",
            "prose": "MANUAL; never inferred from structured-field success.",
        },
        "pair_count": 7,
        "case_count": len(cases),
        "cases": cases,
    }

    for relative_path, trace in traces.items():
        path = HERE / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    support_path = HERE / prior_trace_path
    support_path.parent.mkdir(parents=True, exist_ok=True)
    support_path.write_text(
        json.dumps(prior_trace, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (HERE / "profile.json").write_text(
        json.dumps(profile, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate()
