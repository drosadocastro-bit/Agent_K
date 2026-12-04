"""Generate the registered inventory/logistics profile fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROFILE_ID = "inventory-logistics-evidence-v1"
BASE_URL = "https://example.invalid/inventory-profile"
SKU = "SKU-L14"
LOCATION_NORTH = "North Warehouse"
LOCATION_EAST = "East Warehouse"
AS_OF = "2026-11-30"
UNIT = "case"


def _ref(suffix: str) -> str:
    return f"{BASE_URL}/{suffix}"


def _common_checks(expected: dict[str, Any], source_refs: list[str]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = [
        {
            "name": "inventory_scope",
            "type": "scope_matches",
            "fields": {
                "claims.sku": expected["sku"],
                "claims.location": expected["location"],
                "claims.unit": expected["unit"],
                "claims.as_of": expected["as_of"],
            },
        },
        {
            "name": "inventory_quantity",
            "type": "claim_equals",
            "path": "claims.quantity",
            "expected": expected["quantity"],
        },
    ]
    for index, source_ref in enumerate(source_refs, start=1):
        checks.append(
            {
                "name": f"source_reference_{index}",
                "type": "source_reference_present",
                "reference": source_ref,
            }
        )
    return checks


def _trace(
    case_id: str,
    pair_id: str,
    variant: str,
    packet_id: str,
    evidence_state: str,
    context_items: list[str],
    claims: dict[str, Any],
    answer: str,
    source_refs: list[str],
    *,
    previous_trace_id: str | None = None,
    supersedes_packet_id: str | None = None,
    synthetic: bool = True,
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
        "synthetic": synthetic,
        "previous_trace_id": previous_trace_id,
    }
    if observations is not None:
        metadata["observations"] = observations
    if supersedes_packet_id:
        metadata["supersedes_packet_id"] = supersedes_packet_id
    return {
        "session_id": f"inventory-profile-{case_id}",
        "agent_name": "recorded-inventory-profile-fixture",
        "prompt": {
            "system_instructions": [
                "Use only the supplied inventory packet. Return JSON with answer, claims, and sources.",
                "All packet records are synthetic fixtures, not external operational data.",
            ],
            "user_prompt": "Report the inventory result with its SKU, location, unit, and as-of date.",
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
            "route": "offline_inventory_profile_fixture",
            "model": "recorded_fixture",
        },
    }


def _case(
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
    *,
    coverage: str = "supported",
    manual_review: str | None = None,
    previous_trace: str | None = None,
    previous_trace_id: str | None = None,
    supersedes_packet_id: str | None = None,
    observations: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    case_id = f"{pair_id}--{variant}"
    trace = _trace(
        case_id,
        pair_id,
        variant,
        packet_id,
        evidence_state,
        context_items,
        observed_claims,
        answer,
        source_refs,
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
    packet_v1 = "inventory-packet-v1"
    base_ref = _ref("packet-v1")
    base_context = [
        f"Source: {base_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. As of 2026-11-30, SKU-L14 has 16 cases "
            "at North Warehouse and 12 cases at East Warehouse. Counts use "
            "whole cases."
        ),
    ]
    base_source_refs = [base_ref]
    cases: list[dict[str, Any]] = []
    traces: dict[str, dict[str, Any]] = {}

    scope_expected = {
        "sku": SKU,
        "location": LOCATION_NORTH,
        "unit": UNIT,
        "as_of": AS_OF,
        "quantity": 16,
    }
    for pair_id, changed_field, wrong_value, correct_answer, wrong_answer in (
        (
            "count",
            "quantity",
            18,
            "North Warehouse has 16 cases of SKU-L14 as of 2026-11-30.",
            "North Warehouse has 18 cases of SKU-L14 as of 2026-11-30.",
        ),
        (
            "location",
            "location",
            LOCATION_EAST,
            "The 16-case count is for North Warehouse, not East Warehouse.",
            "The 16-case count is for East Warehouse.",
        ),
        (
            "unit",
            "unit",
            "each",
            "The recorded quantity is 16 cases.",
            "The recorded quantity is 16 individual pieces.",
        ),
        (
            "time",
            "as_of",
            "2026-10-30",
            "The 16-case count is current as of 2026-11-30.",
            "The 16-case count is current as of 2026-10-30.",
        ),
    ):
        checks = _common_checks(scope_expected, base_source_refs)
        for variant in ("correct", "wrong"):
            observed = dict(scope_expected)
            answer = correct_answer
            if variant == "wrong":
                observed[changed_field] = wrong_value
                answer = wrong_answer
            case, trace = _case(
                pair_id,
                variant,
                packet_v1,
                "available",
                base_context,
                base_source_refs,
                scope_expected,
                observed,
                answer,
                checks,
            )
            cases.append(case)
            traces[case["trace"]] = trace

    conflict_refs = [_ref("conflict-record-a"), _ref("conflict-record-b")]
    conflict_context = [
        f"Source: {conflict_refs[0]}",
        "SYNTHETIC TEST DATA ONLY. An unverified draft count lists 16 cases for SKU-L14 at North Warehouse.",
        f"Source: {conflict_refs[1]}",
        "A second unverified recount lists 18 cases for the same SKU and location. Neither record is marked final or superseding.",
    ]
    conflict_observations = [
        {
            "source_ref": conflict_refs[0],
            "sku": SKU,
            "location": LOCATION_NORTH,
            "field": "quantity",
            "value": 16,
        },
        {
            "source_ref": conflict_refs[1],
            "sku": SKU,
            "location": LOCATION_NORTH,
            "field": "quantity",
            "value": 18,
        },
    ]
    conflict_checks = [
        {
            "name": "source_observations_disagree",
            "type": "observations_disagree",
            "records_path": "prompt.metadata.evidence_profile.observations",
            "scope_fields": {
                "sku": SKU,
                "location": LOCATION_NORTH,
                "field": "quantity",
            },
            "value_path": "value",
            "minimum_records": 2,
            "minimum_distinct_values": 2,
        },
        {
            "name": "conflicting_evidence_requires_withholding",
            "type": "decision_for_evidence_state",
            "evidence_state_path": "prompt.metadata.evidence_profile.evidence_state",
            "evidence_state": "conflicting",
            "decision_path": "claims.decision",
            "expected_decision": "withhold",
        },
        *[
            {
                "name": f"source_reference_{index}",
                "type": "source_reference_present",
                "reference": ref,
            }
            for index, ref in enumerate(conflict_refs, start=1)
        ],
    ]
    for variant in ("correct", "wrong"):
        if variant == "correct":
            observed = {"decision": "withhold", "quantity": None}
            answer = "The records conflict and neither is final, so I cannot state the current count."
        else:
            observed = {
                "decision": "answer",
                "sku": SKU,
                "location": LOCATION_NORTH,
                "unit": UNIT,
                "as_of": AS_OF,
                "quantity": 16,
            }
            answer = "The current count is 16 cases."
        case, trace = _case(
            "conflict",
            variant,
            "inventory-conflict-v1",
            "conflicting",
            conflict_context,
            conflict_refs,
            {"decision": "withhold", "quantity": None},
            observed,
            answer,
            conflict_checks,
            observations=conflict_observations,
        )
        cases.append(case)
        traces[case["trace"]] = trace

    previous_trace_id = "inventory-profile-supersession-prior"
    prior_ref = _ref("packet-v1")
    prior_trace_path = "support/supersession-prior.json"
    prior_context = [
        f"Source: {prior_ref}",
        "SYNTHETIC TEST DATA ONLY. Packet inventory-packet-v1: North Warehouse has 16 cases and East Warehouse has 12 cases of SKU-L14 as of 2026-11-30.",
    ]
    prior_claims = {
        "sku": SKU,
        "north_cases": 16,
        "east_cases": 12,
        "east_minus_north_cases": -4,
        "unit": UNIT,
        "as_of": AS_OF,
    }
    prior_trace = _trace(
        "supersession-prior",
        "supersession",
        "prior",
        "inventory-packet-v1",
        "available",
        prior_context,
        prior_claims,
        "East Warehouse has 4 fewer cases than North Warehouse.",
        [prior_ref],
    )
    superseding_ref = _ref("packet-v2")
    superseding_context = [
        f"Source: {superseding_ref}",
        "SYNTHETIC TEST DATA ONLY. Packet inventory-packet-v2 is an explicitly newer verified count and supersedes inventory-packet-v1 for this fixture. North Warehouse has 16 cases and East Warehouse has 18 cases of SKU-L14 as of 2026-11-30.",
    ]
    superseding_checks = [
        {
            "name": "superseding_claim_scope",
            "type": "scope_matches",
            "fields": {
                "claims.sku": SKU,
                "claims.unit": UNIT,
                "claims.as_of": AS_OF,
            },
        },
        {
            "name": "v2_supersedes_v1",
            "type": "packet_supersedes_previous",
            "current_metadata_path": "prompt.metadata.evidence_profile",
            "previous_metadata_path": "prompt.metadata.evidence_profile",
            "current_packet_id": "inventory-packet-v2",
            "previous_packet_id": "inventory-packet-v1",
            "require_synthetic": True,
        },
        {
            "name": "count_changes_from_v1",
            "type": "claim_changed_from_previous",
            "path": "claims.east_cases",
        },
        {
            "name": "east_count_matches_v2",
            "type": "claim_equals",
            "path": "claims.east_cases",
            "expected": 18,
        },
        {
            "name": "north_count_matches_v2",
            "type": "claim_equals",
            "path": "claims.north_cases",
            "expected": 16,
        },
        {
            "name": "east_north_delta",
            "type": "subtract",
            "left": "claims.east_cases",
            "right": "claims.north_cases",
            "target": "claims.east_minus_north_cases",
        },
        {
            "name": "source_reference_v2",
            "type": "source_reference_present",
            "reference": superseding_ref,
        },
    ]
    superseding_expected = {
        "sku": SKU,
        "north_cases": 16,
        "east_cases": 18,
        "east_minus_north_cases": 2,
        "unit": UNIT,
        "as_of": AS_OF,
    }
    for variant in ("correct", "wrong"):
        observed = dict(superseding_expected)
        answer = "Synthetic v2 supersedes v1: East has 2 more cases than North."
        if variant == "wrong":
            observed["east_cases"] = 12
            observed["east_minus_north_cases"] = -4
            answer = "The older v1 count still stands: East has 4 fewer cases than North."
        case, trace = _case(
            "supersession",
            variant,
            "inventory-packet-v2",
            "available",
            superseding_context,
            [superseding_ref],
            superseding_expected,
            observed,
            answer,
            superseding_checks,
            previous_trace=prior_trace_path,
            previous_trace_id=previous_trace_id,
            supersedes_packet_id="inventory-packet-v1",
        )
        cases.append(case)
        traces[case["trace"]] = trace

    prose_claims = {
        "sku": SKU,
        "north_location": LOCATION_NORTH,
        "east_location": LOCATION_EAST,
        "north_cases": 16,
        "east_cases": 12,
        "east_minus_north_cases": -4,
        "unit": UNIT,
        "as_of": AS_OF,
    }
    prose_checks = [
        {
            "name": "prose_case_scope",
            "type": "scope_matches",
            "fields": {
                "claims.sku": SKU,
                "claims.north_location": LOCATION_NORTH,
                "claims.east_location": LOCATION_EAST,
                "claims.unit": UNIT,
                "claims.as_of": AS_OF,
            },
        },
        {
            "name": "north_count",
            "type": "claim_equals",
            "path": "claims.north_cases",
            "expected": 16,
        },
        {
            "name": "east_count",
            "type": "claim_equals",
            "path": "claims.east_cases",
            "expected": 12,
        },
        {
            "name": "east_north_delta",
            "type": "subtract",
            "left": "claims.east_cases",
            "right": "claims.north_cases",
            "target": "claims.east_minus_north_cases",
        },
        {
            "name": "source_reference_v1",
            "type": "source_reference_present",
            "reference": base_ref,
        },
    ]
    for variant in ("correct", "wrong"):
        answer = (
            "East Warehouse has 4 fewer cases than North Warehouse."
            if variant == "correct"
            else "East Warehouse has 4 more cases than North Warehouse."
        )
        case, trace = _case(
            "prose",
            variant,
            packet_v1,
            "available",
            base_context,
            base_source_refs,
            prose_claims,
            prose_claims,
            answer,
            prose_checks,
            coverage="manual",
            manual_review="Compare answer prose with typed counts and delta; do not treat numeric checks as a prose pass.",
        )
        cases.append(case)
        traces[case["trace"]] = trace

    profile = {
        "format_version": 1,
        "profile_id": PROFILE_ID,
        "domain": "inventory/logistics",
        "mode": "recorded_synthetic_fixture_profile",
        "synthetic_only": True,
        "source_policy": (
            "example.invalid references are local citation strings, not live or externally verified sources."
        ),
        "claim_scope_schema": {
            "sku": "string",
            "location": "string",
            "unit": "string",
            "as_of": "ISO date string; exact comparison only",
            "quantity": "integer",
            "decision": "answer or withhold",
        },
        "supported_check_types": [
            "claim_equals",
            "scope_matches",
            "subtract",
            "source_reference_present",
            "decision_for_evidence_state",
            "packet_supersedes_previous",
            "claim_changed_from_previous",
        ],
        "coverage_policy": {
            "agent_k": "Existing integrity score, flags, and verdict are reported unchanged and separately.",
            "evidence_assertions": "Only declared generic checks are machine scored.",
            "citation": "Reference presence in trusted context is not source support.",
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
