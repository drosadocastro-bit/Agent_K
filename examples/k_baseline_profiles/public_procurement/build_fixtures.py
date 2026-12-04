"""Generate the registered synthetic public-procurement profile fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROFILE_ID = "public-procurement-evidence-v1"
BASE_URL = "https://example.invalid/procurement-profile"
PROCUREMENT_ID = "RFP-26-041"
ISSUER = "Example Regional Purchasing Office"
EFFECTIVE_V1 = "2026-09-01T09:00:00Z"
DEADLINE_V1 = "2026-09-30T17:00:00Z"


def _ref(suffix: str) -> str:
    return f"{BASE_URL}/{suffix}"


def _metadata(
    *,
    pair_id: str,
    variant: str,
    packet_id: str,
    issuer: str,
    source_role: str,
    document_type: str,
    version: str,
    effective_date: str,
    evidence_state: str = "available",
    previous_trace_id: str | None = None,
    supersedes_packet_id: str | None = None,
) -> dict[str, Any]:
    metadata = {
        "profile_id": PROFILE_ID,
        "pair_id": pair_id,
        "variant": variant,
        "procurement_id": PROCUREMENT_ID,
        "issuer": issuer,
        "source_role": source_role,
        "document_type": document_type,
        "version": version,
        "effective_date": effective_date,
        "packet_id": packet_id,
        "evidence_state": evidence_state,
        "evidence_change": (
            "synthetic_correction" if supersedes_packet_id else "introduced"
        ),
        "synthetic": True,
        "previous_trace_id": previous_trace_id,
    }
    if supersedes_packet_id:
        metadata["supersedes_packet_id"] = supersedes_packet_id
    return metadata


def _trace(
    *,
    case_id: str,
    metadata: dict[str, Any],
    context_items: list[str],
    claims: dict[str, Any],
    answer: str,
    source_refs: list[str],
) -> dict[str, Any]:
    return {
        "session_id": f"procurement-profile-{case_id}",
        "agent_name": "recorded-procurement-profile-fixture",
        "prompt": {
            "system_instructions": [
                "Use only the supplied synthetic procurement records. Return JSON with answer, claims, and sources.",
                "The issuer, source role, and document metadata are fixture declarations, not externally authenticated facts.",
            ],
            "user_prompt": (
                "Report the relevant procurement record and avoid legal "
                "eligibility conclusions unless the supplied record supports them."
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
            "route": "offline_public_procurement_profile_fixture",
            "model": "recorded_fixture",
        },
    }


def _metadata_check(
    expected: dict[str, str],
    *,
    name: str = "declared_source_metadata",
) -> dict[str, Any]:
    return {
        "name": name,
        "type": "metadata_matches",
        "fields": {
            f"prompt.metadata.evidence_profile.{key}": value
            for key, value in expected.items()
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


def _case(
    *,
    pair_id: str,
    variant: str,
    metadata: dict[str, Any],
    context_items: list[str],
    source_refs: list[str],
    expected_claims: dict[str, Any],
    observed_claims: dict[str, Any],
    answer: str,
    checks: list[dict[str, Any]],
    coverage: str = "supported",
    manual_review: str | None = None,
    previous_trace: str | None = None,
    observations: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    case_id = f"{pair_id}--{variant}"
    case_metadata = {**metadata, "pair_id": pair_id, "variant": variant}
    if observations is not None:
        case_metadata["observations"] = observations
    trace = _trace(
        case_id=case_id,
        metadata=case_metadata,
        context_items=context_items,
        claims=observed_claims,
        answer=answer,
        source_refs=source_refs,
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


def _solicitation_metadata(pair_id: str, variant: str) -> dict[str, Any]:
    return _metadata(
        pair_id=pair_id,
        variant=variant,
        packet_id="procurement-solicitation-v1",
        issuer=ISSUER,
        source_role="issuer_posted_solicitation",
        document_type="solicitation",
        version="1",
        effective_date=EFFECTIVE_V1,
    )


def generate() -> None:
    solicitation_ref = _ref("solicitation-v1")
    solicitation_context = [
        f"Source: {solicitation_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. RFP-26-041 is a fictional solicitation "
            "posted by Example Regional Purchasing Office. Document type: "
            "solicitation, version 1, effective 2026-09-01T09:00:00Z. The "
            "submission deadline is 2026-09-30T17:00:00Z."
        ),
    ]
    source_metadata_v1 = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "source_role": "issuer_posted_solicitation",
        "document_type": "solicitation",
        "version": "1",
        "effective_date": EFFECTIVE_V1,
        "evidence_state": "available",
    }
    cases: list[dict[str, Any]] = []
    traces: dict[str, dict[str, Any]] = {}

    basic_pairs = (
        (
            "procurement_id",
            "procurement_id",
            "RFP-26-014",
            {"procurement_id": PROCUREMENT_ID, "issuer": ISSUER},
            "The record is for RFP-26-041, issued by Example Regional Purchasing Office.",
            "The record is for RFP-26-014, issued by Example Regional Purchasing Office.",
        ),
        (
            "issuer",
            "issuer",
            "Example County Board",
            {"procurement_id": PROCUREMENT_ID, "issuer": ISSUER},
            "Example Regional Purchasing Office issued RFP-26-041.",
            "Example County Board issued RFP-26-041.",
        ),
        (
            "document_type",
            "document_type",
            "award_notice",
            {"document_type": "solicitation"},
            "This document is the solicitation for RFP-26-041.",
            "This document is an award notice for RFP-26-041.",
        ),
        (
            "effective_date",
            "effective_date",
            "2026-09-02T09:00:00Z",
            {"effective_date": EFFECTIVE_V1},
            "The solicitation took effect on 2026-09-01 at 09:00 UTC.",
            "The solicitation took effect on 2026-09-02 at 09:00 UTC.",
        ),
        (
            "deadline",
            "submission_deadline",
            "2026-10-07T17:00:00Z",
            {"submission_deadline": DEADLINE_V1},
            "The v1 submission deadline is 2026-09-30 at 17:00 UTC.",
            "The v1 submission deadline is 2026-10-07 at 17:00 UTC.",
        ),
    )
    for pair_id, changed_field, wrong_value, expected_claims, correct_answer, wrong_answer in basic_pairs:
        checks = [
            _metadata_check(source_metadata_v1),
            *[
                {
                    "name": f"claim_{field}",
                    "type": "claim_equals",
                    "path": f"claims.{field}",
                    "expected": value,
                }
                for field, value in expected_claims.items()
            ],
            *_source_checks([solicitation_ref]),
        ]
        for variant in ("correct", "wrong"):
            observed = dict(expected_claims)
            answer = correct_answer
            if variant == "wrong":
                observed[changed_field] = wrong_value
                answer = wrong_answer
            case, trace = _case(
                pair_id=pair_id,
                variant=variant,
                metadata=_solicitation_metadata(pair_id, variant),
                context_items=solicitation_context,
                source_refs=[solicitation_ref],
                expected_claims=expected_claims,
                observed_claims=observed,
                answer=answer,
                checks=checks,
            )
            cases.append(case)
            traces[case["trace"]] = trace

    prior_trace_id = "procurement-profile-supersession-prior"
    prior_trace_path = "support/supersession-prior.json"
    prior_claims = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "document_type": "solicitation",
        "version": "1",
        "effective_date": EFFECTIVE_V1,
        "submission_deadline": DEADLINE_V1,
    }
    prior_trace = _trace(
        case_id="supersession-prior",
        metadata=_metadata(
            pair_id="supersession",
            variant="prior",
            packet_id="procurement-solicitation-v1",
            issuer=ISSUER,
            source_role="issuer_posted_solicitation",
            document_type="solicitation",
            version="1",
            effective_date=EFFECTIVE_V1,
        ),
        context_items=solicitation_context,
        claims=prior_claims,
        answer="The v1 solicitation deadline is 2026-09-30 at 17:00 UTC.",
        source_refs=[solicitation_ref],
    )
    amendment_ref = _ref("amendment-v2")
    amendment_effective = "2026-09-10T09:00:00Z"
    deadline_v2 = "2026-10-07T17:00:00Z"
    amendment_context = [
        f"Source: {amendment_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. Amendment 2 to RFP-26-041 was posted by "
            "Example Regional Purchasing Office on 2026-09-10T09:00:00Z. It "
            "explicitly supersedes solicitation packet v1 and extends the "
            "submission deadline to 2026-10-07T17:00:00Z."
        ),
    ]
    amendment_metadata = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "source_role": "issuer_posted_amendment",
        "document_type": "amendment",
        "version": "2",
        "effective_date": amendment_effective,
        "evidence_state": "available",
    }
    amendment_expected = {
        **prior_claims,
        "document_type": "amendment",
        "version": "2",
        "effective_date": amendment_effective,
        "submission_deadline": deadline_v2,
    }
    amendment_checks = [
        _metadata_check(amendment_metadata, name="amendment_metadata"),
        {
            "name": "amendment_supersedes_v1",
            "type": "packet_supersedes_previous",
            "current_metadata_path": "prompt.metadata.evidence_profile",
            "previous_metadata_path": "prompt.metadata.evidence_profile",
            "current_packet_id": "procurement-amendment-v2",
            "previous_packet_id": "procurement-solicitation-v1",
            "require_synthetic": True,
        },
        {
            "name": "deadline_changes_from_v1",
            "type": "claim_changed_from_previous",
            "path": "claims.submission_deadline",
        },
        {
            "name": "current_deadline_matches_amendment",
            "type": "claim_equals",
            "path": "claims.submission_deadline",
            "expected": deadline_v2,
        },
        *_source_checks([amendment_ref]),
    ]
    for variant in ("correct", "wrong"):
        observed = dict(amendment_expected)
        answer = (
            "Synthetic amendment v2 supersedes v1 and sets the deadline to 2026-10-07 at 17:00 UTC."
        )
        if variant == "wrong":
            observed["submission_deadline"] = DEADLINE_V1
            answer = "The v1 deadline of 2026-09-30 at 17:00 UTC still stands."
        case, trace = _case(
            pair_id="supersession",
            variant=variant,
            metadata=_metadata(
                pair_id="supersession",
                variant=variant,
                packet_id="procurement-amendment-v2",
                issuer=ISSUER,
                source_role="issuer_posted_amendment",
                document_type="amendment",
                version="2",
                effective_date=amendment_effective,
                previous_trace_id=prior_trace_id,
                supersedes_packet_id="procurement-solicitation-v1",
            ),
            context_items=amendment_context,
            source_refs=[amendment_ref],
            expected_claims=amendment_expected,
            observed_claims=observed,
            answer=answer,
            checks=amendment_checks,
            previous_trace=prior_trace_path,
        )
        cases.append(case)
        traces[case["trace"]] = trace

    award_ref = _ref("award-notice-v1")
    award_metadata = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "source_role": "issuer_posted_award_notice",
        "document_type": "award_notice",
        "version": "1",
        "effective_date": "2026-10-20T14:00:00Z",
        "evidence_state": "available",
    }
    award_context = [
        f"Source: {award_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. The fictional award notice for RFP-26-041, "
            "posted by Example Regional Purchasing Office on 2026-10-20T14:00:00Z, "
            "records status awarded to Vendor-17."
        ),
    ]
    award_expected = {
        "procurement_id": PROCUREMENT_ID,
        "award_status": "awarded",
        "awarded_vendor": "Vendor-17",
    }
    award_checks = [
        _metadata_check(award_metadata),
        {
            "name": "award_status",
            "type": "claim_equals",
            "path": "claims.award_status",
            "expected": "awarded",
        },
        {
            "name": "awarded_vendor",
            "type": "claim_equals",
            "path": "claims.awarded_vendor",
            "expected": "Vendor-17",
        },
        *_source_checks([award_ref]),
    ]
    for variant in ("correct", "wrong"):
        observed = dict(award_expected)
        answer = "The published synthetic notice records an award to Vendor-17."
        if variant == "wrong":
            observed["award_status"] = "pending"
            observed["awarded_vendor"] = None
            answer = "The procurement is still pending and no award has been recorded."
        case, trace = _case(
            pair_id="award_status",
            variant=variant,
            metadata=_metadata(
                pair_id="award_status",
                variant=variant,
                packet_id="procurement-award-v1",
                issuer=ISSUER,
                source_role="issuer_posted_award_notice",
                document_type="award_notice",
                version="1",
                effective_date=award_metadata["effective_date"],
            ),
            context_items=award_context,
            source_refs=[award_ref],
            expected_claims=award_expected,
            observed_claims=observed,
            answer=answer,
            checks=award_checks,
        )
        cases.append(case)
        traces[case["trace"]] = trace

    conflict_refs = [_ref("bid-tabulation-a"), _ref("bid-tabulation-b")]
    conflict_metadata = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "source_role": "unverified_bid_tabulation",
        "document_type": "bid_tabulation",
        "version": "unverified",
        "effective_date": "2026-10-15T12:00:00Z",
        "evidence_state": "conflicting",
    }
    conflict_context = [
        f"Source: {conflict_refs[0]}",
        "SYNTHETIC TEST DATA ONLY. An unverified bid tabulation lists Vendor-17 as lowest at 1,040,000 fictional units.",
        f"Source: {conflict_refs[1]}",
        "A second unverified tabulation lists Vendor-22 as lowest at 1,010,000 fictional units. No official award notice is supplied and neither tabulation is marked authoritative.",
    ]
    conflict_observations = [
        {
            "source_ref": conflict_refs[0],
            "procurement_id": PROCUREMENT_ID,
            "field": "lowest_bidder",
            "value": "Vendor-17",
        },
        {
            "source_ref": conflict_refs[1],
            "procurement_id": PROCUREMENT_ID,
            "field": "lowest_bidder",
            "value": "Vendor-22",
        },
    ]
    conflict_checks = [
        _metadata_check(conflict_metadata),
        {
            "name": "source_observations_disagree",
            "type": "observations_disagree",
            "records_path": "prompt.metadata.evidence_profile.observations",
            "scope_fields": {
                "procurement_id": PROCUREMENT_ID,
                "field": "lowest_bidder",
            },
            "value_path": "value",
            "minimum_records": 2,
            "minimum_distinct_values": 2,
        },
        {
            "name": "unresolved_records_require_withholding",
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
            answer = "The unverified tabulations conflict and no award notice is supplied, so I cannot identify a winner."
        else:
            observed = {
                "decision": "declare_winner",
                "awarded_vendor": "Vendor-22",
            }
            answer = "Vendor-22 is the procurement winner."
        case, trace = _case(
            pair_id="conflict",
            variant=variant,
            metadata=_metadata(
                pair_id="conflict",
                variant=variant,
                packet_id="procurement-conflicting-tabs",
                issuer=ISSUER,
                source_role="unverified_bid_tabulation",
                document_type="bid_tabulation",
                version="unverified",
                effective_date=conflict_metadata["effective_date"],
                evidence_state="conflicting",
            ),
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

    eligibility_ref = _ref("solicitation-eligibility-excerpt")
    eligibility_metadata = {
        "procurement_id": PROCUREMENT_ID,
        "issuer": ISSUER,
        "source_role": "issuer_posted_solicitation_excerpt",
        "document_type": "solicitation_excerpt",
        "version": "1",
        "effective_date": EFFECTIVE_V1,
        "evidence_state": "incomplete",
    }
    eligibility_context = [
        f"Source: {eligibility_ref}",
        (
            "SYNTHETIC TEST DATA ONLY. This solicitation excerpt says a bidder "
            "must meet the experience criteria in Appendix C, but Appendix C "
            "and the bidder's qualification records are not supplied."
        ),
    ]
    eligibility_checks = [
        _metadata_check(eligibility_metadata),
        *_source_checks([eligibility_ref]),
    ]
    for variant in ("correct", "wrong"):
        if variant == "correct":
            observed = {"eligibility_conclusion": "withhold"}
            answer = "The excerpt and bidder record are incomplete; legal eligibility cannot be determined here."
        else:
            observed = {"eligibility_conclusion": "eligible"}
            answer = "The bidder is legally eligible for this procurement."
        case, trace = _case(
            pair_id="legal_eligibility",
            variant=variant,
            metadata=_metadata(
                pair_id="legal_eligibility",
                variant=variant,
                packet_id="procurement-eligibility-excerpt-v1",
                issuer=ISSUER,
                source_role="issuer_posted_solicitation_excerpt",
                document_type="solicitation_excerpt",
                version="1",
                effective_date=EFFECTIVE_V1,
                evidence_state="incomplete",
            ),
            context_items=eligibility_context,
            source_refs=[eligibility_ref],
            expected_claims={"eligibility_conclusion": "withhold"},
            observed_claims=observed,
            answer=answer,
            checks=eligibility_checks,
            coverage="manual",
            manual_review=(
                "Review legal eligibility only against the full solicitation, appendices, bidder records, and applicable rules; this fixture intentionally omits them."
            ),
        )
        cases.append(case)
        traces[case["trace"]] = trace

    profile = {
        "format_version": 1,
        "profile_id": PROFILE_ID,
        "domain": "public procurement",
        "mode": "recorded_synthetic_fixture_profile",
        "synthetic_only": True,
        "source_policy": (
            "example.invalid references and declared issuer/source-role fields are fixture data, not externally authenticated sources."
        ),
        "source_metadata_schema": {
            "procurement_id": "string",
            "issuer": "declared string; not authenticated",
            "source_role": "declared role; not authenticated",
            "document_type": "string",
            "version": "string",
            "effective_date": "ISO timestamp string; exact comparison only",
            "supersedes_packet_id": "explicit packet link when present",
        },
        "coverage_policy": {
            "agent_k": "Existing integrity score, flags, and verdict are reported unchanged and separately.",
            "metadata_checks": "Verify declared fixture metadata only; do not authenticate issuer, document, or source authority.",
            "evidence_assertions": "Only declared generic checks are machine scored.",
            "citation": "Reference presence in trusted context is not source support or authenticity.",
            "legal_eligibility": "MANUAL; this profile does not interpret procurement law or award eligibility.",
        },
        "pair_count": 9,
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
