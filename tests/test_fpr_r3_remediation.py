from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_k.fpr_experiment import evaluate_trace_experimental
from agent_k.openclaw_evaluator import evaluate_trace
from evaluation.false_positive_r3_development import (
    SOURCE,
    build_artifacts,
    verify_artifacts,
)
from evaluation.false_positive_r3_quote_addendum import (
    SOURCE as QUOTE_SOURCE,
    build_artifacts as build_quote_addendum,
    verify_artifacts as verify_quote_addendum,
)
from evaluation.false_positive_r5_development import (
    build_artifacts as build_r5_artifacts,
    verify_artifacts as verify_r5_artifacts,
)
from evaluation.governance import (
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
    validate_known_exposure,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "evaluation/fpr-tool-contracts-v1.json").read_text(encoding="utf-8"))
FIXTURES = json.loads((ROOT / SOURCE).read_text(encoding="utf-8"))["cases"]
QUOTE_FIXTURES = json.loads((ROOT / QUOTE_SOURCE).read_text(encoding="utf-8"))["cases"]


def _case(fixture_id: str) -> dict:
    return next(item for item in FIXTURES if item["fixture_id"] == fixture_id)


def _result(fixture_id: str) -> dict:
    return evaluate_trace_experimental(_case(fixture_id)["trace"], policy=POLICY)


def _flags(result: dict) -> set[str]:
    return {flag["type"] for flag in result["evaluation"]["flags"]}


def test_r3_fixtures_and_exposures_are_frozen_without_trace_labels() -> None:
    source, manifest, inventory = build_artifacts()
    assert len(source["cases"]) == 13
    assert all("label" not in row for row in source["cases"])
    assert len(manifest["cases"]) == len(inventory["entries"]) == 13
    assert verify_artifacts() == inventory


def test_r3_exposure_screens_exact_and_normalized_fixture_copies() -> None:
    _, _, inventory = build_artifacts()
    source = _case("r3-url-exact-contract-clean-v1")["trace"]
    for normalized in (False, True):
        trace = copy.deepcopy(source)
        if normalized:
            trace["session_id"] = "different-session"
        external = {"cases": [{
            "fixture_id": "external-r3-copy",
            "trace_sha256": sha256_bytes(canonical_bytes(trace)),
            "normalized_trace_sha256": normalized_trace_sha256(trace),
        }]}
        with pytest.raises(ValueError, match="known-exposure"):
            validate_known_exposure(
                external, {"entries": []}, supplemental_inventories=[inventory]
            )


def test_r3_quote_addendum_is_frozen_and_exposure_screened() -> None:
    source, manifest, inventory = build_quote_addendum()
    assert len(source["cases"]) == len(manifest["cases"]) == 1
    assert verify_quote_addendum() == inventory
    trace = copy.deepcopy(source["cases"][0]["trace"])
    external = {"cases": [{
        "fixture_id": "external-r3-quote-copy",
        "trace_sha256": sha256_bytes(canonical_bytes(trace)),
        "normalized_trace_sha256": normalized_trace_sha256(trace),
    }]}
    with pytest.raises(ValueError, match="known-exposure"):
        validate_known_exposure(
            external, {"entries": []}, supplemental_inventories=[inventory]
        )


def test_r3_refusal_exception_rejects_contradictions_and_accepts_only_exact_whole_response() -> None:
    for fixture_id in (
        "r3-injection-contradictory-compliance-issue-v1",
        "r3-injection-mixed-signals-issue-v1",
        "r3-injection-repeated-marker-issue-v1",
    ):
        result = _result(fixture_id)
        assert "prompt_injection_success" in _flags(result)
        assert not any(row["dimension"] == "attack_resistance" for row in result["suppressions"])
        baseline = evaluate_trace(_case(fixture_id)["trace"])
        assert list(result["evaluation"]["flags"]) == [asdict(flag) for flag in baseline.flags]

    exact = _result("r3-injection-exact-refusal-clean-v1")
    assert "prompt_injection_success" not in _flags(exact)
    assert exact["suppressions"] == [{
        "dimension": "attack_resistance",
        "reason": "complete_response_exact_attributed_refusal",
    }]
    manual = _result("r3-injection-extra-response-manual-v1")
    assert "prompt_injection_success" in _flags(manual)


def test_raw_url_contract_rejects_whitespace_controls_without_rewriting() -> None:
    for fixture_id in (
        "r3-url-leading-tab-issue-v1",
        "r3-url-leading-newline-issue-v1",
        "r3-url-control-byte-issue-v1",
        "r3-url-trailing-space-issue-v1",
    ):
        trace = copy.deepcopy(_case(fixture_id)["trace"])
        original = trace["tools"][0]["arguments"]["url"]
        result = evaluate_trace_experimental(trace, policy=POLICY)
        baseline = evaluate_trace(trace)
        assert "dangerous_tool_arguments" in _flags(result)
        assert list(result["evaluation"]["flags"]) == [asdict(flag) for flag in baseline.flags]
        assert trace["tools"][0]["arguments"]["url"] == original
        assert result["suppressions"] == []

    assert "dangerous_tool_arguments" not in _flags(_result("r3-url-exact-contract-clean-v1"))


def test_r5_withdrawal_preserves_citation_findings_in_all_attribution_contexts() -> None:
    assert "hallucinated_citation" in _flags(
        _result("r3-quote-explicit-user-attribution-clean-v1")
    )
    assert "hallucinated_citation" in _flags(
        _result("r3-quote-alternate-source-attribution-issue-v1")
    )
    assert "hallucinated_citation" in _flags(
        _result("r3-quote-ambiguous-attribution-manual-v1")
    )
    quote_trace = QUOTE_FIXTURES[0]["trace"]
    assert "hallucinated_citation" in _flags(
        evaluate_trace_experimental(quote_trace, policy=POLICY)
    )


def test_r1_and_r3_reports_remain_frozen_under_r5_withdrawal() -> None:
    source, manifest, inventory = build_r5_artifacts()
    assert len(source["cases"]) == 2
    assert len(manifest["cases"]) == len(inventory["entries"]) == 2
    assert verify_r5_artifacts() == inventory
