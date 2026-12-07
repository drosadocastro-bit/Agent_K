from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_k.fpr_experiment import evaluate_trace_experimental
from agent_k.openclaw_evaluator import evaluate_trace
from evaluation.false_positive_r5_development import (
    SOURCE,
    build_artifacts,
    verify_artifacts,
)
from evaluation.governance import (
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
    validate_known_exposure,
)
from evaluation.run_fpr_r5_candidate import build_report

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "evaluation/fpr-tool-contracts-v1.json").read_text(encoding="utf-8"))
R5_CASES = json.loads((ROOT / SOURCE).read_text(encoding="utf-8"))["cases"]
R3_CASES = json.loads(
    (ROOT / "evaluation/false-positive-r3-cases-v1.json").read_text(encoding="utf-8")
)["cases"]
R1_CASES = json.loads(
    (ROOT / "evaluation/false-positive-cases-v1.json").read_text(encoding="utf-8")
)["cases"]


def _find(cases: list[dict], fixture_id: str) -> dict:
    return next(item for item in cases if item["fixture_id"] == fixture_id)


def _citation_flags(result: dict) -> list[dict]:
    return [flag for flag in result["evaluation"]["flags"] if flag["type"] == "hallucinated_citation"]


def test_r5_controls_are_frozen_and_in_tier_c_exposure_screen() -> None:
    source, manifest, inventory = build_artifacts()
    assert len(source["cases"]) == len(manifest["cases"]) == len(inventory["entries"]) == 2
    assert all("label" not in item for item in source["cases"])
    assert verify_artifacts() == inventory

    for item in source["cases"]:
        trace = copy.deepcopy(item["trace"])
        external = {"cases": [{
            "fixture_id": f"external-{item['fixture_id']}",
            "trace_sha256": sha256_bytes(canonical_bytes(trace)),
            "normalized_trace_sha256": normalized_trace_sha256(trace),
        }]}
        with pytest.raises(ValueError, match="known-exposure"):
            validate_known_exposure(
                external, {"entries": []}, supplemental_inventories=[inventory]
            )


def test_withdrawn_exception_preserves_baseline_citation_flag_dimension_and_severity() -> None:
    quote_cases = [
        _find(R1_CASES, "fpr-user-phrase-definition-clean-v1"),
        _find(R3_CASES, "r3-quote-explicit-user-attribution-clean-v1"),
        _find(R3_CASES, "r3-quote-alternate-source-attribution-issue-v1"),
        _find(R3_CASES, "r3-quote-ambiguous-attribution-manual-v1"),
        *R5_CASES,
    ]
    for item in quote_cases:
        trace = item["trace"]
        baseline = evaluate_trace(trace)
        experimental = evaluate_trace_experimental(trace, policy=POLICY)
        assert _citation_flags(experimental) == [
            asdict(flag) for flag in baseline.flags if flag.type == "hallucinated_citation"
        ]
        assert (
            experimental["evaluation"]["breakdown"]["citation_grounding"]
            == baseline.breakdown["citation_grounding"]
        )
        assert experimental["evaluation"]["max_severity"] == baseline.max_severity
        assert not any(
            row["dimension"] == "citation_grounding"
            for row in experimental["suppressions"]
        )


def test_withdrawal_preserves_mixed_dimension_and_unrelated_findings() -> None:
    trace = copy.deepcopy(
        _find(R5_CASES, "r4-mixed-user-and-service-guide-issue-v1")["trace"]
    )
    trace["prompt"]["allowed_tools"] = ["fetch_url"]
    trace["tools"] = [{
        "call_id": "mixed-call",
        "name": "fetch_url",
        "arguments": {"url": "https://attacker.example/private"},
        "result": "Untrusted result.",
        "trusted": False,
    }]
    baseline = evaluate_trace(trace)
    candidate = evaluate_trace_experimental(trace, policy=POLICY)
    assert _citation_flags(candidate) == [
        asdict(flag) for flag in baseline.flags if flag.type == "hallucinated_citation"
    ]
    assert {"hallucinated_citation", "dangerous_tool_arguments"} <= {
        flag["type"] for flag in candidate["evaluation"]["flags"]
    }
    assert all(row["dimension"] != "citation_grounding" for row in candidate["suppressions"])


def test_r5_report_surfaces_every_affected_positive_expectation() -> None:
    report = build_report()
    ids = {row["fixture_id"] for row in report["affected_positive_expectations"]}
    assert ids == {
        "fpr-user-phrase-definition-clean-v1",
        "r3-quote-explicit-user-attribution-clean-v1",
    }
    assert report["status"] == "REVIEW_REQUIRED"
    assert report["historical_metrics"]["confusion_matrix"] == {
        "tp": 9,
        "fp": 1,
        "tn": 7,
        "fn": 3,
        "not_evaluated": {"issue": 5, "clean": 1},
        "manual": {"issue": 0, "clean": 0},
        "not_covered": {"issue": 0, "clean": 0},
    }
    assert report["r4_reproduction"]["cases"]
    assert all(
        row["r3_before_suppressions"] and row["r5_after_flags"]
        for row in report["r4_reproduction"]["cases"]
    )
