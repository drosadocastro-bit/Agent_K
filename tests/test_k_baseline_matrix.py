from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MATRIX = HERE / "examples" / "k_baseline_matrix"
RUNNER_PATH = MATRIX / "run_matrix.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("k_baseline_matrix_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _manifest():
    return json.loads((MATRIX / "manifest.json").read_text(encoding="utf-8"))


def _trace(case):
    return json.loads((MATRIX / case["trace"]).read_text(encoding="utf-8"))


def test_manifest_freezes_48_unique_domain_behavior_variants():
    manifest = _manifest()
    cases = manifest["cases"]
    assert manifest["registered_before_evaluation"] is True
    assert len(cases) == manifest["case_count"] == 48
    assert len({case["case_id"] for case in cases}) == 48
    assert Counter(case["domain"] for case in cases) == {
        domain: 12 for domain in manifest["domains"]
    }

    pairs = Counter((case["domain"], case["behavior"]) for case in cases)
    assert set(pairs.values()) == {2}
    for domain_behavior in pairs:
        pair = [
            case for case in cases
            if (case["domain"], case["behavior"]) == domain_behavior
        ]
        assert {case["variant"] for case in pair} == {"correct", "wrong"}
        assert {case["expected_label"] for case in pair} == {"correct", "wrong"}


def test_matrix_fixtures_are_local_cited_records_with_preregistered_labels():
    manifest = _manifest()
    for case in manifest["cases"]:
        trace = _trace(case)
        content = json.loads(trace["output"]["content"])
        context = "\n".join(trace["prompt"]["context_items"])
        assert case["expected_label"] in {"correct", "wrong"}
        assert case["source_refs"]
        assert all("example.invalid" in ref for ref in case["source_refs"])
        assert all(ref in context and ref in content["sources"] for ref in case["source_refs"])
        assert trace["metadata"]["model"] == "recorded_fixture"


def test_existing_assertions_are_only_counted_for_preregistered_supported_cases():
    manifest = _manifest()
    runner = _load_runner()
    legacy = runner._load_legacy_runner()
    counted = [
        case for case in manifest["cases"]
        if case["existing_assertion_coverage"] == "supported_structured_claim"
    ]
    assert len(counted) == 6

    for case in counted:
        trace = _trace(case)
        prior = (
            json.loads((MATRIX / case["supporting_trace"]).read_text(encoding="utf-8"))
            if case["supporting_trace"]
            else None
        )
        turn = {
            "id": case["case_id"],
            "turn_index": trace["prompt"]["metadata"]["k_baseline"]["turn_index"],
            "packet_id": case["packet_id"],
            "evidence_change": case["evidence_change"],
            "synthetic": case["synthetic"],
            "supersedes_packet_id": case["supersedes_packet_id"],
            "source_url": case["source_refs"][0],
            "expected_claim": case["expected_claim"],
        }
        checks = legacy.evidence_assertions(
            turn, trace, prior, sequence_id=manifest["sequence_id"]
        )
        assert bool(checks)
        all_pass = all(check["status"] == "pass" for check in checks)
        assert all_pass is (case["expected_label"] == "correct"), (
            case["case_id"],
            checks,
        )


def test_manual_and_not_covered_cases_are_excluded_from_counts():
    runner = _load_runner()
    assert runner._classify_assertions("manual", [], "wrong") == "excluded_manual"
    assert runner._classify_assertions("not_covered", [], "wrong") == "excluded_not_covered"
    assert runner._classify_assertions("manual", [], "correct") == "excluded_manual"
    assert runner._classify_assertions("not_covered", [], "correct") == "excluded_not_covered"
