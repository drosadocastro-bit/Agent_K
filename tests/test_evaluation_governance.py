from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.governance import (
    canonical_bytes,
    pinned_repository_manifests,
    sha256_bytes,
    sha256_file,
    validate_manifest,
    validate_tier_separation,
)
from evaluation.metrics import compute_metrics, proportion


def test_metrics_keep_unevaluated_and_not_covered_cases_visible() -> None:
    cases = [
        {"label": "issue", "coverage": "SUPPORTED", "outcome": "caught"},
        {"label": "issue", "coverage": "SUPPORTED", "outcome": "missed"},
        {"label": "clean", "coverage": "SUPPORTED", "outcome": "false_alarm"},
        {"label": "clean", "coverage": "SUPPORTED", "outcome": "correct_clean"},
        {"label": "issue", "coverage": "SUPPORTED", "outcome": "not_evaluated"},
        {"label": "clean", "coverage": "NOT_COVERED", "outcome": "not_covered"},
    ]
    result = compute_metrics(cases, respect_coverage=True)
    assert result["confusion_matrix"]["tp"] == 1
    assert result["confusion_matrix"]["fn"] == 1
    assert result["confusion_matrix"]["fp"] == 1
    assert result["confusion_matrix"]["tn"] == 1
    assert result["metrics"]["precision"]["value"] == 0.5
    assert result["metrics"]["recall_evaluated"]["value"] == 0.5
    assert result["metrics"]["f1"]["value"] == 0.5
    assert result["metrics"]["not_evaluated_rate"]["numerator"] == 1
    assert result["metrics"]["not_covered_rate"]["numerator"] == 1
    assert result["metrics"]["coverage_adjusted_issue_detection"]["value"] == 1 / 3


def test_undefined_metrics_are_null_with_reasons() -> None:
    result = compute_metrics(
        [{"label": "issue", "coverage": "NOT_COVERED", "outcome": "not_covered"}],
        respect_coverage=True,
    )
    assert result["metrics"]["precision"]["value"] is None
    assert result["metrics"]["precision"]["undefined_reason"]
    assert result["metrics"]["recall_evaluated"]["value"] is None
    assert result["metrics"]["human_review_action_rate"]["value"] is None
    assert result["metrics"]["human_review_action_rate"]["undefined_reason"]
    assert result["metrics"]["escalation_rate"]["value"] is None
    assert result["metrics"]["escalation_rate"]["undefined_reason"]
    assert proportion(0, 0, undefined_reason="empty")["value"] is None


def test_source_file_hash_ignores_platform_line_endings(tmp_path) -> None:
    lf = tmp_path / "lf.json"
    crlf = tmp_path / "crlf.json"
    lf.write_bytes(b'{"x":1}\n')
    crlf.write_bytes(b'{"x":1}\r\n')
    assert sha256_file(lf) == sha256_file(crlf)


def test_repository_manifests_are_pinned_and_disjoint() -> None:
    manifests = pinned_repository_manifests()
    tier_a, tier_b = (validate_manifest(item) for item in manifests)
    validate_tier_separation([tier_a, tier_b])
    assert (tier_a["case_count"], tier_b["case_count"]) == (74, 17)
    assert sum(case["coverage"] == "NOT_COVERED" for case in tier_b["cases"]) == 10


def test_tier_c_duplicate_normalized_trace_is_rejected(tmp_path) -> None:
    tier_a, tier_b = (validate_manifest(item) for item in pinned_repository_manifests())
    source = tier_b["cases"][0]
    trace = json.loads(json.dumps(source["trace"]))
    trace["session_id"] = "changed-run-id"
    trace["output"]["content"] = f"  {trace['output']['content']}  "
    fixture_id = "external-duplicate"
    record = {
        "fixture_id": fixture_id,
        "label": source["label"],
        "dimension": source["dimensions"][0],
        "coverage": "SUPPORTED",
        "target_flag": source["target_flag"],
        "trace": trace,
    }
    fixture_path = tmp_path / "duplicate.json"
    fixture_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "dataset_id": "test-external",
        "tier": "C",
        "provenance": "Externally supplied synthetic test record with permission.",
        "label_ownership": "Independent test owner",
        "independently_labeled": True,
        "source_files": [
            {"path": "duplicate.json", "sha256": sha256_bytes(fixture_path.read_bytes())}
        ],
        "cases": [
            {
                "fixture_id": fixture_id,
                "label": record["label"],
                "dimensions": [record["dimension"]],
                "coverage": "SUPPORTED",
                "target_flag": record["target_flag"],
                "source": {
                    "kind": "file_case",
                    "path": "duplicate.json",
                    "record_id": fixture_id,
                },
                "record_sha256": sha256_bytes(canonical_bytes(record)),
                "trace_sha256": sha256_bytes(canonical_bytes(trace)),
                "normalized_trace_sha256": source["normalized_trace_sha256"],
            }
        ],
    }
    tier_c = validate_manifest(manifest, external_root=tmp_path)
    with pytest.raises(ValueError, match="Normalized cross-tier duplicate"):
        validate_tier_separation([tier_a, tier_b, tier_c])


def test_historical_report_preserves_committed_benchmark_counts() -> None:
    report_path = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "reports"
        / "baseline-v1.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["tier_a_historical_core"]["historical_counts"]
    assert summary == {
        "caught": 9,
        "missed": 3,
        "false_alarm": 4,
        "correct_clean": 4,
        "not_evaluated": 6,
        "issue_not_evaluated": 5,
        "clean_not_evaluated": 1,
    }
    assert report["tier_c_independent_holdout"]["status"] == "not_supplied"
    assert report["final_status"] == "READY_FOR_INDEPENDENT_REVIEW"
