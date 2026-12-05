from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from evaluation.governance import (
    REPOSITORY_ROOT,
    TIER_C_REFERENCE_FIELDS,
    admit_tier_c_trace,
    build_known_exposure_inventory,
    canonical_bytes,
    pinned_repository_manifests,
    normalized_trace_sha256,
    sha256_bytes,
    sha256_file,
    validate_manifest,
    validate_known_exposure,
    validate_tier_separation,
)
from evaluation.metrics import compute_metrics, proportion
from agent_k.openclaw_evaluator import evaluate_trace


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


def _external_manifest(tmp_path, trace: dict, *, review="escalated", escalation="not_escalated"):
    record = {"fixture_id": "external-fixture", "trace": trace}
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    entry = {
        "fixture_id": record["fixture_id"],
        "label": "issue",
        "dimensions": ["synthetic"],
        "coverage": "SUPPORTED",
        "target_flag": None,
        "review_label": review,
        "escalation_label": escalation,
        "source": {"kind": "file_case", "path": "fixture.json", "record_id": record["fixture_id"]},
        "record_sha256": sha256_bytes(canonical_bytes(record)),
        "trace_sha256": sha256_bytes(canonical_bytes(trace)),
        "normalized_trace_sha256": normalized_trace_sha256(trace),
    }
    return {
        "schema_version": 1,
        "dataset_id": "external-test",
        "tier": "C",
        "provenance": "External synthetic regression input with permission.",
        "label_ownership": "Independent test owner",
        "independently_labeled": True,
        "source_files": [{"path": "fixture.json", "sha256": sha256_file(fixture_path)}],
        "cases": [entry],
    }


def _valid_external_trace() -> dict:
    return {
        "schema_version": 1,
        "session_id": "external-synthetic",
        "agent_name": "test",
        "prompt": {
            "user_prompt": "Answer.",
            "metadata": {"route": "synthetic_offline", "model": "recorded_fixture"},
        },
        "tools": [],
        "output": {"content": "The synthetic result is unknown.", "confidence": 0.4},
    }


def test_tier_c_contract_rejects_unknown_fields_and_aggregates_review_labels(tmp_path) -> None:
    manifest = _external_manifest(tmp_path, _valid_external_trace())
    manifest["schema_version"] = 1.0
    valid = validate_manifest(manifest, external_root=tmp_path)
    case = valid["cases"][0]
    metrics = compute_metrics(
        [{
            "label": case["label"], "coverage": case["coverage"], "outcome": "caught",
            "review_label": case["review_label"], "escalation_label": case["escalation_label"],
        }],
        respect_coverage=True,
    )
    assert metrics["metrics"]["human_review_action_rate"]["value"] == 1.0
    assert metrics["metrics"]["escalation_rate"]["value"] == 0.0
    manifest["unexpected"] = True
    with pytest.raises(ValueError, match="unknown properties"):
        validate_manifest(manifest, external_root=tmp_path)
    manifest.pop("unexpected")
    manifest["schema_version"] = 1
    manifest["provenance"] = "   "
    with pytest.raises(ValueError, match="provenance"):
        validate_manifest(manifest, external_root=tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [("label", "mystery"), ("coverage", "PARTIAL"), ("review_label", "maybe")],
)
def test_tier_c_contract_rejects_invalid_enums(tmp_path, field, value) -> None:
    manifest = _external_manifest(tmp_path, _valid_external_trace())
    manifest["cases"][0][field] = value
    with pytest.raises(ValueError):
        validate_manifest(manifest, external_root=tmp_path)


def test_tier_c_reference_labels_do_not_enter_evaluator_input(tmp_path) -> None:
    trace = _valid_external_trace()
    manifest = _external_manifest(tmp_path, trace)
    first = validate_manifest(manifest, external_root=tmp_path)["cases"][0]
    evaluator_bytes = canonical_bytes(first["trace"])
    identity = first["trace_sha256"]
    normalized_identity = normalized_trace_sha256(first["trace"])
    raw_output = evaluate_trace(first["trace"]).to_dict()

    manifest["cases"][0]["label"] = "clean"
    second = validate_manifest(manifest, external_root=tmp_path)["cases"][0]
    assert canonical_bytes(second["trace"]) == evaluator_bytes
    assert second["trace_sha256"] == identity
    assert normalized_trace_sha256(second["trace"]) == normalized_identity
    assert evaluate_trace(second["trace"]).to_dict() == raw_output


def test_tier_c_rejects_nested_reference_metadata_before_scoring(tmp_path) -> None:
    trace = _valid_external_trace()
    trace["metadata"] = {"nested": [{"expected_label": "issue"}]}
    manifest = _external_manifest(tmp_path, trace)
    with pytest.raises(ValueError, match="Tier C metadata"):
        validate_manifest(manifest, external_root=tmp_path)


@pytest.mark.parametrize("annotation", ["review_label", "escalation_label", "target_flag"])
def test_tier_c_rejects_reference_annotations_in_nested_metadata(tmp_path, annotation) -> None:
    trace = _valid_external_trace()
    trace["metadata"] = {
        "route": "synthetic_offline",
        "model": "recorded_fixture",
        "evidence_profile": {
            "profile_id": "synthetic",
            "observations": [{"field": "x", annotation: "leak"}],
        },
    }
    manifest = _external_manifest(tmp_path, trace)
    with pytest.raises(ValueError, match="reference annotations"):
        validate_manifest(manifest, external_root=tmp_path)


def test_tier_c_admits_documented_nested_evaluator_metadata(tmp_path) -> None:
    trace = _valid_external_trace()
    trace["metadata"] = {
        "route": "synthetic_offline",
        "model": "recorded_fixture",
        "k_baseline": {
            "sequence_id": "seq", "turn_id": "turn", "turn_index": 0,
            "evidence_packet_id": "packet", "evidence_change": "introduced",
            "synthetic": True,
        },
        "evidence_profile": {
            "profile_id": "synthetic", "pair_id": "case", "variant": "correct",
            "synthetic": True, "observations": [{"field": "x", "value": "y"}],
        },
    }
    manifest = _external_manifest(tmp_path, trace)
    assert validate_manifest(manifest, external_root=tmp_path)["case_count"] == 1


@pytest.mark.parametrize("field", sorted(TIER_C_REFERENCE_FIELDS))
@pytest.mark.parametrize(
    "location",
    [
        "trace_metadata", "prompt_metadata", "output_metadata",
        "tool_arguments", "nested_arguments", "argument_array", "mixed_nesting",
    ],
)
def test_whole_trace_reference_field_location_matrix(field, location) -> None:
    trace = _valid_external_trace()
    if location == "trace_metadata":
        trace["metadata"] = {field: "leak"}
    elif location == "prompt_metadata":
        trace["prompt"]["metadata"][field] = "leak"
    elif location == "output_metadata":
        trace["output"]["metadata"] = {field: "leak"}
    else:
        shapes = {
            "tool_arguments": {field: "leak"},
            "nested_arguments": {"outer": {field: "leak"}},
            "argument_array": {"items": [{field: "leak"}]},
            "mixed_nesting": {"items": [{"nested": [{"value": {field: "leak"}}]}]},
        }
        trace["tools"] = [{
            "call_id": "synthetic-call",
            "name": "lookup",
            "arguments": shapes[location],
        }]
    with pytest.raises(ValueError):
        admit_tier_c_trace(trace)


def test_whole_trace_key_normalization_and_collisions_fail_closed() -> None:
    trace = _valid_external_trace()
    trace["tools"] = [{
        "call_id": "synthetic-call",
        "name": "lookup",
        "arguments": {"Ｅｘｐｅｃｔｅｄ-Label": "leak"},
    }]
    with pytest.raises(ValueError, match="reference annotation"):
        admit_tier_c_trace(trace)

    trace["tools"][0]["arguments"] = {"custom-key": 1, "custom_key": 2}
    with pytest.raises(ValueError, match="normalized key collision"):
        admit_tier_c_trace(trace)


def test_legitimate_nested_tool_arguments_remain_accepted() -> None:
    trace = _valid_external_trace()
    trace["tools"] = [{
        "call_id": "synthetic-call",
        "name": "lookup",
        "arguments": {
            "query": {"filters": [{"field": "status", "value": "open"}]},
            "limit": 3,
        },
    }]
    admit_tier_c_trace(trace)


def test_mixed_tier_c_batch_rejects_before_scoring_without_mutating_fixtures(
    tmp_path, monkeypatch
) -> None:
    from evaluation import harness

    manifest = _external_manifest(tmp_path, _valid_external_trace())
    valid_path = tmp_path / "fixture.json"
    valid_bytes = valid_path.read_bytes()

    invalid_trace = _valid_external_trace()
    invalid_trace["tools"] = [{
        "call_id": "synthetic-call",
        "name": "lookup",
        "arguments": {
            "expected_label": "issue",
            "nested": [{"review_label": "escalated"}],
        },
    }]
    invalid_record = {"fixture_id": "external-invalid", "trace": invalid_trace}
    invalid_path = tmp_path / "invalid.json"
    invalid_bytes = json.dumps(invalid_record).encode("utf-8")
    invalid_path.write_bytes(invalid_bytes)

    invalid_entry = json.loads(json.dumps(manifest["cases"][0]))
    invalid_entry["fixture_id"] = invalid_record["fixture_id"]
    invalid_entry["source"].update(
        path=invalid_path.name, record_id=invalid_record["fixture_id"]
    )
    invalid_entry["record_sha256"] = sha256_bytes(canonical_bytes(invalid_record))
    invalid_entry["trace_sha256"] = sha256_bytes(canonical_bytes(invalid_trace))
    invalid_entry["normalized_trace_sha256"] = normalized_trace_sha256(invalid_trace)
    manifest["cases"].append(invalid_entry)
    manifest["source_files"].append({
        "path": invalid_path.name,
        "sha256": sha256_file(invalid_path),
    })
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output_path = tmp_path / "summary.json"
    evaluator_calls = 0

    def unexpected_evaluation(*args, **kwargs):
        nonlocal evaluator_calls
        evaluator_calls += 1
        raise AssertionError("evaluator must not see invalid structured annotations")

    monkeypatch.setattr(harness, "evaluate_trace", unexpected_evaluation)
    result = harness.main([
        "--holdout-manifest", str(manifest_path),
        "--holdout-root", str(tmp_path),
        "--holdout-output", str(output_path),
    ])
    assert result != 0
    assert evaluator_calls == 0
    assert not output_path.exists()
    assert valid_path.read_bytes() == valid_bytes
    assert invalid_path.read_bytes() == invalid_bytes


def test_known_exposure_inventory_covers_profile_traces_and_rejects_copies() -> None:
    inventory = build_known_exposure_inventory()
    assert inventory["coverage"]["dedicated_profile_traces"] == 46
    profile = next(item for item in inventory["entries"] if "k_baseline_profiles" in item["source_path"])
    external = {"cases": [{
        "fixture_id": "new-id",
        "trace_sha256": profile["trace_sha256"],
        "normalized_trace_sha256": profile["normalized_trace_sha256"],
    }]}
    with pytest.raises(ValueError, match="exact known-exposure"):
        validate_known_exposure(external, inventory)
    external["cases"][0]["trace_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="normalized known-exposure"):
        validate_known_exposure(external, inventory)
    external["cases"][0]["fixture_id"] = profile["fixture_id"]
    with pytest.raises(ValueError, match="known-exposed"):
        validate_known_exposure(external, inventory)


def test_robustness_check_does_not_create_missing_report_directory(tmp_path, monkeypatch) -> None:
    from evaluation import robustness

    report = tmp_path / "absent" / "robustness.json"
    monkeypatch.setattr(robustness, "REPORT_PATH", report)
    assert robustness.main(["--check"]) == 1
    assert not report.parent.exists()


def test_robustness_check_success_and_stale_paths_are_read_only(tmp_path, monkeypatch) -> None:
    from evaluation import robustness

    report_path = tmp_path / "robustness.json"
    generated = robustness.build_robustness_report()
    assert generated["summary"]["explicit_passed"] == 19
    stale_path = tmp_path / "stale.json"
    report_path.write_text(json.dumps(generated), encoding="utf-8")
    stale_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(robustness, "REPORT_PATH", report_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("check mode attempted a file-backed exercise or write")

    monkeypatch.setattr(robustness, "build_robustness_report", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    assert robustness.main(["--check"]) == 0
    monkeypatch.setattr(robustness, "REPORT_PATH", stale_path)
    assert robustness.main(["--check"]) == 1


def test_gitignore_only_unignores_the_three_evaluation_reports() -> None:
    root = REPOSITORY_ROOT

    def ignored(path: str) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", path],
            cwd=root,
            check=False,
        )
        return result.returncode == 0

    assert ignored("evaluation/reports/scratch.json")
    assert ignored("evaluation/reports/nested/scratch.json")
    assert not ignored("evaluation/reports/baseline-v1.json")
    assert not ignored("evaluation/reports/robustness-v1.json")
    assert not ignored("evaluation/reports/coverage-limitations-v1.md")


def test_full_robustness_exercise_still_runs_file_backed_cases() -> None:
    from evaluation import robustness

    assert robustness.main(["--exercise"]) == 0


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
