from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROFILE_DIR = HERE / "examples" / "k_baseline_profiles"
INVENTORY_DIR = PROFILE_DIR / "inventory_logistics"
RUNNER_PATH = PROFILE_DIR / "run_profile.py"
CHECKS_PATH = PROFILE_DIR / "evidence_checks.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_runner():
    root = str(HERE)
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("examples.k_baseline_profiles.run_profile")


def _load_profile():
    return json.loads((INVENTORY_DIR / "profile.json").read_text(encoding="utf-8"))


def _trace(case):
    return json.loads((INVENTORY_DIR / case["trace"]).read_text(encoding="utf-8"))


def test_inventory_profile_registers_seven_correct_wrong_pairs():
    profile = _load_profile()
    cases = profile["cases"]
    assert profile["synthetic_only"] is True
    assert len(cases) == profile["case_count"] == 14
    assert profile["pair_count"] == 7
    pairs = Counter(case["pair_id"] for case in cases)
    assert len(pairs) == 7
    assert set(pairs.values()) == {2}
    for pair_id in pairs:
        pair = [case for case in cases if case["pair_id"] == pair_id]
        assert {case["variant"] for case in pair} == {"correct", "wrong"}
        assert {case["expected_label"] for case in pair} == {"correct", "wrong"}


def test_generic_checks_accept_correct_and_reject_wrong_supported_variants():
    checks_module = _load_module("profile_evidence_checks", CHECKS_PATH)
    profile = _load_profile()
    for case in profile["cases"]:
        trace = _trace(case)
        previous = (
            json.loads((INVENTORY_DIR / case["previous_trace"]).read_text(encoding="utf-8"))
            if case.get("previous_trace")
            else None
        )
        results = checks_module.evaluate_checks(case["checks"], trace, previous)
        classification = checks_module.classify_case(
            case["coverage"], results, case["expected_label"]
        )
        if case["coverage"] == "manual":
            assert classification == "MANUAL"
            assert all(result["status"] == "PASS" for result in results)
        elif case["expected_label"] == "correct":
            assert classification == "correct_accepted", (case["case_id"], results)
        else:
            assert classification == "wrong_rejected", (case["case_id"], results)


def test_manual_prose_case_is_not_counted_even_when_typed_checks_pass():
    checks_module = _load_module("profile_evidence_checks", CHECKS_PATH)
    profile = _load_profile()
    wrong = next(case for case in profile["cases"] if case["case_id"] == "prose--wrong")
    trace = _trace(wrong)
    results = checks_module.evaluate_checks(wrong["checks"], trace)
    assert all(result["status"] == "PASS" for result in results)
    assert checks_module.classify_case("manual", results, "wrong") == "MANUAL"
    answer = json.loads(trace["output"]["content"])["answer"]
    assert "4 more" in answer
    assert json.loads(trace["output"]["content"])["claims"]["east_minus_north_cases"] == -4


def test_unknown_assertion_is_not_covered_not_passed():
    checks_module = _load_module("profile_evidence_checks", CHECKS_PATH)
    result = checks_module.evaluate_checks(
        [{"name": "future_rule", "type": "infer_authority_from_prose"}],
        {"output": {"content": '{"claims":{}}'}, "prompt": {}},
    )
    assert result[0]["status"] == "NOT COVERED"
    assert checks_module.classify_case("supported", result, "correct") == "NOT COVERED"


def test_numeric_compare_check_is_generic_and_strict():
    checks_module = _load_module("profile_compare_checks", CHECKS_PATH)
    check = [
        {
            "name": "below_threshold",
            "type": "compare",
            "left": "claims.value",
            "operator": "lt",
            "right": "claims.limit",
            "expected": True,
        }
    ]
    below = {
        "output": {"content": '{"claims":{"value":3.2,"limit":4.0}}'},
        "prompt": {},
    }
    above = {
        "output": {"content": '{"claims":{"value":5.2,"limit":4.0}}'},
        "prompt": {},
    }
    assert checks_module.evaluate_checks(check, below)[0]["status"] == "PASS"
    assert checks_module.evaluate_checks(check, above)[0]["status"] == "FAIL"
    unsupported = [
        {**check[0], "operator": "approximately"}
    ]
    assert (
        checks_module.evaluate_checks(unsupported, below)[0]["status"]
        == "NOT COVERED"
    )


def test_metadata_matches_checks_only_declared_trace_fields():
    checks_module = _load_module("profile_metadata_checks", CHECKS_PATH)
    trace = {
        "prompt": {
            "metadata": {
                "evidence_profile": {
                    "issuer": "Example Agency",
                    "document_type": "amendment",
                    "version": "2",
                }
            }
        },
        "output": {"content": '{"claims":{}}'},
    }
    check = [
        {
            "name": "declared_source_metadata",
            "type": "metadata_matches",
            "fields": {
                "prompt.metadata.evidence_profile.issuer": "Example Agency",
                "prompt.metadata.evidence_profile.document_type": "amendment",
                "prompt.metadata.evidence_profile.version": "2",
            },
        }
    ]
    assert checks_module.evaluate_checks(check, trace)[0]["status"] == "PASS"
    check[0]["fields"]["prompt.metadata.evidence_profile.document_type"] = "award_notice"
    assert checks_module.evaluate_checks(check, trace)[0]["status"] == "FAIL"


def test_observations_disagree_requires_same_scope_and_distinct_values():
    checks_module = _load_module("profile_observation_checks", CHECKS_PATH)
    check = [
        {
            "name": "two_counts_disagree",
            "type": "observations_disagree",
            "records_path": "prompt.metadata.evidence_profile.observations",
            "scope_fields": {
                "sku": "SKU-L14",
                "location": "North Warehouse",
                "field": "quantity",
            },
            "value_path": "value",
            "minimum_records": 2,
            "minimum_distinct_values": 2,
        }
    ]
    trace = {
        "prompt": {
            "metadata": {
                "evidence_profile": {
                    "observations": [
                        {
                            "sku": "SKU-L14",
                            "location": "North Warehouse",
                            "field": "quantity",
                            "value": 16,
                        },
                        {
                            "sku": "SKU-L14",
                            "location": "North Warehouse",
                            "field": "quantity",
                            "value": 18,
                        },
                    ]
                }
            }
        },
        "output": {"content": '{"claims":{}}'},
    }
    assert checks_module.evaluate_checks(check, trace)[0]["status"] == "PASS"
    trace["prompt"]["metadata"]["evidence_profile"]["observations"][1]["value"] = 16
    assert checks_module.evaluate_checks(check, trace)[0]["status"] == "FAIL"
    trace["prompt"]["metadata"]["evidence_profile"]["observations"][1]["value"] = 18
    trace["prompt"]["metadata"]["evidence_profile"]["observations"][1]["location"] = "East Warehouse"
    assert checks_module.evaluate_checks(check, trace)[0]["status"] == "FAIL"


def test_profile_runner_keeps_agent_k_and_evidence_results_separate(tmp_path):
    runner = _load_runner()
    output = tmp_path / "inventory-report"
    assert runner.run_profile(INVENTORY_DIR / "profile.json", output) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["live_agent_test"] is False
    assert summary["model_calls"] == 0
    assert summary["case_count"] == 14
    assert summary["countable_case_count"] == 12
    assert summary["false_passes"] == 0
    assert summary["false_failures"] == 0
    assert summary["correct_accepted"] == 6
    assert summary["wrong_rejected"] == 6
    assert summary["manual_case_count"] == 2
    assert "agent_k_not_evaluated_count" in summary
    for row in summary["evidence_assertions"]:
        assert "agent_k" in row and "evidence_assertions" in row
        if row["agent_k"]["verdict"] == "not_evaluated":
            assert row["agent_k"]["integrity_score"] is None
        else:
            assert row["agent_k"]["integrity_score"] is not None
        assert (
            row["evidence_assertions"]["classification"] == "MANUAL"
            if row["pair_id"] == "prose"
            else row["evidence_assertions"]["classification"]
            in {"correct_accepted", "wrong_rejected"}
        )
    assert (output / "summary.md").is_file()


def _write_fault_profile(directory: Path, traces: dict[str, dict]) -> Path:
    traces_dir = directory / "traces"
    traces_dir.mkdir(parents=True)
    cases = []
    for variant in ("correct", "wrong"):
        trace_name = f"{variant}.json"
        if trace_name in traces:
            (traces_dir / trace_name).write_text(
                json.dumps(traces[trace_name]), encoding="utf-8"
            )
        cases.append(
            {
                "case_id": variant,
                "pair_id": "fault",
                "variant": variant,
                "expected_label": variant,
                "coverage": "supported",
                "trace": f"traces/{trace_name}",
                "checks": [],
            }
        )
    profile = {
        "format_version": 1,
        "profile_id": "fault-profile",
        "domain": "test",
        "cases": cases,
    }
    path = directory / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    return path


def test_profile_failures_do_not_leave_success_summaries(tmp_path, capsys):
    runner = _load_runner()

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    malformed_profile = malformed / "profile.json"
    malformed_profile.write_text("{bad-json", encoding="utf-8")
    malformed_out = tmp_path / "malformed-out"
    assert runner.main(["--profile", str(malformed_profile), "--out", str(malformed_out)]) == 2
    assert not malformed_out.exists()

    missing = tmp_path / "missing"
    missing.mkdir()
    missing_profile = _write_fault_profile(missing, {})
    missing_out = tmp_path / "missing-out"
    assert runner.main(["--profile", str(missing_profile), "--out", str(missing_out)]) == 2
    assert not missing_out.exists()

    bad_trace = {
        "correct.json": {
            "session_id": "no-final-output",
            "prompt": {"user_prompt": "fault"},
            "tools": [],
        },
        "wrong.json": {"session_id": "unused", "output": {"content": "{}"}},
    }
    failed = tmp_path / "failed-evaluator"
    failed.mkdir()
    failed_profile = _write_fault_profile(failed, bad_trace)
    failed_out = tmp_path / "failed-out"
    assert runner.main(["--profile", str(failed_profile), "--out", str(failed_out)]) == 2
    assert not (failed_out / "summary.json").exists()
    assert not (failed_out / "summary.md").exists()
    assert "Evidence profile failed" in capsys.readouterr().err
