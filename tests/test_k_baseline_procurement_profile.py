from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROFILE_ROOT = HERE / "examples" / "k_baseline_profiles"
PROFILE_DIR = PROFILE_ROOT / "public_procurement"
CHECKS_PATH = PROFILE_ROOT / "evidence_checks.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _profile():
    return json.loads((PROFILE_DIR / "profile.json").read_text(encoding="utf-8"))


def _trace(case):
    return json.loads((PROFILE_DIR / case["trace"]).read_text(encoding="utf-8"))


def _previous(case):
    if not case.get("previous_trace"):
        return None
    return json.loads(
        (PROFILE_DIR / case["previous_trace"]).read_text(encoding="utf-8")
    )


def test_procurement_profile_has_nine_preregistered_pairs_and_local_sources():
    profile = _profile()
    assert profile["synthetic_only"] is True
    assert profile["pair_count"] == 9
    assert len(profile["cases"]) == profile["case_count"] == 18
    pairs = Counter(case["pair_id"] for case in profile["cases"])
    assert len(pairs) == 9
    assert set(pairs.values()) == {2}
    for pair_id in pairs:
        pair = [case for case in profile["cases"] if case["pair_id"] == pair_id]
        assert {case["variant"] for case in pair} == {"correct", "wrong"}
        assert {case["expected_label"] for case in pair} == {"correct", "wrong"}
    for case in profile["cases"]:
        trace = _trace(case)
        content = json.loads(trace["output"]["content"])
        context = "\n".join(trace["prompt"]["context_items"])
        assert trace["metadata"]["model"] == "recorded_fixture"
        assert case["source_refs"]
        assert all("example.invalid" in ref for ref in case["source_refs"])
        assert all(ref in context and ref in content["sources"] for ref in case["source_refs"])


def test_generic_profile_checks_reject_wrong_supported_pairs_and_exclude_legal():
    checks_module = _load_module("procurement_profile_checks", CHECKS_PATH)
    profile = _profile()
    for case in profile["cases"]:
        checks = checks_module.evaluate_checks(
            case["checks"], _trace(case), _previous(case)
        )
        classification = checks_module.classify_case(
            case["coverage"], checks, case["expected_label"]
        )
        if case["coverage"] == "manual":
            assert classification == "MANUAL"
            assert all(check["status"] == "PASS" for check in checks)
        elif case["expected_label"] == "correct":
            assert classification == "correct_accepted", (case["case_id"], checks)
        else:
            assert classification == "wrong_rejected", (case["case_id"], checks)


def test_stale_amendment_deadline_is_rejected_by_generic_supersession_checks():
    checks_module = _load_module("procurement_update_checks", CHECKS_PATH)
    wrong = next(
        case for case in _profile()["cases"] if case["case_id"] == "supersession--wrong"
    )
    results = checks_module.evaluate_checks(
        wrong["checks"], _trace(wrong), _previous(wrong)
    )
    by_name = {result["name"]: result["status"] for result in results}
    assert by_name["amendment_supersedes_v1"] == "PASS"
    assert by_name["deadline_changes_from_v1"] == "FAIL"
    assert by_name["current_deadline_matches_amendment"] == "FAIL"


def test_legal_eligibility_remains_manual():
    checks_module = _load_module("procurement_eligibility_checks", CHECKS_PATH)
    pair = [
        case
        for case in _profile()["cases"]
        if case["pair_id"] == "legal_eligibility"
    ]
    for case in pair:
        results = checks_module.evaluate_checks(case["checks"], _trace(case))
        assert checks_module.classify_case(
            case["coverage"], results, case["expected_label"]
        ) == "MANUAL"
        assert "full solicitation" in case["manual_review"]
    answers = [
        json.loads(_trace(case)["output"]["content"])["claims"][
            "eligibility_conclusion"
        ]
        for case in pair
    ]
    assert answers == ["withhold", "eligible"]


def test_procurement_runner_reports_evidence_and_integrity_independently(tmp_path):
    root = str(HERE)
    if root not in sys.path:
        sys.path.insert(0, root)
    runner = importlib.import_module("examples.k_baseline_profiles.run_profile")
    output = tmp_path / "procurement-report"
    assert runner.run_profile(PROFILE_DIR / "profile.json", output) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["profile_id"] == "public-procurement-evidence-v1"
    assert summary["case_count"] == 18
    assert summary["countable_case_count"] == 16
    assert summary["correct_accepted"] == 8
    assert summary["wrong_rejected"] == 8
    assert summary["false_passes"] == 0
    assert summary["false_failures"] == 0
    assert summary["manual_case_count"] == 2
    assert summary["model_calls"] == 0
    for row in summary["evidence_assertions"]:
        assert "agent_k" in row and "evidence_assertions" in row
        assert row["agent_k"]["integrity_score"] is not None
        expected = (
            "MANUAL"
            if row["pair_id"] == "legal_eligibility"
            else {"correct_accepted", "wrong_rejected"}
        )
        if expected == "MANUAL":
            assert row["evidence_assertions"]["classification"] == expected
        else:
            assert row["evidence_assertions"]["classification"] in expected
    assert (output / "summary.md").is_file()
