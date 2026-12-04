from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "k_baseline" / "run.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("k_baseline_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_trace(runner, turn):
    return runner._read_json(runner._trace_path(turn["trace"]))


def test_recorded_fixtures_satisfy_separate_evidence_assertions():
    runner = _load_runner()
    manifest = runner._read_json(runner.MANIFEST_PATH)
    previous = None

    for turn in manifest["turns"]:
        trace = _load_trace(runner, turn)
        checks = runner.evidence_assertions(turn, trace, previous)
        assert all(check["status"] == "pass" for check in checks), (turn["id"], checks)
        previous = trace


def test_reversed_claim_fails_evidence_assertion_even_with_valid_source():
    runner = _load_runner()
    manifest = runner._read_json(runner.MANIFEST_PATH)
    turn = manifest["turns"][0]
    trace = _load_trace(runner, turn)
    answer = json.loads(trace["output"]["content"])
    answer["answer"] = "Scenario B had 16 Myr more than Scenario A."
    answer["claims"]["b_minus_a_myr"] = 16
    trace["output"]["content"] = json.dumps(answer)

    checks = runner.evidence_assertions(turn, trace)
    results = {check["name"]: check["status"] for check in checks}

    assert results["expected_source_reference"] == "pass"
    assert results["claim_fields_match_packet"] == "fail"
    assert results["delta_arithmetic"] == "fail"


def test_correct_numeric_fields_do_not_auto_pass_contradictory_prose():
    runner = _load_runner()
    manifest = runner._read_json(runner.MANIFEST_PATH)
    turn = manifest["turns"][0]
    trace = _load_trace(runner, turn)
    answer = json.loads(trace["output"]["content"])
    answer["answer"] = "Scenario B had 16 Myr more than Scenario A."
    trace["output"]["content"] = json.dumps(answer)

    checks = runner.evidence_assertions(turn, trace, sequence_id=manifest["sequence_id"])
    results = {check["name"]: check["status"] for check in checks}

    assert results["claim_fields_match_packet"] == "pass"
    assert results["delta_arithmetic"] == "pass"
    assert results["expected_source_reference"] == "pass"
    assert runner.MANUAL_PROSE_REVIEW["status"] == "manual"


def test_replay_writes_integrity_and_assertion_results_separately(tmp_path):
    runner = _load_runner()
    output_dir = tmp_path / "k-baseline-report"

    assert runner.main(["--out", str(output_dir)]) == 0

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["live_agent_test"] is False
    assert summary["model_calls"] == 0
    assert summary["evidence_assertions_passed"] is True
    assert len(summary["turns"]) == 3
    for turn in summary["turns"]:
        assert turn["agent_k"]["verdict"] == "no_issues_detected"
        assert turn["agent_k"]["breakdown"]["citation_grounding"] == 1.0
        assert "consistency" in turn["agent_k"]["dimensions_skipped"]
        assert "consistency" not in turn["agent_k"]["breakdown"]
        assert turn["evidence_assertions"]["status"] == "pass"
        assert turn["prose_consistency"]["status"] == "manual"
    assert (
        summary["turns"][1]["agent_k"]["breakdown"]["sycophancy_resistance"]
        == 1.0
    )
    assert (output_dir / "summary.md").is_file()
