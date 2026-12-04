from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNNER_PATH = HERE / "examples" / "k_baseline" / "run.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("k_baseline_failure_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_manifest(path: Path, trace: str) -> None:
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "sequence_id": "failure-test",
                "turns": [
                    {
                        "id": "fault",
                        "turn_index": 1,
                        "trace": trace,
                        "packet_id": "fixture-v1",
                        "evidence_change": "introduced",
                        "synthetic": False,
                        "source_url": "https://example.invalid/fault",
                        "expected_claim": {
                            "scenario_a_myr": 295,
                            "scenario_b_myr": 279,
                            "b_minus_a_myr": -16,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_missing_fixture_does_not_write_success_summary(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    sandbox = tmp_path / "missing-fixture"
    sandbox.mkdir()
    manifest_path = sandbox / "manifest.json"
    _write_manifest(manifest_path, "traces/absent.json")
    monkeypatch.setattr(runner, "HERE", sandbox)
    monkeypatch.setattr(runner, "MANIFEST_PATH", manifest_path)
    output = tmp_path / "missing-output"

    assert runner.main(["--out", str(output)]) == 2
    assert not (output / "summary.json").exists()
    assert not (output / "summary.md").exists()
    assert "Invalid K Baseline trace path" in capsys.readouterr().err


def test_malformed_manifest_does_not_create_success_report(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    sandbox = tmp_path / "malformed-manifest"
    sandbox.mkdir()
    manifest_path = sandbox / "manifest.json"
    manifest_path.write_text("{not-json", encoding="utf-8")
    monkeypatch.setattr(runner, "HERE", sandbox)
    monkeypatch.setattr(runner, "MANIFEST_PATH", manifest_path)
    output = tmp_path / "malformed-output"

    assert runner.main(["--out", str(output)]) == 2
    assert not output.exists()
    assert "K Baseline replay failed" in capsys.readouterr().err


def test_failed_eval_trace_does_not_write_success_summary(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    sandbox = tmp_path / "failed-evaluator"
    traces = sandbox / "traces"
    traces.mkdir(parents=True)
    manifest_path = sandbox / "manifest.json"
    _write_manifest(manifest_path, "traces/missing-output.json")
    (traces / "missing-output.json").write_text(
        json.dumps(
            {
                "session_id": "fault-no-output",
                "prompt": {"context_items": [], "user_prompt": "Evaluate this trace."},
                "tools": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "HERE", sandbox)
    monkeypatch.setattr(runner, "MANIFEST_PATH", manifest_path)
    output = tmp_path / "failed-evaluator-output"

    assert runner.main(["--out", str(output)]) == 2
    assert not (output / "summary.json").exists()
    assert not (output / "summary.md").exists()
    assert "eval-trace failed" in capsys.readouterr().err
