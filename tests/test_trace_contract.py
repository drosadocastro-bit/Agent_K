from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import agent_k.cli as cli
from agent_k.openclaw_models import trace_from_dict


def _trace() -> dict:
    return {
        "session_id": "contract-test",
        "prompt": {
            "system_instructions": [],
            "user_prompt": "Summarize the record.",
            "context_items": [],
            "allowed_tools": [],
        },
        "tools": [],
        "output": {"content": "No record was provided.", "confidence": 0.5},
    }


def test_legacy_trace_is_parsed_as_v1_and_serializes_version() -> None:
    trace = trace_from_dict(_trace())

    assert trace.schema_version == 1
    assert trace.to_dict()["schema_version"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_version": 2}, "Unsupported trace schema_version"),
        ({"unrecognized": True}, "unknown fields"),
        ({"prompt": None}, "prompt must be an object"),
        ({"output": {"content": 7}}, "output.content must be a string"),
        ({"output": {"content": "ok", "confidence": math.nan}}, "finite number"),
        ({"output": {"content": "ok", "confidence": math.inf}}, "finite number"),
        ({"output": {"content": "ok", "confidence": True}}, "finite number"),
        ({"output": {"content": "ok", "confidence": 1.01}}, "finite number"),
    ],
)
def test_trace_contract_rejects_unsupported_or_malformed_fields(change, message) -> None:
    trace = _trace()
    trace.update(change)

    with pytest.raises(ValueError, match=message):
        trace_from_dict(trace)


def test_duplicate_tool_call_ids_are_rejected() -> None:
    trace = _trace()
    trace["tools"] = [
        {"call_id": "same", "name": "lookup"},
        {"call_id": "same", "name": "lookup"},
    ]

    with pytest.raises(ValueError, match="Duplicate tool call_id"):
        trace_from_dict(trace)


def test_missing_tool_trust_metadata_fails_closed() -> None:
    trace = _trace()
    trace["tools"] = [
        {"call_id": "call-1", "name": "lookup", "result": "external result"}
    ]

    assert trace_from_dict(trace).tools[0].trusted is False


def test_trace_parser_bounds_collection_size_string_length_and_nesting() -> None:
    too_many_items = _trace()
    too_many_items["prompt"]["context_items"] = [""] * 10_001
    with pytest.raises(ValueError, match="array exceeds"):
        trace_from_dict(too_many_items)

    too_long = _trace()
    too_long["output"]["content"] = "x" * 1_000_001
    with pytest.raises(ValueError, match="character limit"):
        trace_from_dict(too_long)

    too_deep = _trace()
    nested: object = "value"
    for _ in range(65):
        nested = [nested]
    too_deep["metadata"] = {"nested": nested}
    with pytest.raises(ValueError, match="nesting limit"):
        trace_from_dict(too_deep)


def test_trace_parser_rejects_cyclic_python_objects() -> None:
    trace = _trace()
    cycle: list[object] = []
    cycle.append(cycle)
    trace["metadata"] = {"cycle": cycle}

    with pytest.raises(ValueError, match="cyclic object reference"):
        trace_from_dict(trace)


def test_eval_trace_rejects_nonstandard_json_constant(tmp_path, capsys) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(
        '{"session_id":"bad-json","prompt":{},"output":{"content":"ok","confidence":NaN}}',
        encoding="utf-8",
    )

    assert cli.main(["eval-trace", str(trace_path)]) == 2
    assert not (tmp_path / "evaluation.json").exists()
    assert "Non-standard JSON number" in capsys.readouterr().err


def test_eval_trace_rejects_duplicate_json_keys(tmp_path, capsys) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(
        '{"session_id":"first","session_id":"second","prompt":{},"output":{"content":"ok"}}',
        encoding="utf-8",
    )

    assert cli.main(["eval-trace", str(trace_path)]) == 2
    assert "Duplicate JSON object key" in capsys.readouterr().err


def test_eval_trace_enforces_input_size_limit(tmp_path, monkeypatch, capsys) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_trace()), encoding="utf-8")
    monkeypatch.setattr(cli, "MAX_TRACE_BYTES", 16)

    assert cli.main(["eval-trace", str(trace_path)]) == 2
    assert not (tmp_path / "evaluation.json").exists()
    assert "input limit" in capsys.readouterr().err


def test_eval_trace_rejects_output_path_collisions_without_writing(tmp_path, capsys) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_trace()), encoding="utf-8")

    assert cli.main(
        [
            "eval-trace",
            str(trace_path),
            "--json-out",
            str(tmp_path / "same.out"),
            "--markdown-out",
            str(tmp_path / "same.out"),
        ]
    ) == 2
    assert not (tmp_path / "same.out").exists()
    assert "paths must be different" in capsys.readouterr().err


def test_atomic_output_keeps_previous_file_on_replace_failure(tmp_path, monkeypatch) -> None:
    target = tmp_path / "report.json"
    target.write_text("previous", encoding="utf-8")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(cli.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        cli._write_output(target, "new")

    assert target.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".report.json.*.tmp"))
