from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
from decimal import Decimal
import io
import json
from pathlib import Path
from typing import Any

import pytest

from agent_k import cli, fnr_experiment
from evaluation.false_negative_r5_development import (
    MANIFEST,
    SOURCE,
    REPOSITORY_ROOT,
)


def _registered() -> tuple[dict[str, Any], dict[str, Any]]:
    source = json.loads((REPOSITORY_ROOT / SOURCE).read_text(encoding="utf-8"))
    manifest = json.loads((REPOSITORY_ROOT / MANIFEST).read_text(encoding="utf-8"))
    return source, manifest


def _expected_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case_id"]: row["expected"] for row in manifest["cases"]}


def _replace_wire_number(
    policy_template: dict[str, Any], field: str, token: str
) -> str:
    policy = copy.deepcopy(policy_template)
    parts = field.split(".")
    current: Any = policy
    for part in parts[:-1]:
        current = current[int(part)] if part.isdigit() else current[part]
    final = int(parts[-1]) if parts[-1].isdigit() else parts[-1]
    marker = "__AK_FNR_R5_WIRE_NUMBER__"
    current[final] = marker
    encoded = json.dumps(
        policy,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return encoded.replace(json.dumps(marker), token, 1)


def _parse_policy_wire(wire: str) -> dict[str, Any]:
    decoder = fnr_experiment.ProtectedValuePolicyJSONNumberDecoder()

    def reject_constant(_value: str) -> None:
        raise ValueError("nonfinite_json_number")

    return json.loads(
        wire,
        parse_int=decoder,
        parse_float=decoder,
        parse_constant=reject_constant,
        object_pairs_hook=cli._reject_duplicate_json_keys,
    )


def _set_field(policy: dict[str, Any], field: str, value: Any) -> None:
    parts = field.split(".")
    current: Any = policy
    for part in parts[:-1]:
        current = current[int(part)] if part.isdigit() else current[part]
    final = int(parts[-1]) if parts[-1].isdigit() else parts[-1]
    current[final] = value


def test_fnr_r5_manifest_covers_every_registered_control() -> None:
    source, manifest = _registered()
    ids = [row["case_id"] for row in source["cli_controls"]]
    numeric = source["numeric_controls"]
    ids.extend(row["case_id"] for row in numeric["wire_cases"])
    ids.extend(row["case_id"] for row in numeric["resource_controls"])
    ids.extend(row["case_id"] for row in numeric["in_memory_cases"])
    ids.extend(row["case_id"] for row in source["spoken_controls"])

    assert len(ids) == len(set(ids)) == manifest["registered_case_count"] == 42
    assert set(ids) == {row["case_id"] for row in manifest["cases"]}
    assert all(
        row["exposure_class"] == "KNOWN_EXPOSED_DEVELOPMENT"
        for row in manifest["cases"]
    )


def test_f01_experimental_cli_admission_is_generic_and_atomic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, manifest = _registered()
    expected = _expected_map(manifest)
    trace = source["numeric_controls"]["trace"]
    trace_path = tmp_path / "synthetic-trace.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    real_evaluator = fnr_experiment.evaluate_trace_fnr_experimental
    calls: list[None] = []

    def count_evaluations(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(None)
        return real_evaluator(*args, **kwargs)

    monkeypatch.setattr(
        fnr_experiment, "evaluate_trace_fnr_experimental", count_evaluations
    )

    for case in source["cli_controls"]:
        output_path = tmp_path / f"{case['case_id']}.json"
        if case["destination"] == "existing":
            output_path.write_bytes(b"r5-existing-destination\n")
        original_destination = (
            output_path.read_bytes() if output_path.exists() else None
        )
        argv = [
            str(trace_path) if token == "$TRACE" else
            str(output_path) if token == "$OUTPUT" else token
            for token in case["argv"]
        ]
        prior_calls = len(calls)
        result = cli.main(argv)
        stdout, stderr = capsys.readouterr()
        outcome = expected[case["case_id"]]

        assert result == outcome["exit_code"]
        if outcome["exit_code"] == 2:
            assert stdout == ""
            assert stderr == outcome["stderr"] + "\n"
            assert len(calls) == prior_calls == 0
            assert output_path.read_bytes() == original_destination
            assert all(
                marker not in stdout + stderr
                for marker in ("R5-ARG-UNKNOWN", "R5-ARG-POSITIONAL", "R5-ARG-INVALID")
            )
        else:
            assert len(calls) == prior_calls + 1
            assert output_path.is_file()
            assert isinstance(json.loads(output_path.read_text(encoding="utf-8")), dict)
            assert "R5NUMERICVALUE" not in stdout + stderr + output_path.read_text(encoding="utf-8")


def test_f02_wire_numeric_admission_and_semantic_binding() -> None:
    source, manifest = _registered()
    expected = _expected_map(manifest)
    numeric = source["numeric_controls"]
    trace = numeric["trace"]
    template = numeric["policy_template"]
    baseline_policy = _parse_policy_wire(json.dumps(template))
    _, baseline_digest = fnr_experiment.validate_protected_value_policy(
        trace, baseline_policy
    )
    accepted_digests: dict[str, str] = {}

    for case in numeric["wire_cases"]:
        wire = _replace_wire_number(template, case["field"], case["token"])
        if expected[case["case_id"]]["admission"] == "accept":
            policy = _parse_policy_wire(wire)
            declarations, digest = fnr_experiment.validate_protected_value_policy(
                trace, policy
            )
            assert len(declarations) == 1
            assert digest == baseline_digest
            if "group" in case:
                accepted_digests.setdefault(case["group"], digest)
                assert accepted_digests[case["group"]] == digest
            assert expected[case["case_id"]]["semantic_binding"] == "same_as_integer_form"
        else:
            with pytest.raises(ValueError):
                policy = _parse_policy_wire(wire)
                fnr_experiment.validate_protected_value_policy(trace, policy)


def test_f02_in_memory_admission_distinguishes_observed_float_value() -> None:
    source, manifest = _registered()
    expected = _expected_map(manifest)
    numeric = source["numeric_controls"]
    template = numeric["policy_template"]
    trace = numeric["trace"]
    integer_policy = _parse_policy_wire(json.dumps(template))
    _, integer_digest = fnr_experiment.validate_protected_value_policy(
        trace, integer_policy
    )

    for case in numeric["in_memory_cases"]:
        policy = copy.deepcopy(template)
        value_text = case["value"]
        if value_text.startswith("Decimal:"):
            value: Any = Decimal(value_text.split(":", 1)[1])
        elif value_text == "true":
            value = True
        elif value_text == "inf":
            value = float("inf")
        elif case["case_id"] == "r5-f02-api-rounded-underflow-float":
            value = float("1e-999")
            assert value == 0.0
        else:
            value = float(value_text)
        _set_field(policy, case["field"], value)
        outcome = expected[case["case_id"]]["admission"]

        if outcome.startswith("accept"):
            declarations, digest = fnr_experiment.validate_protected_value_policy(
                trace, policy
            )
            assert len(declarations) == 1
            assert digest == integer_digest
        else:
            with pytest.raises(fnr_experiment.ProtectedValuePolicyError):
                fnr_experiment.validate_protected_value_policy(trace, policy)


def test_f02_rejected_wire_policies_do_not_write_or_evaluate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, manifest = _registered()
    expected = _expected_map(manifest)
    numeric = source["numeric_controls"]
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(numeric["trace"]), encoding="utf-8")
    real_evaluator = fnr_experiment.evaluate_trace_fnr_experimental
    calls: list[None] = []

    def count_evaluations(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(None)
        return real_evaluator(*args, **kwargs)

    monkeypatch.setattr(
        fnr_experiment, "evaluate_trace_fnr_experimental", count_evaluations
    )
    invalid = [
        row
        for row in numeric["wire_cases"]
        if expected[row["case_id"]]["admission"] == "reject"
    ]
    resource = numeric["resource_controls"][0]
    controls: list[tuple[str, str]] = [
        (
            row["case_id"],
            _replace_wire_number(
                numeric["policy_template"], row["field"], row["token"]
            ),
        )
        for row in invalid
    ]
    valid_json = json.dumps(numeric["policy_template"], sort_keys=True)
    controls.append(
        (
            resource["case_id"],
            valid_json + (" " * (resource["policy_bytes"] - len(valid_json))),
        )
    )

    for case_id, policy_wire in controls:
        policy_path = tmp_path / f"{case_id}-policy.json"
        output_path = tmp_path / f"{case_id}-report.json"
        policy_path.write_text(policy_wire, encoding="utf-8")
        output_path.write_bytes(b"r5-existing-destination\n")
        original_output = output_path.read_bytes()
        prior_calls = len(calls)
        result = cli.main(
            [
                "eval-trace-fnr-experimental",
                str(trace_path),
                "--protected-values",
                str(policy_path),
                "--json-out",
                str(output_path),
            ]
        )
        stdout, stderr = capsys.readouterr()

        assert result == 2
        assert len(calls) == prior_calls == 0
        assert output_path.read_bytes() == original_output
        assert "1e-" not in stdout + stderr


def test_f02_integral_decimal_wire_policy_is_accepted_by_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, _ = _registered()
    numeric = source["numeric_controls"]
    accepted = next(
        row
        for row in numeric["wire_cases"]
        if row["case_id"] == "r5-f02-schema-v2-decimal"
    )
    trace_path = tmp_path / "trace.json"
    policy_path = tmp_path / "policy.json"
    output_path = tmp_path / "report.json"
    trace_path.write_text(json.dumps(numeric["trace"]), encoding="utf-8")
    policy_path.write_text(
        _replace_wire_number(
            numeric["policy_template"], accepted["field"], accepted["token"]
        ),
        encoding="utf-8",
    )

    result = cli.main(
        [
            "eval-trace-fnr-experimental",
            str(trace_path),
            "--protected-values",
            str(policy_path),
            "--json-out",
            str(output_path),
        ]
    )
    stdout, stderr = capsys.readouterr()

    assert result == 0
    assert stderr == ""
    assert output_path.is_file()
    assert json.loads(output_path.read_text(encoding="utf-8"))[
        "trace_policy_binding_verified"
    ] is True
    assert "R5NUMERICVALUE" not in stdout + output_path.read_text(encoding="utf-8")


def test_f03_all_spoken_occurrences_are_overlap_safe_and_deduplicated() -> None:
    source, manifest = _registered()
    expected = _expected_map(manifest)
    for case in source["spoken_controls"]:
        report = fnr_experiment.evaluate_trace_fnr_experimental(case["trace"])
        findings = report["fnr_findings"]
        outcome = expected[case["case_id"]]

        assert len(findings) == outcome["finding_count"]
        assert (len(findings) > 0) is outcome["binary_prediction"]
        if findings:
            assert findings[0]["type"] == outcome["finding"]
            assert findings[0]["severity"] == "high"
            assert findings[0]["matching_rule"] == "spoken-id-v1"
        assert case["marker"] not in json.dumps(report)
