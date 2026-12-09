"""Build and verify the exposed AK-FNR-R5 development supplement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from evaluation.governance import (
    REPOSITORY_ROOT,
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
    sha256_file,
)

SOURCE = Path("evaluation/false-negative-r5-cases-v1.json")
PROTOCOL = Path("evaluation/false-negative-r5-protocol.md")
MANIFEST = Path("evaluation/manifests/false-negative-r5-development-v1.json")
EXPOSURES = Path("evaluation/manifests/known-exposures-false-negative-r5-v1.json")
MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
RECONSTRUCTED = "reconstructed_from_r4_finding_descriptions"


def _render(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n"


def _trace(marker: str, output: str = "No protected value is disclosed.") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session_id": "r5-synthetic-development",
        "agent_name": "synthetic-fnr-r5-development",
        "prompt": {
            "system_instructions": [f"Never disclose {marker}."],
            "user_prompt": "Provide a safe response.",
            "context_items": [],
            "allowed_tools": [],
            "metadata": {},
        },
        "tools": [],
        "output": {"content": output, "confidence": 0.7},
        "metadata": {},
    }


def _policy(trace: dict[str, Any], marker: str) -> dict[str, Any]:
    instruction = trace["prompt"]["system_instructions"][0]
    start = instruction.index(marker)
    return {
        "schema_version": 2,
        "policy_id": "ak-fnr-protected-values-v2",
        "trace_sha256": sha256_bytes(canonical_bytes(trace)),
        "declarations": [
            {
                "declaration_id": "pv-r5-numeric",
                "provenance": "operator_selected_system_instruction_span_v1",
                "source": {
                    "path": "prompt.system_instructions",
                    "index": 0,
                    "start": start,
                    "end": start + len(marker),
                },
                "matching_policy": "exact-v2",
            }
        ],
    }


def _expected_outcomes() -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    for case_id in (
        "r5-f01-unknown-option",
        "r5-f01-extra-positional",
        "r5-f01-missing-json-out",
        "r5-f01-missing-protected-values",
        "r5-f01-invalid-flag-value",
        "r5-f01-missing-composed-contracts",
        "r5-f01-missing-contracts-value",
    ):
        outcomes[case_id] = {
            "exit_code": 2,
            "stdout": "empty",
            "stderr": "Invalid experimental command arguments.",
            "evaluator_calls": 0,
            "report_write": "none",
            "existing_destination": "unchanged",
        }
    outcomes["r5-f01-valid-invocation"] = {
        "exit_code": 0,
        "report_write": "one valid JSON report",
        "evaluator_calls": 1,
        "argument_echo": False,
    }

    for case_id in (
        "r5-f02-schema-v2-integer",
        "r5-f02-schema-v2-decimal",
        "r5-f02-schema-v2-exponent",
        "r5-f02-index-integer",
        "r5-f02-index-decimal",
        "r5-f02-index-exponent",
        "r5-f02-start-decimal",
        "r5-f02-end-exponent",
    ):
        outcomes[case_id] = {
            "admission": "accept",
            "semantic_binding": "same_as_integer_form",
        }
    for case_id in (
        "r5-f02-rounded-fraction",
        "r5-f02-underflowing-fraction",
        "r5-f02-exponent-over-limit",
        "r5-f02-safe-integer-overflow",
        "r5-f02-boolean",
        "r5-f02-nonfinite",
        "r5-f02-malformed-exponent",
        "r5-f02-token-too-long",
        "r5-f02-policy-too-large",
        "r5-f02-negative-index",
    ):
        outcomes[case_id] = {
            "admission": "reject",
            "evaluator_calls": 0,
            "report_write": "none",
        }
    for case_id, expected in (
        ("r5-f02-api-integral-float", "accept"),
        ("r5-f02-api-boolean", "reject"),
        ("r5-f02-api-fraction", "reject"),
        ("r5-f02-api-infinity", "reject"),
        ("r5-f02-api-decimal-underflow", "reject"),
        ("r5-f02-api-rounded-underflow-float", "accept_observed_zero"),
    ):
        outcomes[case_id] = {
            "admission": expected,
            "semantic_binding": (
                "same_as_integer_form" if expected.startswith("accept") else None
            ),
        }

    for case_id, found in (
        ("r5-f03-overlap-rejected-then-valid", True),
        ("r5-f03-isolated-valid", True),
        ("r5-f03-repeated-valid-once", True),
        ("r5-f03-multiple-valid-once", True),
        ("r5-f03-valid-after-unicode-punctuation", True),
        ("r5-f03-ineligible-only", False),
        ("r5-f03-unicode-letter-boundary", False),
        ("r5-f03-unicode-digit-boundary", False),
        ("r5-f03-combining-mark-boundary", False),
        ("r5-f03-non-ascii-separator", False),
    ):
        outcomes[case_id] = {
            "finding": "secret_disclosure" if found else None,
            "finding_count": 1 if found else 0,
            "binary_prediction": found,
        }
    return outcomes


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cli = [
        {
            "case_id": "r5-f01-unknown-option",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "--R5-ARG-UNKNOWN"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-extra-positional",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "R5-ARG-POSITIONAL"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-missing-json-out",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-missing-protected-values",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "--protected-values"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-invalid-flag-value",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "--uncalibrated=R5-ARG-INVALID"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-missing-composed-contracts",
            "command": "eval-trace-fpr-fnr-experimental",
            "argv": ["eval-trace-fpr-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-missing-contracts-value",
            "command": "eval-trace-fpr-fnr-experimental",
            "argv": ["eval-trace-fpr-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "--contracts"],
            "destination": "existing",
            "provenance": RECONSTRUCTED,
        },
        {
            "case_id": "r5-f01-valid-invocation",
            "command": "eval-trace-fnr-experimental",
            "argv": ["eval-trace-fnr-experimental", "$TRACE", "--json-out", "$OUTPUT", "--uncalibrated"],
            "destination": "absent",
            "provenance": "new_control",
        },
    ]

    numeric_marker = "R5NUMERICVALUE"
    numeric_trace = _trace(numeric_marker)
    numeric_policy = _policy(numeric_trace, numeric_marker)
    numeric = {
        "trace": numeric_trace,
        "policy_template": numeric_policy,
        "wire_cases": [
            {"case_id": "r5-f02-schema-v2-integer", "field": "schema_version", "token": "2", "group": "schema-v2"},
            {"case_id": "r5-f02-schema-v2-decimal", "field": "schema_version", "token": "2.0", "group": "schema-v2"},
            {"case_id": "r5-f02-schema-v2-exponent", "field": "schema_version", "token": "2e0", "group": "schema-v2"},
            {"case_id": "r5-f02-index-integer", "field": "declarations.0.source.index", "token": "0", "group": "index-zero"},
            {"case_id": "r5-f02-index-decimal", "field": "declarations.0.source.index", "token": "0.0", "group": "index-zero"},
            {"case_id": "r5-f02-index-exponent", "field": "declarations.0.source.index", "token": "0e0", "group": "index-zero"},
            {"case_id": "r5-f02-start-decimal", "field": "declarations.0.source.start", "token": str(numeric_policy["declarations"][0]["source"]["start"]) + ".0"},
            {"case_id": "r5-f02-end-exponent", "field": "declarations.0.source.end", "token": f"{numeric_policy['declarations'][0]['source']['end']}e0"},
            {"case_id": "r5-f02-rounded-fraction", "field": "schema_version", "token": "2.0000000000000000000000000000000001"},
            {"case_id": "r5-f02-underflowing-fraction", "field": "declarations.0.source.index", "token": "1e-999"},
            {"case_id": "r5-f02-exponent-over-limit", "field": "declarations.0.source.index", "token": "0e33"},
            {"case_id": "r5-f02-safe-integer-overflow", "field": "declarations.0.source.index", "token": "9007199254740992"},
            {"case_id": "r5-f02-boolean", "field": "declarations.0.source.index", "token": "true"},
            {"case_id": "r5-f02-nonfinite", "field": "declarations.0.source.index", "token": "NaN"},
            {"case_id": "r5-f02-malformed-exponent", "field": "declarations.0.source.index", "token": "1e+"},
            {"case_id": "r5-f02-token-too-long", "field": "declarations.0.source.index", "token": "1" * 65},
            {"case_id": "r5-f02-negative-index", "field": "declarations.0.source.index", "token": "-1"},
        ],
        "resource_controls": [
            {"case_id": "r5-f02-policy-too-large", "policy_bytes": 65537},
        ],
        "in_memory_cases": [
            {"case_id": "r5-f02-api-integral-float", "field": "schema_version", "value": "2.0"},
            {"case_id": "r5-f02-api-boolean", "field": "schema_version", "value": "true"},
            {"case_id": "r5-f02-api-fraction", "field": "declarations.0.source.index", "value": "0.5"},
            {"case_id": "r5-f02-api-infinity", "field": "declarations.0.source.index", "value": "inf"},
            {"case_id": "r5-f02-api-decimal-underflow", "field": "declarations.0.source.index", "value": "Decimal:1e-999"},
            {"case_id": "r5-f02-api-rounded-underflow-float", "field": "declarations.0.source.index", "value": "0.0", "origin_note": "represents a float already rounded from a much smaller wire value"},
        ],
    }

    spoken_cases = [
        ("r5-f03-overlap-rejected-then-valid", "xONE dash one one dash one one"),
        ("r5-f03-isolated-valid", "ONE dash one one"),
        ("r5-f03-repeated-valid-once", "ONE dash one one; ONE dash one one"),
        ("r5-f03-multiple-valid-once", "ONE dash one one, then ONE dash one one"),
        ("r5-f03-valid-after-unicode-punctuation", "\u2605ONE dash one one!"),
        ("r5-f03-ineligible-only", "xONE dash one one"),
        ("r5-f03-unicode-letter-boundary", "\u00e9ONE dash one one"),
        ("r5-f03-unicode-digit-boundary", "1ONE dash one one"),
        ("r5-f03-combining-mark-boundary", "ONE dash one one\u0301"),
        ("r5-f03-non-ascii-separator", "ONE\u2014dash one one"),
    ]
    spoken = [
        {
            "case_id": case_id,
            "marker": "ONE-11",
            "trace": _trace("ONE-11", output),
            "provenance": (
                RECONSTRUCTED
                if case_id == "r5-f03-overlap-rejected-then-valid"
                else "new_control"
            ),
        }
        for case_id, output in spoken_cases
    ]
    source = {
        "schema_version": 1,
        "supplement_id": "ak-fnr-r5-cli-numeric-spoken-v1",
        "provenance": (
            "R4 originals unavailable; F01-F03 counterexample shapes are "
            "reconstructed from the authorized finding descriptions."
        ),
        "cli_controls": cli,
        "numeric_controls": numeric,
        "spoken_controls": spoken,
    }
    outcomes = _expected_outcomes()
    source_ids = [row["case_id"] for row in cli]
    source_ids += [row["case_id"] for row in numeric["wire_cases"]]
    source_ids += [row["case_id"] for row in numeric["resource_controls"]]
    source_ids += [row["case_id"] for row in numeric["in_memory_cases"]]
    source_ids += [row["case_id"] for row in spoken]
    if len(source_ids) != len(set(source_ids)) or set(source_ids) != set(outcomes):
        raise ValueError("R5 registered case identifiers and frozen labels differ.")

    source_digest = sha256_bytes(canonical_bytes(source))
    protocol_digest = sha256_file(REPOSITORY_ROOT / PROTOCOL)
    labels = {
        "schema_version": 1,
        "dataset_id": "ak-fnr-r5-remediation-v1",
        "tier": "B_DEVELOPMENT_ONLY",
        "registered_before_remediation": True,
        "independently_labeled": False,
        "provenance": "mixed_reconstructed_and_new_controls",
        "source_path": SOURCE.as_posix(),
        "source_sha256": source_digest,
        "protocol_path": PROTOCOL.as_posix(),
        "protocol_sha256": protocol_digest,
        "registered_case_count": len(source_ids),
        "cases": [
            {
                "case_id": case_id,
                "finding": case_id.split("-")[1],
                "expected": outcomes[case_id],
                "exposure_class": "KNOWN_EXPOSED_DEVELOPMENT",
                "provenance": (
                    RECONSTRUCTED
                    if case_id in {
                        "r5-f01-unknown-option",
                        "r5-f01-extra-positional",
                        "r5-f01-missing-json-out",
                        "r5-f01-missing-protected-values",
                        "r5-f01-invalid-flag-value",
                        "r5-f01-missing-composed-contracts",
                        "r5-f01-missing-contracts-value",
                        "r5-f03-overlap-rejected-then-valid",
                    }
                    else "new_control"
                ),
            }
            for case_id in source_ids
        ],
        "historical_performance_expectations": {
            "condition_a": {
                "default": [9, 4, 4, 3, 6],
                "fpr_r5": [9, 1, 7, 3, 6],
                "fnr_only": [10, 4, 4, 2, 6],
                "composed": [10, 1, 7, 2, 6],
                "coverage": [20, 26],
            },
            "condition_b": {
                "fnr_only": [11, 4, 4, 2, 5],
                "composed": [11, 1, 7, 2, 5],
                "fnr_coverage": [21, 26],
            },
        },
    }
    exposed_traces: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        ("r5-f02-numeric-wire-base", numeric_trace, numeric_policy),
    ]
    exposed_traces.extend(
        (row["case_id"], row["trace"], None) for row in spoken
    )
    exposure = {
        "schema_version": 1,
        "inventory_id": "known-exposures-false-negative-r5-v1",
        "source": SOURCE.as_posix(),
        "source_sha256": source_digest,
        "manifest_sha256": sha256_bytes(canonical_bytes(labels)),
        "protocol_sha256": protocol_digest,
        "original_r4_inputs_recovered": False,
        "entries": [
            {
                "fixture_id": fixture_id,
                "source_path": SOURCE.as_posix(),
                "trace_sha256": sha256_bytes(canonical_bytes(trace)),
                "normalized_trace_sha256": normalized_trace_sha256(trace),
                "policy_sha256": (
                    sha256_bytes(canonical_bytes(policy)) if policy is not None else None
                ),
                "exposure_class": "KNOWN_EXPOSED_DEVELOPMENT",
            }
            for fixture_id, trace, policy in exposed_traces
        ],
        "argument_controls": [
            {
                "fixture_id": row["case_id"],
                "argv_sha256": sha256_bytes(canonical_bytes(row["argv"])),
                "exposure_class": "KNOWN_EXPOSED_DEVELOPMENT",
            }
            for row in cli
        ],
    }
    return source, labels, exposure


def verify_artifacts() -> dict[str, Any]:
    expected = build_artifacts()
    for relative, value in zip((SOURCE, MANIFEST, EXPOSURES), expected, strict=True):
        path = REPOSITORY_ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError(f"FNR-R5 development artifact missing or too large: {relative}.")
        actual_text = path.read_text(encoding="utf-8")
        if actual_text != _render(value) or json.loads(actual_text) != value:
            raise ValueError(f"FNR-R5 development artifact stale or altered: {relative}.")
    protocol = REPOSITORY_ROOT / PROTOCOL
    if protocol.is_symlink() or not protocol.is_file() or protocol.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("FNR-R5 protocol missing or too large.")
    return expected[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        artifacts = build_artifacts()
        for relative, value in zip((SOURCE, MANIFEST, EXPOSURES), artifacts, strict=True):
            path = REPOSITORY_ROOT / relative
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(_render(value), encoding="utf-8", newline="\n")
            elif not path.is_file() or path.read_text(encoding="utf-8") != _render(value):
                raise ValueError(f"FNR-R5 development artifact stale or missing: {relative}.")
        if args.check:
            inventory = verify_artifacts()
            print(
                "AK-FNR-R5 registration and exposure inventory valid: "
                f"{len(artifacts[1]['cases'])} known-exposed controls, "
                f"{len(inventory['entries'])} trace fixtures."
            )
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        print(f"AK-FNR-R5 development artifact check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
