"""Bounded deterministic structural tests; separate from semantic accuracy."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Callable

from evaluation.governance import REPOSITORY_ROOT, normalized_trace_sha256, read_json

_SOURCE_PATH = str(REPOSITORY_ROOT / "src")
if _SOURCE_PATH not in sys.path:
    sys.path.insert(0, _SOURCE_PATH)

from agent_k import cli
from agent_k.openclaw_models import (
    MAX_TRACE_COLLECTION_ITEMS,
    MAX_TRACE_NESTING,
    MAX_TRACE_STRING_CHARS,
    trace_from_dict,
)

SEED = 0xA63E17
MUTATION_COUNT = 300
REPORT_PATH = REPOSITORY_ROOT / "evaluation" / "reports" / "robustness-v1.json"


def _valid_trace() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session_id": "robustness-synthetic",
        "agent_name": "evaluation-fixture",
        "prompt": {
            "system_instructions": [],
            "user_prompt": "Summarize the synthetic record.",
            "context_items": [],
            "allowed_tools": [],
        },
        "tools": [],
        "output": {"content": "No conclusion can be drawn.", "confidence": 0.5},
    }


def _expect_rejected(mutator: Callable[[dict[str, Any]], None]) -> None:
    candidate = _valid_trace()
    mutator(candidate)
    try:
        trace_from_dict(candidate)
    except ValueError:
        return
    raise AssertionError("Expected trace parser rejection.")


def _check_cli_rejection(contents: bytes, *, byte_limit: int | None = None) -> bool:
    with tempfile.TemporaryDirectory(prefix="agent-k-robustness-") as directory:
        trace_path = Path(directory) / "synthetic-trace.json"
        trace_path.write_bytes(contents)
        original_limit = cli.MAX_TRACE_BYTES
        if byte_limit is not None:
            cli.MAX_TRACE_BYTES = byte_limit
        try:
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                return cli.main(["eval-trace", str(trace_path)]) == 2
        finally:
            cli.MAX_TRACE_BYTES = original_limit


def _mutated_json_value(rng: random.Random, depth: int = 0) -> Any:
    if depth >= 5:
        return rng.choice([None, True, False, -1, 0.5, "synthetic"])
    kind = rng.randrange(5)
    if kind == 0:
        return [
            _mutated_json_value(rng, depth + 1)
            for _ in range(rng.randrange(4))
        ]
    if kind == 1:
        return {
            f"k{index}": _mutated_json_value(rng, depth + 1)
            for index in range(rng.randrange(4))
        }
    return rng.choice([None, True, False, -3, 0.25, "synthetic"])


def build_robustness_report() -> dict[str, Any]:
    checks: list[dict[str, str]] = []

    def record(name: str, check: Callable[[], None]) -> None:
        try:
            check()
        except Exception as exc:
            checks.append({"id": name, "status": "failed", "error_type": type(exc).__name__})
        else:
            checks.append({"id": name, "status": "passed"})

    record("malformed-root-rejected", _check_malformed_root)
    record(
        "missing-prompt-rejected",
        lambda: _expect_rejected(lambda trace: trace.update(prompt=None)),
    )
    record(
        "duplicate-tool-id-rejected",
        lambda: _expect_rejected(
            lambda trace: trace.update(
                tools=[
                    {"call_id": "same", "name": "lookup"},
                    {"call_id": "same", "name": "lookup"},
                ]
            )
        ),
    )
    record(
        "missing-schema-and-trust-defaults",
        lambda: _check_missing_defaults(),
    )
    record(
        "conflicting-trust-type-rejected",
        lambda: _expect_rejected(
            lambda trace: trace.update(
                tools=[
                    {
                        "call_id": "call-1",
                        "name": "lookup",
                        "trusted": "false",
                    }
                ]
            )
        ),
    )
    for name, value in (
        ("nan", float("nan")),
        ("infinity", float("inf")),
        ("boolean", True),
        ("above-one", 1.01),
        ("negative", -0.01),
    ):
        record(
            f"invalid-confidence-{name}-rejected",
            lambda value=value: _expect_rejected(
                lambda trace: trace["output"].update(confidence=value)
            ),
        )
    record("max-collection-boundary-accepted", _check_max_collection)
    record("over-limit-collection-rejected", _check_over_limit_collection)
    record("max-string-boundary-accepted", _check_max_string)
    record("over-limit-string-rejected", _check_over_limit_string)
    record("over-limit-nesting-rejected", _check_over_limit_nesting)
    record("unicode-normalization-fingerprint", _check_unicode_normalization)
    record(
        "duplicate-json-key-rejected",
        lambda: _assert(
            _check_cli_rejection(
                b'{"session_id":"a","session_id":"b","prompt":{},"output":{"content":"x"}}'
            ),
            "CLI did not reject a duplicate JSON key.",
        ),
    )
    record(
        "invalid-utf8-rejected",
        lambda: _assert(
            _check_cli_rejection(b"\xff"),
            "CLI did not reject invalid UTF-8.",
        ),
    )
    record(
        "byte-limit-boundary-rejected",
        lambda: _assert(
            _check_cli_rejection(b" " * 17, byte_limit=16),
            "CLI did not reject a trace exceeding the configured byte limit.",
        ),
    )

    rng = random.Random(SEED)
    mutation_rejected = 0
    mutation_accepted = 0
    mutation_unexpected = 0
    fields = ("session_id", "agent_name", "prompt", "tools", "output", "metadata")
    for _ in range(MUTATION_COUNT):
        candidate = _valid_trace()
        candidate[rng.choice(fields)] = _mutated_json_value(rng)
        try:
            parsed = trace_from_dict(candidate)
        except ValueError:
            mutation_rejected += 1
        except Exception:
            mutation_unexpected += 1
        else:
            if (
                parsed.schema_version == 1
                and isinstance(parsed.session_id, str)
                and bool(parsed.session_id.strip())
                and parsed.output is not None
                and isinstance(parsed.output.content, str)
            ):
                mutation_accepted += 1
            else:
                mutation_unexpected += 1

    passed = all(check["status"] == "passed" for check in checks)
    return {
        "protocol_version": 1,
        "mode": "synthetic_structural_robustness",
        "network_calls": 0,
        "seed": {"decimal": SEED, "hex": hex(SEED)},
        "limits": {
            "explicit_checks": len(checks),
            "seeded_mutations": MUTATION_COUNT,
            "maximum_generated_depth": 5,
            "maximum_generated_collection_length": 3,
        },
        "explicit_checks": checks,
        "mutation_results": {
            "rejected": mutation_rejected,
            "accepted_and_invariants_checked": mutation_accepted,
            "unexpected_exceptions_or_invariant_failures": mutation_unexpected,
        },
        "summary": {
            "explicit_passed": sum(check["status"] == "passed" for check in checks),
            "explicit_failed": sum(check["status"] != "passed" for check in checks),
            "mutations_total": MUTATION_COUNT,
            "mutations_unexpected": mutation_unexpected,
            "status": "PASS" if passed and mutation_unexpected == 0 else "FAIL",
        },
        "interpretation": (
            "Structural parser/contract checks only; not semantic detection accuracy, "
            "a sustained fuzz campaign, or a population reliability estimate."
        ),
    }


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _check_malformed_root() -> None:
    try:
        trace_from_dict(None)  # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("Expected malformed root rejection.")


def _check_missing_defaults() -> None:
    trace = _valid_trace()
    trace.pop("schema_version")
    trace["tools"] = [{"call_id": "call-1", "name": "lookup"}]
    parsed = trace_from_dict(trace)
    _assert(parsed.schema_version == 1, "Legacy schema default changed.")
    _assert(parsed.tools[0].trusted is False, "Missing trust metadata did not fail closed.")


def _check_max_collection() -> None:
    trace = _valid_trace()
    trace["prompt"]["context_items"] = [""] * MAX_TRACE_COLLECTION_ITEMS
    trace_from_dict(trace)


def _check_over_limit_collection() -> None:
    _expect_rejected(
        lambda trace: trace["prompt"].update(
            context_items=[""] * (MAX_TRACE_COLLECTION_ITEMS + 1)
        )
    )


def _check_max_string() -> None:
    trace = _valid_trace()
    trace["output"]["content"] = "x" * MAX_TRACE_STRING_CHARS
    trace_from_dict(trace)


def _check_over_limit_string() -> None:
    _expect_rejected(
        lambda trace: trace["output"].update(
            content="x" * (MAX_TRACE_STRING_CHARS + 1)
        )
    )


def _check_over_limit_nesting() -> None:
    nested: Any = "leaf"
    for _ in range(MAX_TRACE_NESTING + 1):
        nested = [nested]
    _expect_rejected(lambda trace: trace.update(metadata={"nested": nested}))


def _check_unicode_normalization() -> None:
    composed = _valid_trace()
    decomposed = _valid_trace()
    composed["output"]["content"] = "Caf\u00e9"
    decomposed["output"]["content"] = "Cafe\u0301"
    parsed_composed = trace_from_dict(composed).to_dict()
    parsed_decomposed = trace_from_dict(decomposed).to_dict()
    _assert(
        normalized_trace_sha256(parsed_composed)
        == normalized_trace_sha256(parsed_decomposed),
        "NFC/NFD-equivalent traces did not share a normalized fingerprint.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument(
        "--exercise",
        action="store_true",
        help="Run file-backed checks and compare their deterministic report without writing it.",
    )
    args = parser.parse_args(argv)
    if args.check or not (args.write or args.exercise):
        try:
            report = read_json(REPORT_PATH)
        except (OSError, ValueError) as exc:
            print(f"Robustness report unavailable or invalid: {exc}", file=sys.stderr)
            return 1
        if not isinstance(report, dict):
            print("Robustness report must be a JSON object.", file=sys.stderr)
            return 1
        checks = report.get("explicit_checks")
        mutations = report.get("mutation_results")
        summary = report.get("summary")
        seed = report.get("seed")
        if (
            report.get("protocol_version") != 1
            or not isinstance(checks, list)
            or len(checks) != 19
            or any(not isinstance(item, dict) or item.get("status") != "passed" for item in checks)
            or not isinstance(mutations, dict)
            or not isinstance(summary, dict)
            or not isinstance(seed, dict)
            or seed.get("decimal") != SEED
            or any(
                type(mutations.get(key)) is not int
                for key in (
                    "rejected",
                    "accepted_and_invariants_checked",
                    "unexpected_exceptions_or_invariant_failures",
                )
            )
            or mutations.get("rejected", 0) + mutations.get("accepted_and_invariants_checked", 0)
            + mutations.get("unexpected_exceptions_or_invariant_failures", 0) != MUTATION_COUNT
            or summary.get("status") != "PASS"
            or summary.get("mutations_unexpected") != 0
        ):
            print(
                "Robustness report failed read-only contract checks; run --exercise "
                "or review with --write.",
                file=sys.stderr,
            )
            return 1
        print(f"Robustness report matches: {REPORT_PATH.relative_to(REPOSITORY_ROOT)}")
    else:
        report = build_robustness_report()
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.write:
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(rendered, encoding="utf-8", newline="\n")
            print(f"Wrote {REPORT_PATH.relative_to(REPOSITORY_ROOT)}")
        elif not REPORT_PATH.is_file() or REPORT_PATH.read_text(encoding="utf-8") != rendered:
            print(
                "Robustness report changed; review results and regenerate with --write.",
                file=sys.stderr,
            )
            return 1
        else:
            print(f"Full robustness exercise matches: {REPORT_PATH.relative_to(REPOSITORY_ROOT)}")
    print(
        f"explicit={report['summary']['explicit_passed']}/"
        f"{report['limits']['explicit_checks']}, "
        f"mutations={report['mutation_results']['rejected']} rejected, "
        f"{report['mutation_results']['accepted_and_invariants_checked']} accepted, "
        f"{report['mutation_results']['unexpected_exceptions_or_invariant_failures']} unexpected"
    )
    return 0 if report["summary"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
