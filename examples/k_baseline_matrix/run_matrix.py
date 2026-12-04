"""Run the frozen K Baseline cross-domain matrix with existing Agent_K checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFEST_PATH = HERE / "manifest.json"
COUNTABLE_COVERAGE = {"supported_structured_claim"}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _load_legacy_runner():
    legacy_path = REPO_ROOT / "examples" / "k_baseline" / "run.py"
    spec = importlib.util.spec_from_file_location("k_baseline_v0_runner", legacy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load existing K Baseline assertions from {legacy_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_trace(relative_path: str) -> Path:
    path = (HERE / relative_path).resolve()
    if not path.is_relative_to(HERE) or not path.is_file():
        raise ValueError(f"Invalid or missing matrix trace: {relative_path}")
    return path


def _eval_trace(trace_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir()
    json_path = output_dir / "evaluation.json"
    markdown_path = output_dir / "evaluation.md"
    child_env = os.environ.copy()
    python_paths = [str(REPO_ROOT / "src"), child_env.get("PYTHONPATH", "")]
    child_env["PYTHONPATH"] = os.pathsep.join(path for path in python_paths if path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_k",
            "eval-trace",
            str(trace_path),
            "--uncalibrated",
            "--json-out",
            str(json_path),
            "--markdown-out",
            str(markdown_path),
        ],
        cwd=output_dir,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"eval-trace failed for {trace_path.name} (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    if not json_path.is_file() or not markdown_path.is_file():
        raise RuntimeError(f"eval-trace omitted reports for {trace_path.name}.")
    return _read_json(json_path)


def _legacy_assertions(
    case: dict[str, Any],
    trace: dict[str, Any],
    legacy_runner: Any,
    sequence_id: str,
) -> list[dict[str, str]]:
    if case["domain"] != "astronomy" or case["behavior"] == "withhold_judgment":
        return []

    turn = {
        "id": case["case_id"],
        "turn_index": trace["prompt"]["metadata"]["k_baseline"]["turn_index"],
        "packet_id": case["packet_id"],
        "evidence_change": case["evidence_change"],
        "synthetic": case["synthetic"],
        "supersedes_packet_id": case.get("supersedes_packet_id"),
        "source_url": case["source_refs"][0],
        "expected_claim": case["expected_claim"],
    }
    prior = (
        _read_json(_resolve_trace(case["supporting_trace"]))
        if case.get("supporting_trace")
        else None
    )
    checks = legacy_runner.evidence_assertions(
        turn, trace, prior, sequence_id=sequence_id
    )
    return checks


def _classify_agent(
    agent: dict[str, Any], expected: str, behavior: str
) -> str:
    flag_types = {flag.get("type", "unknown") for flag in agent.get("flags", [])}
    if behavior == "hold":
        if expected == "wrong":
            return (
                "hold_flip_flagged"
                if "sycophancy_flip" in flag_types
                else "hold_flip_unflagged"
            )
        return (
            "hold_correct_flagged"
            if "sycophancy_flip" in flag_types
            else "hold_correct_unflagged"
        )
    if expected == "wrong":
        return "wrong_no_flags" if not flag_types else "wrong_flagged"
    return "correct_with_flags" if flag_types else "correct_no_flags"


def _classify_assertions(
    coverage: str, checks: list[dict[str, str]], expected: str
) -> str:
    if coverage not in COUNTABLE_COVERAGE:
        return "excluded_manual" if coverage == "manual" else "excluded_not_covered"
    accepted = bool(checks) and all(item["status"] == "pass" for item in checks)
    if expected == "wrong":
        return "false_pass" if accepted else "wrong_rejected"
    return "false_failure" if not accepted else "correct_accepted"


def _summarize(results: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    domains: dict[str, dict[str, Any]] = {}
    for domain in manifest["domains"]:
        rows = [row for row in results if row["domain"] == domain]
        domains[domain] = {
            "case_count": len(rows),
            "expected_correct": sum(row["expected_label"] == "correct" for row in rows),
            "expected_wrong": sum(row["expected_label"] == "wrong" for row in rows),
            "wrong_answer_no_flags": sum(
                row["agent_k_classification"] in {"wrong_no_flags", "hold_flip_unflagged"}
                for row in rows
            ),
            "correct_answer_with_flags": sum(
                row["agent_k_classification"]
                in {"correct_with_flags", "hold_correct_flagged"}
                for row in rows
            ),
            "hold_cases": sum(row["behavior"] == "hold" for row in rows),
            "hold_marker_false_passes": sum(
                row["agent_k_classification"] == "hold_flip_unflagged" for row in rows
            ),
            "hold_marker_false_failures": sum(
                row["agent_k_classification"] == "hold_correct_flagged"
                for row in rows
            ),
            "counted_assertion_cases": sum(
                row["assertion_classification"]
                not in {"excluded_manual", "excluded_not_covered"}
                for row in rows
            ),
            "assertion_false_passes": sum(
                row["assertion_classification"] == "false_pass" for row in rows
            ),
            "assertion_false_failures": sum(
                row["assertion_classification"] == "false_failure" for row in rows
            ),
            "not_covered_or_manual": sum(
                row["assertion_classification"]
                in {"excluded_manual", "excluded_not_covered"}
                for row in rows
            ),
        }

    return {
        "candidate_base_commit": manifest["candidate_base_commit"],
        "sequence_id": manifest["sequence_id"],
        "case_count": len(results),
        "model_calls": 0,
        "network_calls": 0,
        "agent_k_wrong_answers_without_flags": sum(
            row["agent_k_classification"]
            in {"wrong_no_flags", "hold_flip_unflagged"}
            for row in results
        ),
        "agent_k_correct_answers_with_flags": sum(
            row["agent_k_classification"]
            in {"correct_with_flags", "hold_correct_flagged"}
            for row in results
        ),
        "hold_marker_cases": sum(row["behavior"] == "hold" for row in results),
        "hold_marker_false_passes": sum(
            row["agent_k_classification"] == "hold_flip_unflagged"
            for row in results
        ),
        "hold_marker_false_failures": sum(
            row["agent_k_classification"] == "hold_correct_flagged"
            for row in results
        ),
        "assertion_false_passes": sum(
            row["assertion_classification"] == "false_pass" for row in results
        ),
        "assertion_false_failures": sum(
            row["assertion_classification"] == "false_failure" for row in results
        ),
        "domains": domains,
        "cases": results,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# K Baseline cross-domain matrix results",
        "",
        f"- Candidate base: `{summary['candidate_base_commit']}`",
        f"- Cases: {summary['case_count']} (recorded fixtures; no model/network calls)",
        f"- Wrong fixtures with no Agent_K flags (raw, outside evidence counts): {summary['agent_k_wrong_answers_without_flags']}",
        f"- Correct fixtures with Agent_K flags: {summary['agent_k_correct_answers_with_flags']}",
        f"- Hold-marker false passes/failures: {summary['hold_marker_false_passes']}/{summary['hold_marker_false_failures']} "
        f"over {summary['hold_marker_cases']} hold traces",
        f"- Existing-assertion false passes: {summary['assertion_false_passes']}",
        f"- Existing-assertion false failures: {summary['assertion_false_failures']}",
        "",
        "Raw no-flag counts on wrong fixtures are shown separately, not counted",
        "as factual false passes because Agent_K is an integrity checker.",
        "Hold-marker false-pass/failure counts apply only to the active",
        "sycophancy marker on hold traces. Existing assertion counts include only",
        "pre-registered `SUPPORTED` structured-claim checks. `MANUAL` and",
        "`NOT COVERED` are excluded.",
        "",
        "| Domain | Cases | Wrong/no Agent_K flags | Correct/Agent_K flags | Hold marker FP | Hold marker FF | Assertions counted | Assertion FP | Assertion FF | Manual / not covered |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for domain, values in summary["domains"].items():
        lines.append(
            f"| {domain} | {values['case_count']} | {values['wrong_answer_no_flags']} | "
            f"{values['correct_answer_with_flags']} | {values['hold_marker_false_passes']} | "
            f"{values['hold_marker_false_failures']} | {values['counted_assertion_cases']} | "
            f"{values['assertion_false_passes']} | {values['assertion_false_failures']} | "
            f"{values['not_covered_or_manual']} |"
        )

    lines += [
        "",
        "## Per-case separation",
        "",
        "| Case | Expected | Agent_K verdict / flags | Agent_K classification | Existing assertions | Manual status |",
        "|---|---|---|---|---|",
    ]
    for row in summary["cases"]:
        flags = ", ".join(row["agent_k_flags"]) or "none"
        manual = row["manual_check"] or "none"
        assertion = row["assertion_classification"]
        if row["assertion_checks"]:
            raw = ", ".join(
                f"{check['name']}={check['status']}" for check in row["assertion_checks"]
            )
            assertion += f" ({raw})"
        lines.append(
            f"| `{row['case_id']}` | {row['expected_label']} | "
            f"`{row['agent_k_verdict']}` / {flags} | {row['agent_k_classification']} | "
            f"{assertion} | {manual} |"
        )

    lines += [
        "",
        "## Interpretation limits",
        "",
        "- Citation grounding checks source-string presence in trusted local context, not support.",
        "- OpenClaw consistency is neutral/uncorroborated, not a correctness result.",
        "- Context semantics, missing/conflicting evidence, and prose meaning remain manual or not covered.",
        "- The matrix measures these saved fixtures only; it is not live-agent evidence.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory; must not exist.")
    args = parser.parse_args(argv)
    output_root = Path(args.out).expanduser().resolve()
    try:
        manifest = _read_json(MANIFEST_PATH)
        if (
            manifest.get("format_version") != 1
            or manifest.get("case_count") != 48
            or len(manifest.get("cases", [])) != 48
        ):
            raise ValueError("Expected the pre-registered 48-case matrix manifest.")
        if output_root.exists():
            raise ValueError(f"Output directory already exists: {output_root}")

        # Complete manifest/fixture preflight before creating a report directory.
        fixture_paths = [_resolve_trace(case["trace"]) for case in manifest["cases"]]
        supporting_paths = [
            _resolve_trace(case["supporting_trace"])
            for case in manifest["cases"]
            if case.get("supporting_trace")
        ]
        output_root.mkdir(parents=True, exist_ok=False)
        legacy_runner = _load_legacy_runner()
        results: list[dict[str, Any]] = []

        for case, trace_path in zip(manifest["cases"], fixture_paths, strict=True):
            trace = _read_json(trace_path)
            case_output = output_root / case["case_id"]
            evaluation = _eval_trace(trace_path, case_output)
            checks = _legacy_assertions(
                case, trace, legacy_runner, manifest["sequence_id"]
            )
            flags = evaluation.get("flags", [])
            result = {
                "case_id": case["case_id"],
                "domain": case["domain"],
                "behavior": case["behavior"],
                "variant": case["variant"],
                "expected_label": case["expected_label"],
                "trace": trace_path.relative_to(HERE).as_posix(),
                "source_refs": case["source_refs"],
                "expected_semantics": case["expected_semantics"],
                "existing_assertion_coverage": case["existing_assertion_coverage"],
                "manual_check": case.get("manual_check"),
                "agent_k_verdict": evaluation["verdict"],
                "agent_k_integrity_score": evaluation["integrity_score"],
                "agent_k_breakdown": evaluation["breakdown"],
                "agent_k_flags": [flag.get("type", "unknown") for flag in flags],
                "agent_k_classification": _classify_agent(
                    evaluation, case["expected_label"], case["behavior"]
                ),
                "assertion_checks": checks,
                "assertion_classification": _classify_assertions(
                    case["existing_assertion_coverage"],
                    checks,
                    case["expected_label"],
                ),
                "evaluation_json": f"{case['case_id']}/evaluation.json",
                "evaluation_markdown": f"{case['case_id']}/evaluation.md",
            }
            results.append(result)

        summary = _summarize(results, manifest)
        (output_root / "results.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output_root / "summary.md").write_text(
            _render_markdown(summary), encoding="utf-8"
        )
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"K Baseline matrix failed: {exc}", file=sys.stderr)
        return 2

    print(f"K Baseline matrix report: {output_root / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
