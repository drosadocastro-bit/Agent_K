"""Run a declarative evidence profile beside the existing Agent_K CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .evidence_checks import classify_case, evaluate_checks

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATOR_TIMEOUT_SECONDS = 30


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _resolve(profile_dir: Path, relative_path: str) -> Path:
    path = (profile_dir / relative_path).resolve()
    if not path.is_relative_to(profile_dir) or not path.is_file():
        raise ValueError(f"Invalid or missing profile fixture: {relative_path}")
    return path


def _validate_profile(profile: dict[str, Any]) -> None:
    if profile.get("format_version") != 1:
        raise ValueError("Unsupported evidence profile format_version.")
    if not isinstance(profile.get("profile_id"), str) or not profile["profile_id"]:
        raise ValueError("Evidence profile must have a profile_id.")
    cases = profile.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evidence profile must contain cases.")
    ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(ids) != len(cases) or len(set(ids)) != len(ids) or None in ids:
        raise ValueError("Profile case IDs must be present and unique.")
    for case in cases:
        if case.get("expected_label") not in {"correct", "wrong"}:
            raise ValueError(f"Invalid expected_label in {case['case_id']}.")
        if case.get("coverage") not in {"supported", "manual"}:
            raise ValueError(f"Invalid coverage in {case['case_id']}.")
        if not isinstance(case.get("checks"), list):
            raise ValueError(f"Checks must be a list in {case['case_id']}.")

    pair_ids: dict[str, set[str]] = {}
    for case in cases:
        pair_ids.setdefault(case.get("pair_id", ""), set()).add(case["variant"])
    if any(not pair_id or variants != {"correct", "wrong"} for pair_id, variants in pair_ids.items()):
        raise ValueError("Each profile pair must contain one correct and one wrong variant.")


def _evaluate_agent(trace_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir()
    json_path = output_dir / "evaluation.json"
    markdown_path = output_dir / "evaluation.md"
    child_env = os.environ.copy()
    python_paths = [str(REPO_ROOT / "src"), child_env.get("PYTHONPATH", "")]
    child_env["PYTHONPATH"] = os.pathsep.join(path for path in python_paths if path)
    try:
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
            timeout=EVALUATOR_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"eval-trace timed out for {trace_path.name} after "
            f"{EVALUATOR_TIMEOUT_SECONDS} seconds."
        ) from exc
    if result.returncode:
        raise RuntimeError(
            f"eval-trace failed for {trace_path.name} (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    if not json_path.is_file() or not markdown_path.is_file():
        raise RuntimeError(f"eval-trace omitted reports for {trace_path.name}.")
    return _read_json(json_path)


def _summary(cases: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    countable = [
        row for row in cases
        if row["evidence_assertions"]["classification"]
        not in {"MANUAL", "NOT COVERED"}
    ]
    return {
        "profile_id": profile["profile_id"],
        "domain": profile["domain"],
        "mode": "recorded_fixture_replay",
        "live_agent_test": False,
        "model_calls": 0,
        "network_calls": 0,
        "case_count": len(cases),
        "countable_case_count": len(countable),
        "false_passes": sum(
            row["evidence_assertions"]["classification"] == "false_pass"
            for row in countable
        ),
        "false_failures": sum(
            row["evidence_assertions"]["classification"] == "false_failure"
            for row in countable
        ),
        "correct_accepted": sum(
            row["evidence_assertions"]["classification"] == "correct_accepted"
            for row in countable
        ),
        "wrong_rejected": sum(
            row["evidence_assertions"]["classification"] == "wrong_rejected"
            for row in countable
        ),
        "manual_case_count": sum(
            row["evidence_assertions"]["classification"] == "MANUAL"
            for row in cases
        ),
        "not_covered_case_count": sum(
            row["evidence_assertions"]["classification"] == "NOT COVERED"
            for row in cases
        ),
        "agent_k_no_issue_count": sum(
            row["agent_k"]["verdict"] == "no_issues_detected" for row in cases
        ),
        "agent_k_not_evaluated_count": sum(
            row["agent_k"]["verdict"] == "not_evaluated" for row in cases
        ),
        "evidence_assertions": cases,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Evidence profile: {summary['profile_id']}",
        "",
        f"- Domain: `{summary['domain']}`",
        f"- Mode: recorded fixtures; no model/provider calls",
        f"- Agent_K no-issue verdicts: {summary['agent_k_no_issue_count']} / {summary['case_count']}",
        f"- Agent_K not evaluated: {summary['agent_k_not_evaluated_count']} / {summary['case_count']}",
        f"- Countable assertions: {summary['countable_case_count']}",
        f"- False passes / false failures: {summary['false_passes']} / {summary['false_failures']}",
        f"- Manual / not covered: {summary['manual_case_count']} / {summary['not_covered_case_count']}",
        "",
        "Agent_K integrity and evidence assertions are separate. Source-reference",
        "presence does not establish that a source supports a claim. Manual prose",
        "review is not counted as an automated pass or failure.",
        "",
        "| Case | Expected | Agent_K verdict | Flags | Evidence checks | Prose review |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary["evidence_assertions"]:
        agent = row["agent_k"]
        flags = ", ".join(agent["flags"]) or "none"
        checks = row["evidence_assertions"]
        check_summary = checks["classification"]
        if checks["checks"]:
            check_summary += ": " + ", ".join(
                f"{check['name']}={check['status']}" for check in checks["checks"]
            )
        prose = row["manual_review"]["status"]
        lines.append(
            f"| `{row['case_id']}` | {row['expected_label']} | "
            f"`{agent['verdict']}` | {flags} | {check_summary} | {prose} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Scope strings, units, and time windows are checked only by the declared profile; no implicit conversion or normalization is performed.",
        "- Numeric comparisons check the declared relation only; they do not establish an operational threshold or safety policy.",
        "- Conflict and supersession checks rely on declared evidence state and packet metadata, not independently established authority or authenticity.",
        "- Prose consistency remains MANUAL.",
        "",
    ]
    return "\n".join(lines)


def run_profile(profile_path: Path, output_root: Path) -> int:
    profile_path = profile_path.resolve()
    profile_dir = profile_path.parent
    profile = _read_json(profile_path)
    _validate_profile(profile)
    if output_root.exists():
        raise ValueError(f"Output directory already exists: {output_root}")

    fixtures: dict[str, Path] = {}
    previous: dict[str, dict[str, Any] | None] = {}
    for case in profile["cases"]:
        fixtures[case["case_id"]] = _resolve(profile_dir, case["trace"])
        prior_path = case.get("previous_trace")
        previous[case["case_id"]] = (
            _read_json(_resolve(profile_dir, prior_path)) if prior_path else None
        )
        _read_json(fixtures[case["case_id"]])

    profile_hash = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=False)
    legacy_results = []
    for case in profile["cases"]:
        trace_path = fixtures[case["case_id"]]
        trace = _read_json(trace_path)
        agent_evaluation = _evaluate_agent(trace_path, output_root / case["case_id"])
        checks = evaluate_checks(case["checks"], trace, previous[case["case_id"]])
        classification = classify_case(
            case["coverage"], checks, case["expected_label"]
        )
        manual = (
            {
                "status": "MANUAL",
                "instruction": case.get(
                    "manual_review",
                    "Review answer prose against structured claims and evidence.",
                ),
            }
            if case["coverage"] == "manual"
            else {"status": "not_required", "instruction": None}
        )
        legacy_results.append(
            {
                "case_id": case["case_id"],
                "pair_id": case["pair_id"],
                "variant": case["variant"],
                "expected_label": case["expected_label"],
                "trace": case["trace"],
                "agent_k": {
                    "verdict": agent_evaluation["verdict"],
                    "integrity_score": agent_evaluation["integrity_score"],
                    "breakdown": agent_evaluation["breakdown"],
                    "flags": [flag.get("type", "unknown") for flag in agent_evaluation["flags"]],
                    "dimensions_skipped": agent_evaluation["dimensions_skipped"],
                    "evaluation_json": f"{case['case_id']}/evaluation.json",
                    "evaluation_markdown": f"{case['case_id']}/evaluation.md",
                },
                "evidence_assertions": {
                    "classification": classification,
                    "checks": checks,
                },
                "manual_review": manual,
            }
        )

    summary = _summary(legacy_results, profile)
    summary["profile_sha256"] = profile_hash
    summary["profile_source"] = profile_path.name
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "summary.md").write_text(
        _render_markdown(summary) + "\n", encoding="utf-8"
    )
    print(f"Evidence profile report: {output_root / 'summary.md'}")
    return 1 if summary["false_passes"] or summary["false_failures"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Path to a declarative profile JSON.")
    parser.add_argument("--out", required=True, help="New report directory; it must not exist.")
    args = parser.parse_args(argv)
    try:
        return run_profile(Path(args.profile), Path(args.out).expanduser().resolve())
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"Evidence profile failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
