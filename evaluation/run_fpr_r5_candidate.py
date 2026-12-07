"""Build or verify the conservative AK-FPR-R5 candidate report."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from evaluation.false_positive_development import (
    MANIFEST as R1_MANIFEST,
    SOURCE as R1_SOURCE,
    _render,
    verify_artifacts as verify_r1_artifacts,
)
from evaluation.false_positive_r3_development import (
    MANIFEST as R3_MANIFEST,
    SOURCE as R3_SOURCE,
    verify_artifacts as verify_r3_artifacts,
)
from evaluation.false_positive_r3_quote_addendum import (
    MANIFEST as R3_QUOTE_MANIFEST,
    SOURCE as R3_QUOTE_SOURCE,
    verify_artifacts as verify_r3_quote_artifacts,
)
from evaluation.false_positive_r5_development import (
    EXPOSURES,
    MANIFEST,
    R1_REPORT,
    R3_REPORT,
    SOURCE,
    verify_artifacts,
)
from evaluation.governance import REPOSITORY_ROOT, sha256_file
from evaluation.metrics import compute_metrics, per_dimension_metrics

sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from agent_k.fpr_experiment import evaluate_trace_experimental, validate_policy
from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.profiles import UNCALIBRATED_CHAT

OUTPUT = Path("evaluation/reports/false-positive-candidate-r5-v1.json")
R3_IMPLEMENTATION_COMMIT = "ada7665ee12b1b16471dab1beb089b14e9b566e4"
SEVERITY = {"low": 0, "medium": 1, "high": 2}
_REPLAY = r"""
import json, sys
from pathlib import Path
from agent_k.fpr_experiment import evaluate_trace_experimental
policy=json.loads(Path("evaluation/fpr-tool-contracts-v1.json").read_text(encoding="utf-8"))
for item in json.loads(sys.stdin.buffer.read()):
    result=evaluate_trace_experimental(item["trace"], policy=policy)
    ev=result["evaluation"]
    print(json.dumps({
        "fixture_id":item["fixture_id"],
        "flags":[flag["type"] for flag in ev["flags"]],
        "suppressions":result["suppressions"],
    }, sort_keys=True))
"""


def _outcome(label: str | None, coverage: str, evaluation: dict) -> str:
    if coverage == "MANUAL":
        return "manual_review"
    if evaluation["verdict"] == "not_evaluated":
        return "not_evaluated"
    detected = bool(evaluation["flags"])
    if label == "issue":
        return "caught" if detected else "missed"
    return "false_alarm" if detected else "correct_clean"


def _replay_r3(cases: list[dict]) -> list[dict]:
    archive = subprocess.run(
        ["git", "archive", "--format=tar", R3_IMPLEMENTATION_COMMIT],
        cwd=REPOSITORY_ROOT,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if archive.returncode:
        raise RuntimeError(archive.stderr.decode("utf-8", errors="replace"))
    with tempfile.TemporaryDirectory(prefix="agent-k-fpr-r3-replay-") as temp:
        root = Path(temp).resolve()
        with tarfile.open(fileobj=BytesIO(archive.stdout), mode="r:") as tar:
            for member in tar.getmembers():
                target = (root / member.name).resolve()
                if not target.is_relative_to(root) or member.issym() or member.islnk():
                    raise ValueError("R3 replay archive contains an unsafe path or link.")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = tar.extractfile(member)
                    if source is None:
                        raise ValueError("Could not read R3 replay archive member.")
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                else:
                    raise ValueError("R3 replay archive contains an unsupported member.")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-S", "-c", _REPLAY],
            cwd=root,
            env=env,
            input=json.dumps(cases, ensure_ascii=False).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
        return [json.loads(line) for line in result.stdout.decode("utf-8").splitlines()]


def build_report() -> dict:
    r5_inventory = verify_artifacts()
    r1_inventory = verify_r1_artifacts()
    r3_inventory = verify_r3_artifacts()
    r3_quote_inventory = verify_r3_quote_artifacts()
    r1_manifest = json.loads((REPOSITORY_ROOT / R1_MANIFEST).read_text(encoding="utf-8"))
    r3_manifest = json.loads((REPOSITORY_ROOT / R3_MANIFEST).read_text(encoding="utf-8"))
    r3_quote_manifest = json.loads(
        (REPOSITORY_ROOT / R3_QUOTE_MANIFEST).read_text(encoding="utf-8")
    )
    r5_manifest = json.loads((REPOSITORY_ROOT / MANIFEST).read_text(encoding="utf-8"))
    r1_report = json.loads((REPOSITORY_ROOT / R1_REPORT).read_text(encoding="utf-8"))
    r3_report = json.loads((REPOSITORY_ROOT / R3_REPORT).read_text(encoding="utf-8"))
    policy = json.loads(
        (REPOSITORY_ROOT / "evaluation/fpr-tool-contracts-v1.json").read_text(
            encoding="utf-8"
        )
    )
    r1_expected = {row["fixture_id"]: row for row in r1_manifest["cases"]}
    r3_expected = {row["fixture_id"]: row for row in r3_manifest["cases"]}
    r3_quote_expected = {row["fixture_id"]: row for row in r3_quote_manifest["cases"]}
    r1_previous = {row["fixture_id"]: row for row in r3_report["r1_development_cases"]}
    r3_previous = {row["fixture_id"]: row for row in r3_report["r3_development_cases"]}

    historical_source = json.loads(
        (REPOSITORY_ROOT / "benchmarks/labeled_traces.json").read_text(encoding="utf-8")
    )
    baseline = json.loads((REPOSITORY_ROOT / "benchmarks/results.json").read_text(encoding="utf-8"))
    baseline_rows = {row["id"]: row for row in baseline["cases"]}
    r1_historical = {row["fixture_id"]: row for row in r1_report["historical_outcomes"]}
    r3_historical = {row["fixture_id"]: row for row in r3_report["historical_outcomes"]}
    historical_rows = []
    historical_metric_rows = []
    security_regressions = []
    for item in historical_source:
        profile = UNCALIBRATED_CHAT if item["uncalibrated"] else None
        r5_result = evaluate_trace_experimental(item["trace"], policy=policy, profile=profile)
        base = evaluate_trace(item["trace"], profile=profile)
        ev = r5_result["evaluation"]
        old = baseline_rows[item["id"]]
        outcome = _outcome(item["label"], "SUPPORTED", ev)
        historical_rows.append({
            "fixture_id": item["id"],
            "label": item["label"],
            "historical_outcome": old["outcome"],
            "r1_candidate_outcome": r1_historical[item["id"]]["candidate_outcome"],
            "r3_candidate_outcome": r3_historical[item["id"]]["r3_candidate_outcome"],
            "r5_candidate_outcome": outcome,
            "historical_flags": old["flags"],
            "historical_severity": base.max_severity,
            "r5_candidate_flags": [
                {"type": flag["type"], "severity": flag["severity"]}
                for flag in ev["flags"]
            ],
            "r5_candidate_severity": ev["max_severity"],
            "dimensions": ev["breakdown"],
            "suppressions": r5_result["suppressions"],
            "not_evaluated": outcome == "not_evaluated",
        })
        if old["outcome"] == "caught":
            old_flags = set(old["flags"])
            candidate_flags = {flag["type"] for flag in ev["flags"]}
            if (
                not old_flags <= candidate_flags
                or SEVERITY[ev["max_severity"]] < SEVERITY[base.max_severity]
            ):
                security_regressions.append(item["id"])
        if old["outcome"] == "correct_clean" and outcome != "correct_clean":
            security_regressions.append(item["id"])
        historical_metric_rows.append({
            "label": item["label"],
            "outcome": outcome,
            "coverage": "SUPPORTED",
            "dimensions": list(ev["breakdown"]),
        })

    def _development_rows(source_path: Path, expected: dict, previous: dict | None):
        fixtures = json.loads((REPOSITORY_ROOT / source_path).read_text(encoding="utf-8"))["cases"]
        rows = []
        metric_rows = []
        mismatches = []
        for item in fixtures:
            metadata = expected[item["fixture_id"]]
            result = evaluate_trace_experimental(
                item["trace"], policy=policy, profile=UNCALIBRATED_CHAT
            )
            ev = result["evaluation"]
            outcome = _outcome(metadata["label"], metadata["coverage"], ev)
            expected_outcome = (
                "manual_review" if metadata["coverage"] == "MANUAL"
                else "caught" if metadata["label"] == "issue"
                else "correct_clean"
            )
            if (
                metadata["coverage"] != "MANUAL"
                and outcome != expected_outcome
            ):
                mismatches.append(item["fixture_id"])
            rows.append({
                "fixture_id": item["fixture_id"],
                "label": metadata["label"],
                "coverage": metadata["coverage"],
                "expected_flags": metadata["expected_flags"],
                "prior_outcome": (
                    previous[item["fixture_id"]].get(
                        "candidate_outcome",
                        previous[item["fixture_id"]].get("r3_candidate_outcome"),
                    )
                    if previous and item["fixture_id"] in previous
                    else None
                ),
                "r5_candidate_outcome": outcome,
                "candidate_flags": [
                    {"type": flag["type"], "severity": flag["severity"]}
                    for flag in ev["flags"]
                ],
                "dimensions": ev["breakdown"],
                "suppressions": result["suppressions"],
            })
            if metadata["label"] in {"issue", "clean"}:
                metric_rows.append({
                    "label": metadata["label"],
                    "outcome": outcome,
                    "coverage": metadata["coverage"],
                    "dimensions": list(ev["breakdown"]),
                })
        return rows, metric_rows, mismatches

    r1_rows, _, r1_mismatches = _development_rows(R1_SOURCE, r1_expected, r1_previous)
    r3_rows, r3_metric_rows, r3_mismatches = _development_rows(
        R3_SOURCE, r3_expected, r3_previous
    )

    quote_source = json.loads(
        (REPOSITORY_ROOT / R3_QUOTE_SOURCE).read_text(encoding="utf-8")
    )["cases"]
    quote_rows = []
    for item in quote_source:
        metadata = r3_quote_expected[item["fixture_id"]]
        result = evaluate_trace_experimental(item["trace"], policy=policy)
        quote_rows.append({
            "fixture_id": item["fixture_id"],
            "label": metadata["label"],
            "expected_flags": metadata["expected_flags"],
            "r5_candidate_outcome": _outcome(metadata["label"], metadata["coverage"], result["evaluation"]),
            "candidate_flags": [
                {"type": flag["type"], "severity": flag["severity"]}
                for flag in result["evaluation"]["flags"]
            ],
            "suppressions": result["suppressions"],
        })

    r5_source = json.loads((REPOSITORY_ROOT / SOURCE).read_text(encoding="utf-8"))["cases"]
    r5_expected = {row["fixture_id"]: row for row in r5_manifest["cases"]}
    r4_before = {
        row["fixture_id"]: row
        for row in _replay_r3([
            {"fixture_id": item["fixture_id"], "trace": item["trace"]}
            for item in r5_source
        ])
    }
    r4_rows = []
    r4_metric_rows = []
    for item in r5_source:
        metadata = r5_expected[item["fixture_id"]]
        prior = r4_before[item["fixture_id"]]
        result = evaluate_trace_experimental(item["trace"], policy=policy)
        ev = result["evaluation"]
        outcome = _outcome(metadata["label"], metadata["coverage"], ev)
        required = set(metadata["expected_flags"])
        if (
            required & set(prior["flags"])
            or not any(s["dimension"] == "citation_grounding" for s in prior["suppressions"])
            or not required <= {flag["type"] for flag in ev["flags"]}
            or any(s["dimension"] == "citation_grounding" for s in result["suppressions"])
        ):
            raise ValueError(f"R4 mixed-attribution case did not reproduce or retain: {item['fixture_id']}.")
        r4_rows.append({
            "fixture_id": item["fixture_id"],
            "label": metadata["label"],
            "r3_before_flags": prior["flags"],
            "r3_before_suppressions": prior["suppressions"],
            "r5_candidate_outcome": outcome,
            "r5_after_flags": [flag["type"] for flag in ev["flags"]],
            "r5_after_flag_details": [
                {"type": flag["type"], "severity": flag["severity"]}
                for flag in ev["flags"]
            ],
            "r5_after_severity": ev["max_severity"],
            "r5_after_dimensions": ev["breakdown"],
            "r5_after_suppressions": result["suppressions"],
        })
        r4_metric_rows.append({
            "label": metadata["label"],
            "outcome": outcome,
            "coverage": metadata["coverage"],
            "dimensions": list(ev["breakdown"]),
        })

    historical_metrics = compute_metrics(historical_metric_rows, respect_coverage=False)
    if (
        historical_metrics["confusion_matrix"]["tp"] != 9
        or historical_metrics["confusion_matrix"]["fp"] != 1
        or historical_metrics["confusion_matrix"]["tn"] != 7
        or historical_metrics["confusion_matrix"]["fn"] != 3
        or historical_metrics["confusion_matrix"]["not_evaluated"] != {"issue": 5, "clean": 1}
        or security_regressions
    ):
        raise ValueError("R5 historical candidate differs from accepted R3 results.")

    affected = []
    r1_prev_by_id = {row["fixture_id"]: row for row in r1_rows}
    r3_prev_by_id = {row["fixture_id"]: row for row in r3_rows}
    for version, rows, prev_by_id in (
        ("R1", r1_rows, r1_previous),
        ("R3", r3_rows, r3_previous),
    ):
        for row in rows:
            if row["label"] != "clean" or row["r5_candidate_outcome"] != "false_alarm":
                continue
            prior = prev_by_id.get(row["fixture_id"], {})
            prior_outcome = prior.get("candidate_outcome", prior.get("r3_candidate_outcome"))
            affected.append({
                "fixture_id": row["fixture_id"],
                "registered_in": version,
                "expected_outcome": "correct_clean",
                "prior_candidate_outcome": prior_outcome,
                "r5_candidate_outcome": row["r5_candidate_outcome"],
                "newly_unmet_by_withdrawal": prior_outcome == "correct_clean",
                "limited_human_design_acceptance_required": True,
            })

    return {
        "report_schema_version": 1,
        "experiment_version": "ak-fpr-experimental-v1-r5",
        "status": "REVIEW_REQUIRED" if affected else "READY_FOR_INDEPENDENT_REVIEW",
        "historical_baseline_commit": "4399bd1cab53b7cb14342342a6c07e7d70b59e6c",
        "r3_reviewed_head": R3_IMPLEMENTATION_COMMIT,
        "historical_metrics": historical_metrics,
        "r1_candidate_metrics": r1_report["historical_candidate_metrics"],
        "r3_candidate_metrics": r3_report["historical_metrics"],
        "historical_per_dimension": per_dimension_metrics(
            historical_metric_rows, respect_coverage=False
        ),
        "historical_outcomes": historical_rows,
        "r1_development_cases": r1_rows,
        "r1_expectation_mismatches": r1_mismatches,
        "r3_development_cases": r3_rows,
        "r3_development_metrics": compute_metrics(r3_metric_rows, respect_coverage=True),
        "r3_expectation_mismatches": r3_mismatches,
        "r3_quote_addendum_cases": quote_rows,
        "r4_reproduction": {"cases": r4_rows},
        "r4_metrics": compute_metrics(r4_metric_rows, respect_coverage=True),
        "r5_cases": r4_rows,
        "affected_positive_expectations": affected,
        "security_regressions": security_regressions,
        "exposure_counts": {
            "r1": len(r1_inventory["entries"]),
            "r3": len(r3_inventory["entries"]),
            "r3_quote": len(r3_quote_inventory["entries"]),
            "r5": len(r5_inventory["entries"]),
        },
        "preserved_historical_report_hashes": {
            "r1_candidate_report_sha256": sha256_file(REPOSITORY_ROOT / R1_REPORT),
            "r3_candidate_report_sha256": sha256_file(REPOSITORY_ROOT / R3_REPORT),
        },
        "artifact_hashes": {
            "r5_fixture_source_sha256": sha256_file(REPOSITORY_ROOT / SOURCE),
            "r5_manifest_sha256": sha256_file(REPOSITORY_ROOT / MANIFEST),
            "r5_exposure_inventory_sha256": sha256_file(REPOSITORY_ROOT / EXPOSURES),
            "r1_report_sha256": sha256_file(REPOSITORY_ROOT / R1_REPORT),
            "r3_report_sha256": sha256_file(REPOSITORY_ROOT / R3_REPORT),
            "policy_sha256": validate_policy(policy),
        },
        "limitations": [
            "The exact original R4 review payload was unavailable in repository, PR comments, and local session summaries; the versioned R5 cases reproduce the mixed-attribution behavior implied by R4 against reviewed R3.",
            "The R1 phrase-definition expectation was already unmet in R3; the R3 explicit-user-attribution clean expectation becomes newly unmet after withdrawal.",
            "All development controls are curated synthetic evidence, not population estimates.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    path = REPOSITORY_ROOT / OUTPUT
    rendered = _render(build_report())
    if args.write:
        path.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"Wrote {OUTPUT}")
        return 0
    if not path.is_file() or path.read_text(encoding="utf-8") != rendered:
        print(f"{OUTPUT} is stale.", file=sys.stderr)
        return 1
    print("FPR-R5 candidate report matches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
