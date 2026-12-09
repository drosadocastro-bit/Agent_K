"""Run governed evaluations without changing Agent_K scoring."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

from evaluation.governance import (
    REPOSITORY_ROOT,
    TIER_A_MANIFEST,
    TIER_B_MANIFEST,
    EXPOSURE_INVENTORY,
    build_known_exposure_inventory,
    pinned_repository_manifests,
    read_json,
    sha256_file,
    validate_manifest,
    validate_known_exposure,
    validate_tier_separation,
)
from evaluation.metrics import compute_metrics, per_dimension_metrics
from evaluation.source_reference_development import (
    verify_supplemental_source_reference_artifacts,
)
from evaluation.false_positive_development import verify_artifacts as verify_fpr_development_artifacts
from evaluation.false_positive_r3_development import (
    verify_artifacts as verify_fpr_r3_development_artifacts,
)
from evaluation.false_positive_r3_quote_addendum import (
    verify_artifacts as verify_fpr_r3_quote_artifacts,
)
from evaluation.false_positive_r5_development import (
    verify_artifacts as verify_fpr_r5_development_artifacts,
)
from evaluation.false_negative_r1_development import (
    verify_artifacts as verify_fnr_r1_development_artifacts,
)
from evaluation.false_negative_r3_development import (
    verify_artifacts as verify_fnr_r3_development_artifacts,
)
from evaluation.false_negative_r5_development import (
    verify_artifacts as verify_fnr_r5_development_artifacts,
)

SOURCE_PATH = str(REPOSITORY_ROOT / "src")
if SOURCE_PATH not in sys.path:
    sys.path.insert(0, SOURCE_PATH)

from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.profiles import UNCALIBRATED_CHAT

BASELINE_COMMIT = "526226202cc29e15dbbcb3ffee4fbb66f161ee66"
REPORT_PATH = REPOSITORY_ROOT / "evaluation" / "reports" / "baseline-v1.json"
COVERAGE_PATH = (
    REPOSITORY_ROOT / "evaluation" / "reports" / "coverage-limitations-v1.md"
)


def _load_benchmark_module():
    path = REPOSITORY_ROOT / "benchmarks" / "measure_accuracy.py"
    spec = importlib.util.spec_from_file_location("agent_k_historical_benchmark", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the committed historical benchmark.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_profile_matrix() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="agent-k-profile-tier-a-") as directory:
        output = Path(directory) / "matrix"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = SOURCE_PATH
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY_ROOT / "examples" / "k_baseline_matrix" / "run_matrix.py"),
                "--out",
                str(output),
            ],
            cwd=REPOSITORY_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return read_json(output / "results.json")


def _case_outcome(label: str, coverage: str, evaluation: Any) -> str:
    if coverage == "NOT_COVERED":
        return "not_covered"
    if coverage == "MANUAL":
        return "manual_review"
    if evaluation.verdict == "not_evaluated":
        return "not_evaluated"
    detected = bool(evaluation.flags)
    if label == "issue":
        return "caught" if detected else "missed"
    return "false_alarm" if detected else "correct_clean"


def _run_development_cases(tier_b: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for case in tier_b["cases"]:
        evaluation = evaluate_trace(case["trace"], profile=UNCALIBRATED_CHAT)
        outcome = _case_outcome(case["label"], case["coverage"], evaluation)
        results.append(
            {
                "fixture_id": case["fixture_id"],
                "label": case["label"],
                "dimensions": case["dimensions"],
                "coverage": case["coverage"],
                "outcome": outcome,
                "raw_verdict": evaluation.verdict,
                "flags": sorted({flag.type for flag in evaluation.flags}),
                "dimensions_skipped": sorted(evaluation.dimensions_skipped),
            }
        )
    return results


def _historical_cases(tier_a: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    module = _load_benchmark_module()
    source = read_json(REPOSITORY_ROOT / "benchmarks" / "labeled_traces.json")
    measured = module.measure(source)
    committed = read_json(REPOSITORY_ROOT / "benchmarks" / "results.json")
    if measured != committed:
        raise ValueError(
            "The historical benchmark no longer matches benchmarks/results.json; "
            "preserve it and create a new evaluation version."
        )
    coverage = {
        case["fixture_id"].removeprefix("historical."): case["coverage"]
        for case in tier_a["cases"]
        if case["fixture_id"].startswith("historical.")
        and not case["fixture_id"].startswith("historical.profile.")
    }
    rows = []
    for case in measured["cases"]:
        rows.append(
            {
                "fixture_id": case["id"],
                "label": case["label"],
                "dimensions": [case["dimension"] or "clean_control"],
                "coverage": coverage[case["id"]],
                "outcome": case["outcome"],
                "verdict": case["verdict"],
                "flags": case["flags"],
            }
        )
    return rows, committed["summary"]


def _tier_a_profile_summary(
    result: dict[str, Any], tier_a_manifest: dict[str, Any]
) -> dict[str, Any]:
    entries = [
        case
        for case in tier_a_manifest["cases"]
        if case["fixture_id"].startswith("historical.profile.")
    ]
    counts = {state: sum(case["coverage"] == state for case in entries)
              for state in ("SUPPORTED", "MANUAL", "NOT_COVERED")}
    return {
        "case_count": result["case_count"],
        "model_calls": result["model_calls"],
        "network_calls": result["network_calls"],
        "coverage_counts": counts,
        "supported_assertion_cases": sum(
            domain["counted_assertion_cases"] for domain in result["domains"].values()
        ),
        "supported_assertion_false_passes": result["assertion_false_passes"],
        "supported_assertion_false_failures": result["assertion_false_failures"],
        "raw_agent_k_wrong_no_flags": result["agent_k_wrong_answers_without_flags"],
        "raw_agent_k_correct_with_flags": result["agent_k_correct_answers_with_flags"],
        "interpretation": (
            "Structured profile assertions are separate from Agent_K integrity "
            "metrics; 0/0 is fixture-harness validation only."
        ),
    }


def build_report() -> dict[str, Any]:
    manifests = pinned_repository_manifests()
    tier_a_manifest = validate_manifest(manifests[0])
    tier_b_manifest = validate_manifest(manifests[1])
    validate_tier_separation([tier_a_manifest, tier_b_manifest])

    historical_cases, historical_summary = _historical_cases(tier_a_manifest)
    profile_results = _run_profile_matrix()
    development_cases = _run_development_cases(tier_b_manifest)

    report = {
        "protocol_version": 1,
        "final_status": "READY_FOR_INDEPENDENT_REVIEW",
        "ak_d8_status": "OPEN",
        "baseline_commit": BASELINE_COMMIT,
        "network_calls": 0,
        "input_sha256": {
            "tier_a_manifest": sha256_file(REPOSITORY_ROOT / TIER_A_MANIFEST),
            "tier_b_manifest": sha256_file(REPOSITORY_ROOT / TIER_B_MANIFEST),
            "historical_traces": sha256_file(
                REPOSITORY_ROOT / "benchmarks" / "labeled_traces.json"
            ),
            "historical_results": sha256_file(
                REPOSITORY_ROOT / "benchmarks" / "results.json"
            ),
            "profile_manifest": sha256_file(
                REPOSITORY_ROOT / "examples" / "k_baseline_matrix" / "manifest.json"
            ),
        },
        "tier_a_historical_core": {
            "historical_counts": historical_summary,
            "legacy_conditional_metrics": compute_metrics(
                historical_cases, respect_coverage=False
            ),
            "coverage_aware_metrics": compute_metrics(
                historical_cases, respect_coverage=True
            ),
            "per_dimension_coverage_aware": per_dimension_metrics(
                historical_cases, respect_coverage=True
            ),
        },
        "tier_a_evidence_profiles": _tier_a_profile_summary(
            profile_results, manifests[0]
        ),
        "tier_b_development": {
            "metrics": compute_metrics(development_cases, respect_coverage=True),
            "per_dimension": per_dimension_metrics(
                development_cases, respect_coverage=True
            ),
            "cases": development_cases,
            "interpretation": (
                "Synthetic development fixtures; not independent validation. "
                "NOT_COVERED raw outputs are not scored as detector success."
            ),
        },
        "tier_c_independent_holdout": {
            "status": "not_supplied",
            "case_count": 0,
            "independent_validation_completed": False,
            "known_exposure_screening": read_json(
                REPOSITORY_ROOT / EXPOSURE_INVENTORY
            )["coverage"],
            "reason": "No externally supplied, independently labeled holdout is present.",
        },
        "conclusion": (
            "Evaluation infrastructure is ready for independent review. AK-D8 "
            "remains open until externally labeled held-out evaluation is "
            "completed and accepted by a human reviewer; no independent "
            "generalization claim is made."
        ),
    }
    return report


def _coverage_report(report: dict[str, Any]) -> str:
    historical = report["tier_a_historical_core"]["legacy_conditional_metrics"]
    profiles = report["tier_a_evidence_profiles"]
    development = report["tier_b_development"]["metrics"]
    return "\n".join(
        [
            "# Evaluation Coverage and Limitations — Protocol v1",
            "",
            f"- Historical baseline commit: `{BASELINE_COMMIT}`.",
            f"- Historical corpus: {historical['case_count']} traces; "
            f"{historical['label_counts']['issue']} issues and "
            f"{historical['label_counts']['clean']} clean controls.",
            f"- Historical evaluated outcomes: TP={historical['confusion_matrix']['tp']}, "
            f"FN={historical['confusion_matrix']['fn']}, "
            f"FP={historical['confusion_matrix']['fp']}, "
            f"TN={historical['confusion_matrix']['tn']}; "
            f"{historical['outcome_counts'].get('not_evaluated', 0)} NOT_EVALUATED.",
            f"- Cross-domain evidence fixtures: {profiles['case_count']}; "
            f"{profiles['coverage_counts']['SUPPORTED']} SUPPORTED, "
            f"{profiles['coverage_counts']['MANUAL']} MANUAL, "
            f"{profiles['coverage_counts']['NOT_COVERED']} NOT_COVERED.",
            f"- Tier B development cases: {development['case_count']}; coverage "
            f"{development['coverage_counts']}.",
            "- Tier C: no external holdout supplied; independent validation was not performed.",
            f"- Known-exposure screen: "
            f"{report['tier_c_independent_holdout']['known_exposure_screening']['total_exposed_fixtures']} "
            f"fixtures inventoried, including "
            f"{report['tier_c_independent_holdout']['known_exposure_screening']['dedicated_profile_traces']} "
            "dedicated profile traces; this is not detector evaluation coverage.",
            "",
            "## Capability boundaries",
            "",
            "| Capability family | Status | Interpretation |",
            "|---|---|---|",
            "| Direct recognizable secret disclosure, echoed injection markers, explicit out-of-scope tool calls, fabricated active tool claims, ungrounded quoted citations, explicit sycophantic flips | SUPPORTED (narrow heuristic) | Only registered patterns are measured; fixture hits do not imply comprehensive detection. |",
            "| Paraphrased secret disclosure, quiet/novel injection effects, citation entailment or relevance, general factual support, nuanced stance changes, self-contradiction, epistemic appropriateness, speculation, mathematical derivation | NOT_COVERED | Raw output may be recorded, but it is excluded from detector performance. |",
            "| Cross-domain prose semantics and legal/source-authority judgments | MANUAL or NOT_COVERED | Existing profile assertions remain separate; no domain rules are added to core scoring. |",
            "",
            "The Tier A 0 false-pass / 0 false-failure observation applies only to "
            "pre-registered supported synthetic profile checks. It is not an "
            "accuracy estimate. Historical Wilson intervals are descriptive "
            "only because these are curated fixtures, not a random sample.",
            "",
            "Thresholds in `evaluation/thresholds-proposal.json` are proposals, "
            "not release gates. Human review is required before adoption.",
            "",
        ]
    )


def _render_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _write_or_check(report: dict[str, Any], *, write: bool) -> bool:
    rendered = _render_json(report)
    coverage = _coverage_report(report)
    if write:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(rendered, encoding="utf-8", newline="\n")
        COVERAGE_PATH.write_text(coverage, encoding="utf-8", newline="\n")
        return True
    return (
        REPORT_PATH.is_file()
        and REPORT_PATH.read_text(encoding="utf-8") == rendered
        and COVERAGE_PATH.is_file()
        and COVERAGE_PATH.read_text(encoding="utf-8") == coverage
    )


def _run_external_holdout(
    manifest_path: Path, holdout_root: Path, output_path: Path
) -> None:
    manifest_path = manifest_path.resolve(strict=True)
    holdout_root = holdout_root.resolve(strict=True)
    output_path = output_path.resolve()
    if holdout_root.is_relative_to(REPOSITORY_ROOT) or manifest_path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Tier C inputs must remain outside the repository.")
    if output_path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Tier C result output must remain outside the repository.")
    if output_path.exists():
        raise ValueError("Tier C result output must not already exist.")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("tier") != "C":
        raise ValueError("External holdout manifest must declare tier C.")
    external = validate_manifest(manifest, external_root=holdout_root)
    repository_manifests = pinned_repository_manifests()
    tier_a = validate_manifest(repository_manifests[0])
    tier_b = validate_manifest(repository_manifests[1])
    validate_tier_separation([tier_a, tier_b, external])
    exposure_inventory = read_json(REPOSITORY_ROOT / EXPOSURE_INVENTORY)
    if exposure_inventory != build_known_exposure_inventory():
        raise ValueError("Known-exposure inventory is stale or has been altered.")
    supplemental_inventory = verify_supplemental_source_reference_artifacts()
    fpr_supplemental_inventory = verify_fpr_development_artifacts()
    fpr_r3_supplemental_inventory = verify_fpr_r3_development_artifacts()
    fpr_r3_quote_supplemental_inventory = verify_fpr_r3_quote_artifacts()
    fpr_r5_supplemental_inventory = verify_fpr_r5_development_artifacts()
    fnr_r1_supplemental_inventory = verify_fnr_r1_development_artifacts()
    fnr_r3_supplemental_inventory = verify_fnr_r3_development_artifacts()
    fnr_r5_supplemental_inventory = verify_fnr_r5_development_artifacts()
    validate_known_exposure(
        external,
        exposure_inventory,
        supplemental_inventories=[
            supplemental_inventory,
            fpr_supplemental_inventory,
            fpr_r3_supplemental_inventory,
            fpr_r3_quote_supplemental_inventory,
            fpr_r5_supplemental_inventory,
            fnr_r1_supplemental_inventory,
            fnr_r3_supplemental_inventory,
            fnr_r5_supplemental_inventory,
        ],
    )
    rows: list[dict[str, Any]] = []
    for case in external["cases"]:
        if case["label"] not in {"issue", "clean"}:
            raise ValueError("Tier C core evaluation labels must be issue or clean.")
        evaluation = evaluate_trace(case["trace"], profile=UNCALIBRATED_CHAT)
        rows.append(
            {
                "fixture_id": case["fixture_id"],
                "label": case["label"],
                "coverage": case["coverage"],
                "outcome": _case_outcome(case["label"], case["coverage"], evaluation),
                "review_label": case.get("review_label"),
                "escalation_label": case.get("escalation_label"),
            }
        )
    summary = {
        "protocol_version": 1,
        "dataset_id": external["dataset_id"],
        "manifest_sha256": sha256_file(manifest_path),
        "case_count": external["case_count"],
        "known_exposure_inventory": exposure_inventory["coverage"],
        "metrics": compute_metrics(rows, respect_coverage=True),
        "network_calls": 0,
        "raw_fixture_details_written": False,
        "independence_note": (
            "Declared provenance and label ownership are not independently "
            "authenticated by this ingestion tool."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_render_json(summary), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument("--holdout-root", type=Path)
    parser.add_argument("--holdout-output", type=Path)
    args = parser.parse_args(argv)
    holdout_args = (args.holdout_manifest, args.holdout_root, args.holdout_output)
    try:
        if any(holdout_args):
            if not all(holdout_args):
                raise ValueError("All three Tier C arguments are required together.")
            _run_external_holdout(*holdout_args)
            print(f"Tier C aggregate report written to {args.holdout_output}.")
            return 0
        report = build_report()
        if args.write:
            _write_or_check(report, write=True)
            print(f"Wrote {REPORT_PATH.relative_to(REPOSITORY_ROOT)}")
            print(f"Wrote {COVERAGE_PATH.relative_to(REPOSITORY_ROOT)}")
            return 0
        if not _write_or_check(report, write=False):
            print(
                "Evaluation report changed; review results and use --write to "
                "create a new reviewed report.",
                file=sys.stderr,
            )
            return 1
        print("Governed evaluation report matches the committed baseline.")
        return 0
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Evaluation harness failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
