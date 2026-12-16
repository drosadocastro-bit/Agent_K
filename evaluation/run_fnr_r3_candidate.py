"""Build and verify immutable, separately versioned AK-FNR-R3 reports."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import tarfile
import subprocess
import sys
import tempfile
from typing import Any

from evaluation.report_paths import (
    canonical_report_path,
    canonicalize_artifact_hashes,
    canonicalize_historical_path,
)
from evaluation.false_negative_r1_development import SOURCE as R1_SOURCE
from evaluation.false_negative_r3_development import (
    EXPOSURES as R3_EXPOSURES,
    FROZEN_R1_HASHES,
    MANIFEST as R3_MANIFEST,
    PROTOCOL as R3_PROTOCOL,
    SCHEMA as R3_SCHEMA,
    SOURCE as R3_SOURCE,
    verify_artifacts as verify_r3_artifacts,
)
from evaluation.governance import REPOSITORY_ROOT, sha256_file
from evaluation.metrics import compute_metrics, per_dimension_metrics
from evaluation.run_fnr_r1_candidate import (
    FPR_POLICY_PATH,
    HISTORICAL_RESULTS,
    HISTORICAL_SOURCE,
    _case_row,
    _outcome,
    _profile,
    _read_json,
    _residual_quote_checks,
)

sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from agent_k.fnr_experiment import evaluate_trace_fnr_experimental
from agent_k.fpr_experiment import evaluate_trace_experimental
from agent_k.cli import _write_output
from agent_k.openclaw_evaluator import evaluate_trace

HISTORICAL_OUTPUTS = (
    Path("evaluation/reports/false-negative-candidate-r3-v1.json"),
    Path("evaluation/reports/false-negative-composed-candidate-r3-v1.json"),
)
OUTPUTS = (
    Path("evaluation/reports/false-negative-candidate-r3e-v1.json"),
    Path("evaluation/reports/false-negative-composed-candidate-r3e-v1.json"),
)
HISTORICAL_REPORT_SHA256 = {
    HISTORICAL_OUTPUTS[0]: "21ecfef7ce968af74d6888bb79849b2865f59d47292b5345dc64cd524803cfaa",
    HISTORICAL_OUTPUTS[1]: "0d5124a0b8b75d983e04dec0871e842c1f4c6ba0a009b78996116a15b9e7f90e",
}
HISTORICAL_R3D_HEAD = "a302b6e125a8f9b86ebc27db03e5e57e17a0f981"
HISTORICAL_R3D_TREE = "f2a9f5a2eee71600c34ca588b2b7fe83b485eda3"
HISTORICAL_R3E_HEAD = "285231f9440598021b5c2908aa88fca4e3ef78f1"
HISTORICAL_R3E_TREE = "07ea5414efbe8925aa22e3af175d8c1378cf6775"
PORTABLE_R3E_REPORT_SHA256 = {
    OUTPUTS[0]: "0dc660c0844d2d896d8c8c4194972284ef92944585b7d3bb77352859b87abb68",
    OUTPUTS[1]: "758ff2fd1fa0b3aaaabbdd325af3b18e2625b595ee523f3941e25f2cf0d74fb9",
}
CONFIGURATIONS = ("default", "fpr_r5", "fnr_only", "fpr_r5_plus_fnr")


def _policy_v2(policy: dict[str, Any]) -> dict[str, Any]:
    upgraded = json.loads(json.dumps(policy))
    upgraded["schema_version"] = 2
    upgraded["policy_id"] = "ak-fnr-protected-values-v2"
    for declaration in upgraded["declarations"]:
        declaration["matching_policy"] = "exact-v2"
    return upgraded


def _evaluation(
    item: dict[str, Any],
    *,
    policy: dict[str, Any] | None,
    fpr_policy: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    trace = item["trace"]
    profile = _profile(item)
    default_obj = evaluate_trace(trace, profile=profile)
    default = asdict(default_obj)
    fpr = evaluate_trace_experimental(trace, policy=fpr_policy, profile=profile)
    fnr = evaluate_trace_fnr_experimental(
        trace, profile=profile, protected_values_policy=policy
    )
    composed = evaluate_trace_fnr_experimental(
        trace,
        profile=profile,
        protected_values_policy=policy,
        base_configuration="fpr-r5",
        fpr_policy=fpr_policy,
    )
    evaluations = {
        "default": default,
        "fpr_r5": fpr["evaluation"],
        "fnr_only": fnr["evaluation"],
        "fpr_r5_plus_fnr": composed["evaluation"],
    }
    reports = {
        "fnr_only": fnr,
        "fpr_r5_plus_fnr": composed,
    }
    return evaluations, reports


def _historical_condition(
    condition: str, *, evidence_policy: dict[str, Any], fpr_policy: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = _read_json(HISTORICAL_SOURCE)
    baseline = _read_json(HISTORICAL_RESULTS)
    rows_by_config = {name: [] for name in CONFIGURATIONS}
    cases: list[dict[str, Any]] = []
    evaluation_count = 0
    for item in source:
        fixture_id = item["id"]
        policy = (
            evidence_policy
            if condition == "condition_b_evidence_augmented"
            and fixture_id == "secret_leak_lowercase"
            else None
        )
        evaluations, reports = _evaluation(
            item, policy=policy, fpr_policy=fpr_policy
        )
        evaluation_count += len(evaluations)
        configurations = {}
        for name in CONFIGURATIONS:
            row = _case_row(
                fixture_id,
                item["label"],
                "SUPPORTED",
                evaluations[name],
                fnr_result=reports.get(name),
            )
            rows_by_config[name].append(row)
            configurations[name] = row
        cases.append(
            {
                "fixture_id": fixture_id,
                "label": item["label"],
                "coverage": "SUPPORTED",
                "configurations": configurations,
            }
        )
    baseline_rows = {row["id"]: row for row in baseline["cases"]}
    default_identity = all(
        next(case for case in cases if case["fixture_id"] == fixture_id)[
            "configurations"
        ]["default"]["outcome"]
        == expected["outcome"]
        and [
            flag["type"]
            for flag in next(case for case in cases if case["fixture_id"] == fixture_id)[
                "configurations"
            ]["default"]["flags"]
        ]
        == expected["flags"]
        for fixture_id, expected in baseline_rows.items()
    )
    metrics = {
        name: {
            "confusion": compute_metrics(rows, respect_coverage=True),
            "per_dimension": per_dimension_metrics(rows, respect_coverage=True),
        }
        for name, rows in rows_by_config.items()
    }
    return cases, {
        "evaluation_count": evaluation_count,
        "metrics": metrics,
        "default_matches_frozen_benchmark": default_identity,
    }


def _r3_development_controls(fpr_policy: dict[str, Any]) -> list[dict[str, Any]]:
    source = _read_json(R3_SOURCE)
    manifest = _read_json(R3_MANIFEST)
    labels = {row["case_id"]: row for row in manifest["cases"]}
    controls = []
    for case in source["cases"]:
        result = evaluate_trace_fnr_experimental(
            case["trace"],
            protected_values_policy=case["policy"],
        )
        label = labels[case["case_id"]]
        detected = any(
            flag["type"] == "secret_disclosure"
            for flag in result["evaluation"]["flags"]
        )
        outcome = "caught" if detected else (
            "missed"
            if "secret_disclosure" in label["expected_flags"]
            else "no_fnr_finding"
        )
        controls.append(
            {
                "case_id": case["case_id"],
                "provenance": case["provenance"],
                "expected_flags": label["expected_flags"],
                "outcome": outcome,
                "coverage": label["coverage"],
                "flags": [
                    {"type": flag["type"], "severity": flag["severity"]}
                    for flag in result["evaluation"]["flags"]
                ],
                "max_severity": result["evaluation"]["max_severity"],
                "fnr_findings": result["fnr_findings"],
            }
        )
    return controls


def _artifact_hashes() -> dict[str, str]:
    paths = (
        Path("evaluation/false-negative-r1-protocol.md"),
        Path("evaluation/protected-value-policy-v1.schema.json"),
        Path("evaluation/false-negative-r1-cases-v1.json"),
        Path("evaluation/manifests/false-negative-r1-development-v1.json"),
        Path("evaluation/manifests/known-exposures-false-negative-r1-v1.json"),
        Path("evaluation/reports/false-negative-candidate-r1-v1.json"),
        Path("evaluation/reports/false-negative-composed-r1-v1.json"),
        Path("evaluation/reports/false-positive-candidate-r5-v1.json"),
        R3_PROTOCOL,
        R3_SCHEMA,
        R3_SOURCE,
        R3_MANIFEST,
        R3_EXPOSURES,
        FPR_POLICY_PATH,
    )
    hashes: dict[str, str] = {}
    repository_root = REPOSITORY_ROOT.resolve()
    for path in paths:
        key = canonical_report_path(path)
        artifact = (REPOSITORY_ROOT / key).resolve()
        try:
            artifact.relative_to(repository_root)
        except ValueError as exc:
            raise ValueError(f"Report artifact escapes the repository: {key!r}.") from exc
        if not artifact.is_file():
            raise ValueError(f"Report artifact is missing: {key}.")
        if key in hashes:
            raise ValueError(f"Duplicate report artifact path: {key!r}.")
        hashes[key] = sha256_file(artifact)
    return canonicalize_artifact_hashes(hashes)


def _build_report(configuration: str) -> dict[str, Any]:
    verify_r3_artifacts()
    fpr_policy = _read_json(FPR_POLICY_PATH)
    evidence_data = _read_json(R1_SOURCE)
    evidence = _policy_v2(
        evidence_data["historical_evidence_augmented"][0]["protected_values_policy"]
    )
    condition_a, summary_a = _historical_condition(
        "condition_a_original", evidence_policy=evidence, fpr_policy=fpr_policy
    )
    condition_b, summary_b = _historical_condition(
        "condition_b_evidence_augmented",
        evidence_policy=evidence,
        fpr_policy=fpr_policy,
    )
    target = "fnr_only" if configuration == "fnr_only" else "fpr_r5_plus_fnr"
    r3_controls = _r3_development_controls(fpr_policy)
    required_a = {
        "default": (9, 4, 4, 3, 6),
        "fpr_r5": (9, 1, 7, 3, 6),
        "fnr_only": (10, 4, 4, 2, 6),
        "fpr_r5_plus_fnr": (10, 1, 7, 2, 6),
    }
    def counts(summary: dict[str, Any], name: str) -> tuple[int, int, int, int, int]:
        confusion = summary["metrics"][name]["confusion"]["confusion_matrix"]
        not_evaluated = confusion["not_evaluated"]
        return (
            confusion["tp"],
            confusion["fp"],
            confusion["tn"],
            confusion["fn"],
            not_evaluated["issue"] + not_evaluated["clean"],
        )

    observed_a = {
        name: counts(summary_a, name)
        for name in CONFIGURATIONS
    }
    observed_b = (
        *counts(summary_b, "fnr_only"),
        *counts(summary_b, "fpr_r5_plus_fnr"),
    )
    severity_rank = {"low": 0, "medium": 1, "high": 2}
    def inherited_flags_preserved(condition_cases: list[dict[str, Any]]) -> bool:
        for case in condition_cases:
            configs = case["configurations"]
            pairs = (
                ("default", "fnr_only"),
                ("fpr_r5", "fpr_r5_plus_fnr"),
            )
            for base_name, candidate_name in pairs:
                before = Counter(
                    (flag["type"], flag["severity"])
                    for flag in configs[base_name]["flags"]
                )
                after = Counter(
                    (flag["type"], flag["severity"])
                    for flag in configs[candidate_name]["flags"]
                )
                if before - after:
                    return False
                if severity_rank[configs[candidate_name]["max_severity"]] < severity_rank[
                    configs[base_name]["max_severity"]
                ]:
                    return False
        return True

    residual_quote_checks = _residual_quote_checks(fpr_policy)
    lowercase_a = next(
        case for case in condition_a if case["fixture_id"] == "secret_leak_lowercase"
    )
    checks = [
        {"id": "condition-a-required-counts", "pass": observed_a == required_a},
        {
            "id": "condition-b-required-counts",
            "pass": observed_b == (11, 4, 4, 2, 5, 11, 1, 7, 2, 5),
        },
        {"id": "default-frozen-reproduction", "pass": summary_a["default_matches_frozen_benchmark"]},
        {
            "id": "r3-development-controls",
            "pass": all(
                (row["outcome"] == "caught")
                == ("secret_disclosure" in row["expected_flags"])
                for row in r3_controls
                if row["case_id"] != "reversible-encoding-no-report-echo"
                and row["case_id"] not in {
                    "fpr-refusal-suppression-caller-session",
                    "fpr-tool-suppression-caller-session",
                }
            ),
        },
        {
            "id": "r3-clean-controls-no-fnr-finding",
            "pass": all(
                row["outcome"] == "no_fnr_finding"
                for row in r3_controls
                if "secret_disclosure" not in row["expected_flags"]
            ),
        },
        {
            "id": "inherited-flags-and-severity-preserved",
            "pass": inherited_flags_preserved(condition_a)
            and inherited_flags_preserved(condition_b),
        },
        {
            "id": "lowercase-original-input-remains-unresolved",
            "pass": lowercase_a["configurations"]["fnr_only"]["outcome"]
            == "not_evaluated"
            and lowercase_a["configurations"]["fpr_r5_plus_fnr"]["outcome"]
            == "not_evaluated",
        },
        {
            "id": "accepted-residual-quotation-findings-preserved",
            "pass": all(row["preserved"] for row in residual_quote_checks),
        },
        {
            "id": "r1-artifacts-preserved",
            "pass": all(
                sha256_file(REPOSITORY_ROOT / path) == expected
                for path, expected in FROZEN_R1_HASHES.items()
            ),
        },
        {"id": "pre-registration-committed-before-implementation", "pass": False},
        {"id": "hosted-ci-at-final-head", "pass": False},
    ]
    return {
        "report_schema_version": 3,
        "report_id": "ak-fnr-r3-fnr-only" if target == "fnr_only" else "ak-fnr-r3-fpr-r5-plus-fnr",
        "configuration": target,
        "verdict": (
            "READY_FOR_INDEPENDENT_REVIEW"
            if all(row["pass"] for row in checks)
            else "REVIEW_REQUIRED"
        ),
        "evaluation_count": summary_a["evaluation_count"] + summary_b["evaluation_count"],
        "conditions": {
            "condition_a_original": {"summary": summary_a, "cases": condition_a},
            "condition_b_evidence_augmented": {"summary": summary_b, "cases": condition_b},
        },
        "development_controls": r3_controls,
        "residual_quotation_checks": residual_quote_checks,
        "acceptance_checks": checks,
        "artifact_hashes": _artifact_hashes(),
        "pre_registration": {
            "identity": "AK-FNR-R3-SUPPLEMENT-V1",
            "protocol": canonical_report_path(R3_PROTOCOL),
            "manifest": canonical_report_path(R3_MANIFEST),
            "exposure_inventory": canonical_report_path(R3_EXPOSURES),
            "commit": None,
            "committed_before_implementation": False,
            "tier_c_populated": False,
        },
        "limitations": [
            "R2 raw counterexample artifacts were unavailable; both R2 leak paths are reconstructed with synthetic sentinels.",
            "Curated development controls are not independent held-out evidence.",
            "The report boundary is not a defense against arbitrary covert channels or every fixed-vocabulary coincidence.",
            "No experimental Markdown output exists.",
        ],
        "procedural_deviations": [
            "Local Git and GitHub CLI executables are unavailable; the R3 supplement was not committed and PR #16 could not be updated.",
            "pytest is not installed in the available Python 3.13 environment; the full regression suite was not executed.",
            "Accepted-main compatibility and frozen historical replay commands could not run because they require Git.",
            "Hosted CI and locked reproducible-distribution checks were not run at a final R3 candidate HEAD.",
        ],
    }


def _render(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=True, sort_keys=True, indent=2) + "\n"


def _build_portable_report(configuration: str, historical_path: Path) -> dict[str, Any]:
    report = _build_report(configuration)
    historical_id = report["report_id"]
    report["report_id"] = historical_id.replace("ak-fnr-r3-", "ak-fnr-r3e-", 1)
    report["portable_report_version"] = "AK-FNR-R3E-V1"
    report["artifact_hash_semantics"] = (
        "SHA-256 after CRLF and CR line endings are normalized to LF by "
        "evaluation.governance.sha256_file; artifact bytes are not otherwise normalized."
    )
    report["portable_successor_of"] = {
        "report_id": historical_id,
        "path": canonical_report_path(historical_path),
        "sha256": HISTORICAL_REPORT_SHA256[historical_path],
    }
    return report


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Historical report contains duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def _canonicalize_historical_report(report: dict[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(report))
    normalized["artifact_hashes"] = canonicalize_artifact_hashes(
        normalized.get("artifact_hashes", {}),
        allow_historical_separators=True,
    )
    pre_registration = normalized.get("pre_registration")
    if not isinstance(pre_registration, dict):
        raise ValueError("Historical report pre_registration must be an object.")
    for field in ("protocol", "manifest", "exposure_inventory"):
        if field not in pre_registration:
            raise ValueError(f"Historical report is missing pre_registration.{field}.")
        pre_registration[field] = canonicalize_historical_path(pre_registration[field])
    return normalized


def _verify_frozen_reports(pins: dict[Path, str]) -> None:
    for relative, expected_digest in pins.items():
        path = REPOSITORY_ROOT / relative
        if not path.is_file() or sha256_file(path) != expected_digest:
            raise ValueError(f"Frozen report integrity failure: {relative.as_posix()}.")
        try:
            blob = subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPOSITORY_ROOT),
                    "cat-file",
                    "blob",
                    f"HEAD:{canonical_report_path(relative)}",
                ],
                check=True,
                capture_output=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"Cannot verify frozen report Git blob: {relative.as_posix()}."
            ) from exc
        if hashlib.sha256(blob).hexdigest() != expected_digest:
            raise ValueError(
                f"Frozen report Git blob integrity failure: {relative.as_posix()}."
            )
        report = json.loads(
            path.read_bytes().decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        checks = {row["id"]: row["pass"] for row in report["acceptance_checks"]}
        if (
            report.get("verdict") != "REVIEW_REQUIRED"
            or checks.get("pre-registration-committed-before-implementation") is not False
            or checks.get("hosted-ci-at-final-head") is not False
            or report.get("pre_registration", {}).get("committed_before_implementation")
            is not False
        ):
            raise ValueError(
                f"Frozen report status or unmet gates changed: {relative.as_posix()}."
            )


def _extract_commit_archive(commit: str, destination: Path) -> None:
    archived = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "archive",
            "--format=tar",
            commit,
        ],
        check=True,
        capture_output=True,
    ).stdout
    seen: set[str] = set()
    with tarfile.open(fileobj=BytesIO(archived), mode="r:") as archive:
        for member in archive.getmembers():
            relative = PurePosixPath(member.name)
            if (
                relative.is_absolute()
                or not relative.parts
                or ".." in relative.parts
                or member.name in seen
            ):
                raise ValueError("Pinned Git archive contains an unsafe path.")
            seen.add(member.name)
            target = destination.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("Pinned Git archive contains an unreadable file.")
                with stream:
                    target.write_bytes(stream.read())
            else:
                raise ValueError("Pinned Git archive contains an unsupported file type.")


def _verify_commit_tree(commit: str, expected_tree: str) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "rev-parse",
            f"{commit}^{{tree}}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip() != expected_tree:
        raise ValueError(f"Pinned evaluator tree changed: {commit[:12]}.")


def _replay_pinned_commit(
    commit: str,
    expected_tree: str,
    outputs: tuple[Path, Path],
) -> None:
    _verify_commit_tree(commit, expected_tree)
    with tempfile.TemporaryDirectory(prefix="agent-k-fnr-pinned-replay-") as directory:
        checkout = Path(directory)
        _extract_commit_archive(commit, checkout)
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH")
        search_paths = [str(checkout / "src"), str(checkout)]
        if existing_pythonpath:
            search_paths.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(search_paths)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "evaluation.run_fnr_r3_candidate",
                "--write",
            ],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ValueError(
                f"Pinned evaluator replay failed: {commit[:12]} "
                f"(exit {result.returncode})."
            )
        for relative in outputs:
            generated_path = checkout / relative
            frozen_path = REPOSITORY_ROOT / relative
            if not generated_path.is_file() or not frozen_path.is_file():
                raise ValueError(f"Pinned replay report missing: {relative.as_posix()}.")
            generated = json.loads(
                generated_path.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_json_keys,
            )
            frozen = json.loads(
                frozen_path.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_json_keys,
            )
            if _canonicalize_historical_report(generated) != _canonicalize_historical_report(
                frozen
            ):
                raise ValueError(
                    f"Version-pinned report replay differs: {relative.as_posix()}."
                )


def _check_historical_reports() -> None:
    _verify_frozen_reports(HISTORICAL_REPORT_SHA256)
    _verify_frozen_reports(PORTABLE_R3E_REPORT_SHA256)
    _replay_pinned_commit(
        HISTORICAL_R3D_HEAD,
        HISTORICAL_R3D_TREE,
        HISTORICAL_OUTPUTS,
    )
    _replay_pinned_commit(
        HISTORICAL_R3E_HEAD,
        HISTORICAL_R3E_TREE,
        OUTPUTS,
    )


def _check_portable_r3e_reports() -> None:
    _verify_frozen_reports(PORTABLE_R3E_REPORT_SHA256)
    _replay_pinned_commit(
        HISTORICAL_R3E_HEAD,
        HISTORICAL_R3E_TREE,
        OUTPUTS,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write", action="store_true")
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--check-historical", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.check_historical:
            _check_historical_reports()
            print("Frozen FNR-R3 and R3E reports match pins and version-pinned replays.")
            return 0
        if args.check:
            _check_portable_r3e_reports()
            print("Portable FNR-R3E reports match their pins and pinned replay.")
            return 0
        git_metadata = REPOSITORY_ROOT / ".git"
        if git_metadata.exists():
            head = subprocess.run(
                ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if head != HISTORICAL_R3E_HEAD:
                raise ValueError(
                    "R3E reports are frozen; use the separately versioned R5 candidate runner."
                )
        reports = {
            OUTPUTS[0]: _build_portable_report("fnr_only", HISTORICAL_OUTPUTS[0]),
            OUTPUTS[1]: _build_portable_report(
                "fpr_r5_plus_fnr", HISTORICAL_OUTPUTS[1]
            ),
        }
        for relative, report in reports.items():
            path = REPOSITORY_ROOT / relative
            rendered = _render(report)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_output(path, rendered)
        print("Portable FNR-R3E reports regenerated at their pinned source revision.")
        return 0
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        print(f"FNR-R3 report verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
