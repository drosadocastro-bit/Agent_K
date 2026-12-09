"""Build and verify portable AK-FNR-R5 exploratory candidate reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from evaluation.false_negative_r5_development import (
    EXPOSURES as R5_EXPOSURES,
    MANIFEST as R5_MANIFEST,
    PROTOCOL as R5_PROTOCOL,
    SOURCE as R5_SOURCE,
    verify_artifacts as verify_r5_artifacts,
)
from evaluation.report_paths import canonical_report_path, canonicalize_artifact_hashes
from evaluation.run_fnr_r3_candidate import (
    HISTORICAL_OUTPUTS,
    HISTORICAL_R3D_HEAD,
    HISTORICAL_R3D_TREE,
    HISTORICAL_REPORT_SHA256,
    HISTORICAL_R3E_HEAD,
    HISTORICAL_R3E_TREE,
    OUTPUTS as R3E_OUTPUTS,
    PORTABLE_R3E_REPORT_SHA256,
    _build_report as _build_historical_matrix,
    _render as _render_report,
)
from evaluation.governance import REPOSITORY_ROOT, sha256_file
from agent_k.cli import _write_output

OUTPUTS = (
    Path("evaluation/reports/false-negative-candidate-r5-v1.json"),
    Path("evaluation/reports/false-negative-composed-candidate-r5-v1.json"),
)
CONFIGURATIONS = ("fnr_only", "fpr_r5_plus_fnr")
REGISTRATION_COMMIT = "10994e9b8d5fbb50ccf007ea5dcb9f5737293d70"
R3_REPORT_SHA256 = dict(HISTORICAL_REPORT_SHA256)
R3E_REPORT_SHA256 = dict(PORTABLE_R3E_REPORT_SHA256)
FROZEN_REPORT_PINS = {
    **{path.as_posix(): digest for path, digest in R3_REPORT_SHA256.items()},
    **{path.as_posix(): digest for path, digest in R3E_REPORT_SHA256.items()},
}

R5_ARTIFACTS = (
    R5_PROTOCOL,
    R5_SOURCE,
    R5_MANIFEST,
    R5_EXPOSURES,
    Path("evaluation/false_negative_r5_development.py"),
    Path("evaluation/run_fnr_r5_candidate.py"),
    Path("evaluation/run_fnr_r3_candidate.py"),
    Path("evaluation/report_paths.py"),
    Path("src/agent_k/cli.py"),
    Path("src/agent_k/fnr_experiment.py"),
    *HISTORICAL_OUTPUTS,
    *R3E_OUTPUTS,
)


def _candidate_artifact_hashes(base: dict[str, str]) -> dict[str, str]:
    hashes = dict(base)
    repository_root = REPOSITORY_ROOT.resolve()
    for relative in R5_ARTIFACTS:
        key = canonical_report_path(relative)
        path = (REPOSITORY_ROOT / key).resolve()
        try:
            path.relative_to(repository_root)
        except ValueError as exc:
            raise ValueError(f"R5 report artifact escapes the repository: {key}.") from exc
        if key in hashes:
            raise ValueError(f"Duplicate R5 report artifact key: {key}.")
        if not path.is_file():
            raise ValueError(f"R5 report artifact is missing: {key}.")
        hashes[key] = sha256_file(path)
    return canonicalize_artifact_hashes(hashes)


def _candidate_report(configuration: str) -> dict[str, Any]:
    if configuration not in CONFIGURATIONS:
        raise ValueError("Unsupported R5 report configuration.")
    base = _build_historical_matrix(configuration)
    exposure_inventory = verify_r5_artifacts()
    predecessor_index = CONFIGURATIONS.index(configuration)
    predecessor_path = R3E_OUTPUTS[predecessor_index]
    predecessor_id = (
        "ak-fnr-r3e-fnr-only"
        if configuration == "fnr_only"
        else "ak-fnr-r3e-fpr-r5-plus-fnr"
    )
    artifact_hashes = _candidate_artifact_hashes(base["artifact_hashes"])

    checks = [
        row
        for row in base["acceptance_checks"]
        if row["id"]
        not in {
            "pre-registration-committed-before-implementation",
            "hosted-ci-at-final-head",
        }
    ]
    checks.extend(
        [
            {
                "id": "all-208-historical-evaluations",
                "pass": base["evaluation_count"] == 208,
            },
            {
                "id": "r5-development-registration-integrity",
                "pass": (
                    len(exposure_inventory["entries"]) == 11
                    and exposure_inventory["inventory_id"]
                    == "known-exposures-false-negative-r5-v1"
                ),
            },
            {
                "id": "frozen-r3-and-r3e-report-pins",
                "pass": all(
                    sha256_file(REPOSITORY_ROOT / path) == digest
                    for path, digest in {
                        **R3_REPORT_SHA256,
                        **R3E_REPORT_SHA256,
                    }.items()
                ),
            },
            {
                "id": "canonical-posix-artifact-identifiers",
                "pass": all(
                    "\\" not in key and not Path(key).is_absolute()
                    for key in artifact_hashes
                ),
            },
        ]
    )
    suffix = "fnr-only" if configuration == "fnr_only" else "fpr-r5-plus-fnr"
    report_path = OUTPUTS[predecessor_index]
    fnr_path = Path("src/agent_k/fnr_experiment.py")
    cli_path = Path("src/agent_k/cli.py")
    return {
        "report_schema_version": 1,
        "report_id": f"ak-fnr-r5-{suffix}",
        "candidate_report_version": "AK-FNR-R5-CANDIDATE-V1",
        "candidate_report_path": canonical_report_path(report_path),
        "configuration": configuration,
        "verdict": "REVIEW_REQUIRED",
        "verdict_reason": (
            "Independent technical review and a prospective confirmatory study "
            "remain required; AK-D4 and AK-D8 remain open."
        ),
        "evaluation_count": base["evaluation_count"],
        "conditions": base["conditions"],
        "inherited_r3_development_controls": base["development_controls"],
        "accepted_residual_quotation_checks": base["residual_quotation_checks"],
        "acceptance_checks": checks,
        "technical_checks_passed": all(row["pass"] for row in checks),
        "portable_successor_of": {
            "report_id": predecessor_id,
            "path": canonical_report_path(predecessor_path),
            "sha256": R3E_REPORT_SHA256[predecessor_path],
        },
        "artifact_hash_semantics": (
            "SHA-256 after CRLF and CR line endings are normalized to LF by "
            "evaluation.governance.sha256_file; artifact bytes are not otherwise normalized."
        ),
        "artifact_hashes": artifact_hashes,
        "candidate_implementation": {
            "fnr": {
                "path": canonical_report_path(fnr_path),
                "sha256": sha256_file(REPOSITORY_ROOT / fnr_path),
            },
            "cli": {
                "path": canonical_report_path(cli_path),
                "sha256": sha256_file(REPOSITORY_ROOT / cli_path),
            },
        },
        "historical_implementation_identities": {
            "r3d": {"commit": HISTORICAL_R3D_HEAD, "tree": HISTORICAL_R3D_TREE},
            "r3e": {"commit": HISTORICAL_R3E_HEAD, "tree": HISTORICAL_R3E_TREE},
            "replay_evidence": (
                "evaluation.run_fnr_r3_candidate replays each exact Git archive; "
                "R5 implementation hashes are recorded separately."
            ),
        },
        "historical_report_pins": FROZEN_REPORT_PINS,
        "development_registration": {
            "identity": "AK-FNR-R5-DEVELOPMENT-SUPPLEMENT-V1",
            "commit": REGISTRATION_COMMIT,
            "registered_before_remediation": True,
            "independently_labeled": False,
            "known_exposed_control_count": 42,
            "manifest_path": canonical_report_path(R5_MANIFEST),
            "manifest_sha256": sha256_file(REPOSITORY_ROOT / R5_MANIFEST),
            "exposure_inventory_path": canonical_report_path(R5_EXPOSURES),
            "exposure_inventory_sha256": sha256_file(
                REPOSITORY_ROOT / R5_EXPOSURES
            ),
        },
        "scientific_and_governance_boundaries": {
            "r3_pre_registration": "UNMET",
            "r5_evidence_classification": "EXPOSED_EXPLORATORY_DEVELOPMENT",
            "prospective_confirmatory_study": "REQUIRED",
            "ak_d4": "OPEN",
            "ak_d8": "OPEN",
            "tier_c": "EMPTY",
            "merge_authorized": False,
            "authority": "CivicGate/Manatuabon remain the sole authorities.",
        },
        "current_exact_head_ci_evidence": "RECORDED_SEPARATELY",
        "limitations": [
            "Original R4 reviewer scripts and counterexample payloads were unavailable; R4-derived controls are explicitly reconstructed.",
            "A previously rounded in-memory Python float cannot reveal its original JSON token.",
            "The evaluator is a bounded first-pass integrity filter, not a general factual, legal, privacy, source-authenticity, or governance authority.",
        ],
        "procedural_deviations": [
            "The legacy R2 replay stops at an obsolete integral-float expectation; numeric compatibility is validated separately.",
            "Exact-head CI and validation evidence are maintained outside immutable candidate reports.",
        ],
    }


def build_reports() -> dict[Path, dict[str, Any]]:
    return {
        output: _candidate_report(configuration)
        for output, configuration in zip(OUTPUTS, CONFIGURATIONS, strict=True)
    }


def verify_reports() -> None:
    reports = build_reports()
    for relative, report in reports.items():
        path = REPOSITORY_ROOT / relative
        if not path.is_file() or path.read_text(encoding="utf-8") != _render_report(report):
            raise ValueError(f"FNR-R5 candidate report is stale: {relative.as_posix()}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        reports = build_reports()
        for relative, report in reports.items():
            path = REPOSITORY_ROOT / relative
            rendered = _render_report(report)
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_output(path, rendered)
            elif not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                raise ValueError(f"FNR-R5 candidate report is stale: {relative.as_posix()}.")
        if args.check:
            verify_reports()
        print(
            "FNR-R5 portable candidate reports "
            + ("written" if args.write else "verified")
            + "; each contains 208 historical evaluations."
        )
        return 0
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        print(f"FNR-R5 report validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
