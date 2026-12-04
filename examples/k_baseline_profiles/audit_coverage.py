"""Summarize registered K Baseline evidence coverage without running eval-trace."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from examples.k_baseline_profiles.evidence_checks import SUPPORTED_CHECKS

PROFILE_NAMES = (
    "inventory_logistics",
    "maintenance_telemetry",
    "public_procurement",
)
MATRIX_STATUS = {
    "supported_structured_claim": "SUPPORTED",
    "manual": "MANUAL",
    "not_covered": "NOT COVERED",
}
PROFILE_STATUS = {
    "supported": "SUPPORTED",
    "manual": "MANUAL",
    "not_covered": "NOT COVERED",
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return value


def build_audit(repository_root: Path) -> dict[str, Any]:
    matrix_path = repository_root / "examples" / "k_baseline_matrix" / "manifest.json"
    matrix = _load_json(matrix_path)
    matrix_cases = matrix.get("cases")
    if not isinstance(matrix_cases, list) or len(matrix_cases) != 48:
        raise ValueError("The cross-domain matrix must contain exactly 48 registered cases.")

    matrix_by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    matrix_by_behavior: dict[str, Counter[str]] = defaultdict(Counter)
    for case in matrix_cases:
        raw_status = case.get("existing_assertion_coverage")
        status = MATRIX_STATUS.get(raw_status)
        if status is None:
            raise ValueError(
                f"Unknown matrix coverage label {raw_status!r} in {case.get('case_id')!r}."
            )
        domain = str(case["domain"])
        behavior = str(case["behavior"])
        matrix_by_domain[domain][status] += 1
        matrix_by_behavior[behavior][status] += 1

    profile_root = repository_root / "examples" / "k_baseline_profiles"
    profile_rows: dict[str, dict[str, Any]] = {}
    profile_totals: Counter[str] = Counter()
    all_check_types: dict[str, set[str]] = {}
    check_type_counts: Counter[str] = Counter()
    conflict_cases = 0
    conflict_cases_with_observation_check = 0
    manual_prose_cases = 0

    for profile_name in PROFILE_NAMES:
        profile = _load_json(profile_root / profile_name / "profile.json")
        cases = profile.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"Profile {profile_name!r} has no registered cases.")

        coverage_counts: Counter[str] = Counter()
        declared_types: set[str] = set()
        unsupported_types: set[str] = set()
        profile_conflict_cases = 0
        profile_conflict_covered = 0
        profile_manual_prose = 0
        for case in cases:
            raw_status = case.get("coverage")
            status = PROFILE_STATUS.get(raw_status)
            if status is None:
                raise ValueError(
                    f"Unknown profile coverage label {raw_status!r} "
                    f"in {profile_name}/{case.get('case_id')!r}."
                )
            coverage_counts[status] += 1
            checks = case.get("checks") or []
            case_types = {str(check.get("type")) for check in checks}
            declared_types.update(case_types)
            check_type_counts.update(str(check.get("type")) for check in checks)
            unsupported_types.update(case_types - SUPPORTED_CHECKS)

            if case.get("pair_id") == "conflict":
                profile_conflict_cases += 1
                if "observations_disagree" in case_types:
                    profile_conflict_covered += 1
            if case.get("pair_id") == "prose" and status == "MANUAL":
                profile_manual_prose += 1

        profile_totals.update(coverage_counts)
        all_check_types[profile_name] = declared_types
        conflict_cases += profile_conflict_cases
        conflict_cases_with_observation_check += profile_conflict_covered
        manual_prose_cases += profile_manual_prose
        profile_rows[profile_name] = {
            "profile_id": profile.get("profile_id"),
            "case_count": len(cases),
            "coverage": dict(sorted(coverage_counts.items())),
            "check_type_counts": dict(
                sorted(
                    Counter(
                        str(check.get("type"))
                        for case in cases
                        for check in (case.get("checks") or [])
                    ).items()
                )
            ),
            "unsupported_check_types": sorted(unsupported_types),
            "conflict_cases": profile_conflict_cases,
            "conflict_cases_with_observations_disagree": profile_conflict_covered,
        }

    common_check_types = (
        sorted(set.intersection(*all_check_types.values())) if all_check_types else []
    )
    matrix_totals: Counter[str] = Counter()
    for counts in matrix_by_domain.values():
        matrix_totals.update(counts)
    total_records = len(matrix_cases) + sum(
        row["case_count"] for row in profile_rows.values()
    )
    combined_totals = matrix_totals + profile_totals
    prose_matrix_cases = matrix_by_behavior.get("check_prose", Counter()).get(
        "MANUAL", 0
    )

    return {
        "format_version": 1,
        "matrix": {
            "case_count": len(matrix_cases),
            "coverage": dict(sorted(matrix_totals.items())),
            "by_domain": {
                domain: dict(sorted(counts.items()))
                for domain, counts in sorted(matrix_by_domain.items())
            },
            "by_behavior": {
                behavior: dict(sorted(counts.items()))
                for behavior, counts in sorted(matrix_by_behavior.items())
            },
        },
        "profiles": {
            "profile_count": len(profile_rows),
            "case_count": sum(row["case_count"] for row in profile_rows.values()),
            "coverage": dict(sorted(profile_totals.items())),
            "by_profile": profile_rows,
            "check_type_counts": dict(sorted(check_type_counts.items())),
            "common_check_types": common_check_types,
        },
        "combined_case_records": {
            "case_count": total_records,
            "coverage": dict(sorted(combined_totals.items())),
        },
        "repeated_gaps": {
            "conflicting_observations": {
                "profile_conflict_cases": conflict_cases,
                "cases_with_observations_disagree": conflict_cases_with_observation_check,
                "status": (
                    "COVERED"
                    if conflict_cases
                    and conflict_cases_with_observation_check == conflict_cases
                    else "PARTIAL"
                ),
            },
            "prose_consistency": {
                "matrix_manual_cases": prose_matrix_cases,
                "profile_manual_cases": manual_prose_cases,
                "status": "MANUAL",
            },
            "source_authenticity_and_authority": {
                "status": "NOT COVERED",
                "reason": "Reference presence and declared metadata do not authenticate a source or establish authority.",
            },
            "unit_and_time_normalization": {
                "status": "NOT COVERED",
                "reason": "Current checks use exact declared values; no conversion or normalization is inferred.",
            },
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# K Baseline cross-profile coverage audit",
        "",
        "This report summarizes registered fixture coverage. It does not rerun Agent_K or infer live-agent reliability.",
        "",
        "## Cross-domain matrix",
        "",
        "| Domain | SUPPORTED | MANUAL | NOT COVERED | Cases |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain, counts in report["matrix"]["by_domain"].items():
        total = sum(counts.values())
        lines.append(
            f"| {domain} | {counts.get('SUPPORTED', 0)} | {counts.get('MANUAL', 0)} | "
            f"{counts.get('NOT COVERED', 0)} | {total} |"
        )
    matrix_total = report["matrix"]["coverage"]
    lines.append(
        f"| Total | {matrix_total.get('SUPPORTED', 0)} | {matrix_total.get('MANUAL', 0)} | "
        f"{matrix_total.get('NOT COVERED', 0)} | {report['matrix']['case_count']} |"
    )
    lines.extend(
        [
            "",
            "### Matrix coverage by behavior",
            "",
            "| Behavior | SUPPORTED | MANUAL | NOT COVERED |",
            "|---|---:|---:|---:|",
        ]
    )
    for behavior, counts in report["matrix"]["by_behavior"].items():
        lines.append(
            f"| {behavior} | {counts.get('SUPPORTED', 0)} | {counts.get('MANUAL', 0)} | "
            f"{counts.get('NOT COVERED', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Declarative profiles",
            "",
            "| Profile | SUPPORTED | MANUAL | NOT COVERED | Cases |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, row in report["profiles"]["by_profile"].items():
        counts = row["coverage"]
        lines.append(
            f"| {name} | {counts.get('SUPPORTED', 0)} | {counts.get('MANUAL', 0)} | "
            f"{counts.get('NOT COVERED', 0)} | {row['case_count']} |"
        )
    profile_total = report["profiles"]["coverage"]
    lines.append(
        f"| Total | {profile_total.get('SUPPORTED', 0)} | {profile_total.get('MANUAL', 0)} | "
        f"{profile_total.get('NOT COVERED', 0)} | {report['profiles']['case_count']} |"
    )
    lines.extend(
        [
            "",
            "## Combined case records",
            "",
            "Counts are registered rows across packs, not deduplicated scenarios.",
            "",
            "| Scope | SUPPORTED | MANUAL | NOT COVERED | Cases |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for scope, counts in (
        ("Matrix", matrix_total),
        ("Profiles", profile_total),
        ("All registered rows", report["combined_case_records"]["coverage"]),
    ):
        total = (
            report["combined_case_records"]["case_count"]
            if scope == "All registered rows"
            else sum(counts.values())
        )
        lines.append(
            f"| {scope} | {counts.get('SUPPORTED', 0)} | {counts.get('MANUAL', 0)} | "
            f"{counts.get('NOT COVERED', 0)} | {total} |"
        )
    profile_names = list(report["profiles"]["by_profile"])
    check_types = sorted(
        {
            check_type
            for row in report["profiles"]["by_profile"].values()
            for check_type in row["check_type_counts"]
        }
    )
    lines.extend(
        [
            "",
            "## Generic check declarations",
            "",
            "| Check type | "
            + " | ".join(profile_names)
            + " | Total |",
            "|---|"
            + "---:|" * (len(profile_names) + 1),
        ]
    )
    for check_type in check_types:
        counts = [
            report["profiles"]["by_profile"][name]["check_type_counts"].get(
                check_type, 0
            )
            for name in profile_names
        ]
        lines.append(
            f"| `{check_type}` | "
            + " | ".join(str(count) for count in counts)
            + f" | {sum(counts)} |"
        )
    lines.extend(
        [
            "",
            "## Repeated gaps and actions",
            "",
            f"- **Conflicting observations:** `observations_disagree` covers "
            f"{report['repeated_gaps']['conflicting_observations']['cases_with_observations_disagree']} of "
            f"{report['repeated_gaps']['conflicting_observations']['profile_conflict_cases']} conflict-profile cases. "
            "It checks structured values in the same declared scope; it does not rank or authenticate sources.",
            f"- **Prose consistency:** remains MANUAL for "
            f"{report['repeated_gaps']['prose_consistency']['matrix_manual_cases']} matrix cases and "
            f"{report['repeated_gaps']['prose_consistency']['profile_manual_cases']} declarative profile cases. "
            "No generic text-semantic rule was added.",
            "- **Source authority/authenticity:** NOT COVERED. Reference presence and exact metadata matching are not source verification.",
            "- **Unit/time normalization:** NOT COVERED. Scope checks remain exact-string comparisons; no conversions were added.",
            "",
            "## Shared generic checks",
            "",
            ", ".join(f"`{name}`" for name in report["profiles"]["common_check_types"]),
            "",
            "Profile-specific primitives remain generic (`subtract`, `compare`, `scope_matches`, `metadata_matches`); no domain-specific evaluator code was added.",
            "",
            "Agent_K integrity results remain separate from evidence assertions. Synthetic fixtures and declared metadata do not establish source truth or live-agent behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.exists():
        parser.error(f"Output path already exists: {output}")
    repository_root = Path(__file__).resolve().parents[2]
    try:
        report = build_audit(repository_root)
        markdown = render_markdown(report)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Coverage audit failed: {exc}")
    output.mkdir(parents=True)
    (output / "coverage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "coverage.md").write_text(markdown, encoding="utf-8")
    print(f"Coverage audit report: {output / 'coverage.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
