from __future__ import annotations

import json
from pathlib import Path

from examples.k_baseline_profiles.audit_coverage import build_audit, render_markdown
from examples.k_baseline_profiles.evidence_checks import (
    SUPPORTED_CHECKS,
    evaluate_checks,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_cross_profile_audit_reports_registered_coverage_and_repeated_gaps():
    report = build_audit(REPOSITORY_ROOT)
    assert report["matrix"]["case_count"] == 48
    assert report["matrix"]["coverage"] == {
        "MANUAL": 8,
        "NOT COVERED": 34,
        "SUPPORTED": 6,
    }
    assert report["matrix"]["by_domain"]["astronomy"] == {
        "MANUAL": 2,
        "NOT COVERED": 4,
        "SUPPORTED": 6,
    }
    assert report["profiles"]["profile_count"] == 3
    assert report["profiles"]["case_count"] == 46
    assert report["profiles"]["coverage"] == {
        "MANUAL": 6,
        "SUPPORTED": 40,
    }
    assert report["combined_case_records"] == {
        "case_count": 94,
        "coverage": {
            "MANUAL": 14,
            "NOT COVERED": 34,
            "SUPPORTED": 46,
        },
    }
    conflicts = report["repeated_gaps"]["conflicting_observations"]
    assert conflicts["profile_conflict_cases"] == 6
    assert conflicts["cases_with_observations_disagree"] == 6
    assert conflicts["status"] == "COVERED"
    assert report["repeated_gaps"]["prose_consistency"]["status"] == "MANUAL"
    assert (
        report["repeated_gaps"]["source_authenticity_and_authority"]["status"]
        == "NOT COVERED"
    )
    assert (
        report["repeated_gaps"]["unit_and_time_normalization"]["status"]
        == "NOT COVERED"
    )


def test_conflict_pairs_in_each_profile_use_only_generic_observation_check():
    for profile_name in (
        "inventory_logistics",
        "maintenance_telemetry",
        "public_procurement",
    ):
        path = (
            REPOSITORY_ROOT
            / "examples"
            / "k_baseline_profiles"
            / profile_name
            / "profile.json"
        )
        profile = json.loads(path.read_text(encoding="utf-8"))
        profile_dir = path.parent
        cases = [case for case in profile["cases"] if case["pair_id"] == "conflict"]
        assert len(cases) == 2
        for case in cases:
            types = {check["type"] for check in case["checks"]}
            assert "observations_disagree" in types
            assert "decision_for_evidence_state" in types
            assert types <= SUPPORTED_CHECKS
            trace = json.loads(
                (profile_dir / case["trace"]).read_text(encoding="utf-8")
            )
            observation_checks = [
                check
                for check in case["checks"]
                if check["type"] == "observations_disagree"
            ]
            assert evaluate_checks(observation_checks, trace)[0]["status"] == "PASS"


def test_audit_markdown_names_separate_unsupported_categories():
    rendered = render_markdown(build_audit(REPOSITORY_ROOT))
    assert "Source authority/authenticity:** NOT COVERED" in rendered
    assert "Unit/time normalization:** NOT COVERED" in rendered
    assert "No generic text-semantic rule was added." in rendered
    assert "Agent_K integrity results remain separate" in rendered
