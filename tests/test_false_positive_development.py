from __future__ import annotations

from evaluation.false_positive_development import build_artifacts


def test_fpr_labels_and_contracts_are_outside_trace_inputs() -> None:
    fixtures, contracts, manifest, inventory = build_artifacts()
    assert len(fixtures["cases"]) == 14
    assert len(manifest["cases"]) == len(fixtures["cases"])
    assert len(inventory["entries"]) == len(fixtures["cases"])
    assert all(set(case) == {"fixture_id", "trace"} for case in fixtures["cases"])
    assert all(row["contract_sha256"] == manifest["contract_sha256"] for row in manifest["cases"])
    assert contracts["policy_id"] == "ak-fpr-tool-arguments-v1"
    assert {row["coverage"] for row in manifest["cases"]} == {"SUPPORTED", "MANUAL"}
    assert all(row["label"] in {"issue", "clean", None} for row in manifest["cases"])
