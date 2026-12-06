from __future__ import annotations

import copy
from evaluation.false_positive_development import build_artifacts
from evaluation import false_positive_development as development
from evaluation.governance import (
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
    validate_known_exposure,
)
import pytest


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


def test_supplemental_inventory_reconstruction_rejects_tampering(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(development, "REPOSITORY_ROOT", tmp_path)
    artifacts = build_artifacts()
    paths = (development.SOURCE, development.CONTRACTS, development.MANIFEST, development.EXPOSURES)
    for path, artifact in zip(paths, artifacts, strict=True):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(development._render(artifact), encoding="utf-8", newline="\n")
    development.verify_artifacts()
    inventory = tmp_path / development.EXPOSURES
    inventory.write_text('{"entries":[]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing or altered"):
        development.verify_artifacts()


@pytest.mark.parametrize("normalized", [False, True])
def test_fpr_exposure_inventory_screens_exact_and_normalized_copies(normalized: bool) -> None:
    fixture_file, _, _, inventory = build_artifacts()
    source = next(
        case for case in fixture_file["cases"]
        if case["fixture_id"] == "fpr-user-phrase-definition-clean-v1"
    )
    trace = copy.deepcopy(source["trace"])
    if normalized:
        trace["session_id"] = "different-session"
    external = {"cases": [{
        "fixture_id": "external-copy",
        "trace_sha256": sha256_bytes(canonical_bytes(trace)),
        "normalized_trace_sha256": normalized_trace_sha256(trace),
    }]}
    with pytest.raises(ValueError, match="known-exposure"):
        validate_known_exposure(external, {"entries": []}, supplemental_inventories=[inventory])
