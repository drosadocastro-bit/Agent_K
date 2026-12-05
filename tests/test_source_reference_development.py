from __future__ import annotations

import json
import copy

import pytest

from agent_k.cli import main as cli_main
from agent_k.source_references import resolve_source_references
from evaluation.governance import (
    REPOSITORY_ROOT,
    SOURCE_REFERENCE_EXPOSURE_INVENTORY,
    validate_known_exposure,
)
from evaluation.source_reference_development import (
    EXPOSURES,
    MANIFEST,
    SOURCE,
    main,
)
from evaluation.governance import validate_source_registry_exposure


def _read(relative):
    return json.loads((REPOSITORY_ROOT / relative).read_text(encoding="utf-8"))


def test_source_reference_development_artifacts_are_reproducible(capsys) -> None:
    assert main(["--check"]) == 0
    assert "8" in capsys.readouterr().out
    cases = _read(SOURCE)["cases"]
    manifest = _read(MANIFEST)
    exposures = _read(EXPOSURES)

    assert len(cases) == len(manifest["cases"]) == 8
    assert len(exposures["entries"]) == 8
    assert all("expected_classifications" not in item["trace"] for item in cases)
    assert all("expected_classifications" not in item["registry"] for item in cases)
    assert all("reference_label" not in item["registry"] for item in cases)
    assert _read("evaluation/manifests/tier-b-v1.json")["cases"]
    assert len(_read("evaluation/manifests/tier-b-v1.json")["cases"]) == 17
    original = cases[0]
    changed_label = copy.deepcopy(original)
    changed_label["expected_classifications"] = ["REFERENCE_NOT_FOUND"]
    assert resolve_source_references(original["trace"], original["registry"]) == (
        resolve_source_references(changed_label["trace"], changed_label["registry"])
    )


def test_supplemental_source_reference_exposures_are_screened_for_future_holdouts() -> None:
    exposure = _read(SOURCE_REFERENCE_EXPOSURE_INVENTORY)["entries"][0]
    base_inventory = {"entries": []}
    external_case = {
        "fixture_id": "external-new-id",
        "trace_sha256": "a" * 64,
        "normalized_trace_sha256": "b" * 64,
        "registry_sha256": exposure["registry_sha256"],
    }
    external = {"cases": [external_case]}

    with pytest.raises(ValueError, match="source-registry known-exposure"):
        validate_known_exposure(
            external,
            base_inventory,
            supplemental_inventories=[_read(SOURCE_REFERENCE_EXPOSURE_INVENTORY)],
        )
    with pytest.raises(ValueError, match="source-registry known-exposure"):
        validate_source_registry_exposure(
            exposure["registry_sha256"],
            [_read(SOURCE_REFERENCE_EXPOSURE_INVENTORY)],
        )


def test_supplemental_inventory_rejects_exact_and_normalized_trace_copies() -> None:
    exposure = _read(SOURCE_REFERENCE_EXPOSURE_INVENTORY)["entries"][0]
    inventory = {"entries": []}
    supplemental = _read(SOURCE_REFERENCE_EXPOSURE_INVENTORY)
    external_case = {
        "fixture_id": "not-the-known-id",
        "trace_sha256": exposure["trace_sha256"],
        "normalized_trace_sha256": "c" * 64,
    }
    with pytest.raises(ValueError, match="exact known-exposure"):
        validate_known_exposure(
            {"cases": [external_case]},
            inventory,
            supplemental_inventories=[supplemental],
        )
    external_case["trace_sha256"] = "d" * 64
    external_case["normalized_trace_sha256"] = exposure["normalized_trace_sha256"]
    with pytest.raises(ValueError, match="normalized known-exposure"):
        validate_known_exposure(
            {"cases": [external_case]},
            inventory,
            supplemental_inventories=[supplemental],
        )


def test_cli_resolves_versioned_registry_files_without_side_effect_reports(tmp_path, capsys) -> None:
    fixture = _read(SOURCE)["cases"][0]
    trace_path = tmp_path / "trace.json"
    registry_path = tmp_path / "source-registry.json"
    trace_path.write_text(json.dumps(fixture["trace"]), encoding="utf-8")
    registry_path.write_text(json.dumps(fixture["registry"]), encoding="utf-8")

    assert cli_main(
        ["eval-source-refs", str(trace_path), "--registry", str(registry_path)]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["registry_status"] == "valid"
    assert report["references"][0]["classification"] == "REFERENCE_RESOLVED"
    assert report["scoring_effect"] == "none"
    assert not (tmp_path / "evaluation.json").exists()
