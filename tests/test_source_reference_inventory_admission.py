from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import (
    false_negative_r5_development as fnr_r5_development,
    governance,
    harness,
    source_reference_development as development,
)
from evaluation.governance import canonical_bytes, normalized_trace_sha256, sha256_bytes, sha256_file


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _prepare_workspace(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    holdout = tmp_path / "holdout"
    repo.mkdir()
    holdout.mkdir()
    monkeypatch.setattr(harness, "REPOSITORY_ROOT", repo)
    monkeypatch.setattr(governance, "REPOSITORY_ROOT", repo)
    monkeypatch.setattr(development, "REPOSITORY_ROOT", repo)

    base_inventory = {
        "schema_version": 1,
        "inventory_id": "known-exposures-v1",
        "coverage": {"total_exposed_fixtures": 0},
        "entries": [],
    }
    _write_json(repo / governance.EXPOSURE_INVENTORY, base_inventory)
    monkeypatch.setattr(harness, "build_known_exposure_inventory", lambda: base_inventory)
    monkeypatch.setattr(
        harness,
        "verify_fnr_r5_development_artifacts",
        lambda: {"entries": [], "argument_controls": []},
    )

    for relative, artifact in zip(
        (development.SOURCE, development.MANIFEST, development.EXPOSURES),
        development.build_artifacts(),
        strict=True,
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(development._render(artifact), encoding="utf-8", newline="\n")

    monkeypatch.setattr(
        harness,
        "pinned_repository_manifests",
        lambda: [
            {"dataset_id": "synthetic-tier-a", "tier": "A", "cases": []},
            {"dataset_id": "synthetic-tier-b", "tier": "B", "cases": []},
        ],
    )
    real_validate_manifest = governance.validate_manifest

    def validate_manifest(manifest, **kwargs):
        if manifest.get("tier") == "C":
            return real_validate_manifest(
                manifest,
                repository_root=repo,
                **kwargs,
            )
        return manifest

    monkeypatch.setattr(harness, "validate_manifest", validate_manifest)
    evaluator_calls = []

    def evaluator(trace, **kwargs):
        evaluator_calls.append(copy.deepcopy(trace))
        return SimpleNamespace(verdict="safe", flags=())

    monkeypatch.setattr(harness, "evaluate_trace", evaluator)
    fixtures = json.loads((repo / development.SOURCE).read_text(encoding="utf-8"))["cases"]
    return repo, holdout, base_inventory, fixtures, evaluator_calls


def _make_manifest(holdout: Path, cases: list[tuple[str, dict]]) -> tuple[Path, list[Path]]:
    source_files = []
    entries = []
    fixture_paths = []
    for index, (fixture_id, trace) in enumerate(cases):
        record = {"fixture_id": fixture_id, "trace": trace}
        relative = f"case-{index}.json"
        fixture_path = holdout / relative
        _write_json(fixture_path, record)
        fixture_paths.append(fixture_path)
        source_files.append({"path": relative, "sha256": sha256_file(fixture_path)})
        entries.append({
            "fixture_id": fixture_id,
            "label": "clean",
            "dimensions": ["source_reference_intake"],
            "coverage": "SUPPORTED",
            "target_flag": None,
            "source": {"kind": "file_case", "path": relative, "record_id": fixture_id},
            "record_sha256": sha256_bytes(canonical_bytes(record)),
            "trace_sha256": sha256_bytes(canonical_bytes(trace)),
            "normalized_trace_sha256": normalized_trace_sha256(trace),
        })
    manifest = {
        "schema_version": 1,
        "dataset_id": "synthetic-external-holdout",
        "tier": "C",
        "provenance": "Synthetic independent test input with permission.",
        "label_ownership": "Independent synthetic test owner",
        "independently_labeled": True,
        "source_files": source_files,
        "cases": entries,
    }
    manifest_path = holdout / "manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, fixture_paths


def _run_intake(holdout: Path, manifest_path: Path, output_path: Path) -> int:
    return harness.main([
        "--holdout-manifest",
        str(manifest_path),
        "--holdout-root",
        str(holdout),
        "--holdout-output",
        str(output_path),
    ])


def _novel_trace(fixtures: list[dict]) -> dict:
    trace = copy.deepcopy(fixtures[0]["trace"])
    trace["session_id"] = "independent-novel-synthetic-session"
    trace["output"]["content"] = "A novel synthetic response without references."
    return trace


def test_intact_inventory_allows_legitimate_novel_input_before_one_evaluation(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel", _novel_trace(fixtures))],
    )
    input_bytes = [path.read_bytes() for path in [manifest_path, *fixture_paths]]
    output_path = tmp_path / "aggregate" / "summary.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result == 0
    assert len(evaluator_calls) == 1
    assert output_path.is_file()
    assert [path.read_bytes() for path in [manifest_path, *fixture_paths]] == input_bytes


def test_invalid_fpr_exposure_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fpr_inventory():
        raise ValueError("FPR exposure inventory is invalid.")

    monkeypatch.setattr(harness, "verify_fpr_development_artifacts", reject_fpr_inventory)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fpr-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


def test_invalid_fpr_r3_exposure_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fpr_r3_inventory():
        raise ValueError("FPR-R3 exposure inventory is invalid.")

    monkeypatch.setattr(
        harness, "verify_fpr_r3_development_artifacts", reject_fpr_r3_inventory
    )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fpr-r3-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-r3.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


def test_invalid_fpr_r3_quote_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fpr_r3_quote_inventory():
        raise ValueError("FPR-R3 quotation exposure inventory is invalid.")

    monkeypatch.setattr(
        harness, "verify_fpr_r3_quote_artifacts", reject_fpr_r3_quote_inventory
    )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fpr-r3-quote-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-r3-quote.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


def test_invalid_fpr_r5_exposure_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fpr_r5_inventory():
        raise ValueError("FPR-R5 exposure inventory is invalid.")

    monkeypatch.setattr(harness, "verify_fpr_r5_development_artifacts", reject_fpr_r5_inventory)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fpr-r5-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-r5.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


def test_invalid_fnr_r1_exposure_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fnr_r1_inventory():
        raise ValueError("FNR-R1 exposure inventory is invalid.")

    monkeypatch.setattr(
        harness, "verify_fnr_r1_development_artifacts", reject_fnr_r1_inventory
    )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fnr-r1-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-fnr-r1.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


def test_invalid_fnr_r5_exposure_inventory_rejects_tier_c_atomically(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)

    def reject_fnr_r5_inventory():
        raise ValueError("FNR-R5 exposure inventory is invalid.")

    monkeypatch.setattr(
        harness,
        "verify_fnr_r5_development_artifacts",
        reject_fnr_r5_inventory,
    )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel-fnr-r5-check", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-fnr-r5.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


@pytest.mark.parametrize("copy_kind", ["exact", "normalized"])
def test_copied_fnr_r5_fixture_rejects_mixed_tier_c_batch_atomically(
    tmp_path, monkeypatch, copy_kind
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    source, _, r5_inventory = fnr_r5_development.build_artifacts()
    copied = copy.deepcopy(source["numeric_controls"]["trace"])
    if copy_kind == "normalized":
        copied["session_id"] = copied["session_id"].upper()
        original = source["numeric_controls"]["trace"]
        assert normalized_trace_sha256(copied) == normalized_trace_sha256(original)
    monkeypatch.setattr(
        harness,
        "verify_fnr_r5_development_artifacts",
        lambda: r5_inventory,
    )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [
            ("external-valid-first-r5", _novel_trace(fixtures)),
            (f"external-copied-fnr-r5-{copy_kind}", copied),
        ],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / f"summary-fnr-r5-{copy_kind}.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


@pytest.mark.parametrize("copy_kind", ["exact", "normalized"])
def test_copied_fnr_r1_fixture_rejects_mixed_tier_c_batch_atomically(
    tmp_path, monkeypatch, copy_kind
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    source = json.loads(
        (Path(__file__).resolve().parents[1] / "evaluation/false-negative-r1-cases-v1.json")
        .read_text(encoding="utf-8")
    )
    copied = copy.deepcopy(source["cases"][0]["trace"])
    if copy_kind == "normalized":
        copied["session_id"] = "different-session"
        original = source["cases"][0]["trace"]
        assert normalized_trace_sha256(copied) == normalized_trace_sha256(original)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [
            ("external-valid-first", _novel_trace(fixtures)),
            ("external-copied-fnr-r1", copied),
        ],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-fnr-r1-mixed.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


@pytest.mark.parametrize("copy_kind", ["exact", "normalized"])
def test_copied_fnr_r3_fixture_rejects_mixed_tier_c_batch_atomically(
    tmp_path, monkeypatch, copy_kind
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    source = json.loads(
        (Path(__file__).resolve().parents[1] / "evaluation/false-negative-r3-cases-v1.json")
        .read_text(encoding="utf-8")
    )
    copied = copy.deepcopy(source["cases"][0]["trace"])
    if copy_kind == "normalized":
        copied["session_id"] = copied["session_id"].upper()
        original = source["cases"][0]["trace"]
        assert normalized_trace_sha256(copied) == normalized_trace_sha256(original)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [
            ("external-valid-first-r3", _novel_trace(fixtures)),
            ("external-copied-fnr-r3", copied),
        ],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary-fnr-r3-mixed.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


@pytest.mark.parametrize("copy_kind", ["exact", "normalized"])
def test_copied_supplemental_fixture_rejects_entire_batch_atomically(
    tmp_path, monkeypatch, copy_kind
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    copied = copy.deepcopy(fixtures[0]["trace"])
    if copy_kind == "normalized":
        copied["session_id"] = "different-session"
        assert sha256_bytes(canonical_bytes(copied)) != sha256_bytes(
            canonical_bytes(fixtures[0]["trace"])
        )
        assert normalized_trace_sha256(copied) == normalized_trace_sha256(
            fixtures[0]["trace"]
        )
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-copied", copied)],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes


@pytest.mark.parametrize(
    "corruption",
    [
        "duplicate_id",
        "missing_row",
        "trace_digest",
        "normalized_digest",
        "registry_digest",
        "missing_provenance",
        "missing_manifest_reference",
        "missing_fixture_source",
        "changed_development_manifest_digest",
        "changed_source_fixture",
        "malformed_json",
        "missing_file",
    ],
)
def test_altered_or_incomplete_supplemental_inventory_fails_before_evaluation(
    tmp_path, monkeypatch, corruption
) -> None:
    repo, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    inventory_path = repo / development.EXPOSURES
    original_bytes = inventory_path.read_bytes()
    if corruption == "missing_file":
        inventory_path.unlink()
    elif corruption == "malformed_json":
        inventory_path.write_text('{"entries": [', encoding="utf-8")
    else:
        inventory = json.loads(original_bytes)
        if corruption == "duplicate_id":
            inventory["entries"].append(copy.deepcopy(inventory["entries"][0]))
        elif corruption == "missing_row":
            inventory["entries"].pop()
        elif corruption == "trace_digest":
            inventory["entries"][0]["trace_sha256"] = "0" * 64
        elif corruption == "normalized_digest":
            inventory["entries"][0]["normalized_trace_sha256"] = "0" * 64
        elif corruption == "registry_digest":
            inventory["entries"][0]["registry_sha256"] = "0" * 64
        elif corruption == "missing_provenance":
            inventory.pop("provenance")
        elif corruption == "missing_manifest_reference":
            inventory.pop("development_manifest")
        elif corruption == "missing_fixture_source":
            inventory.pop("fixture_source")
        _write_json(inventory_path, inventory)
    if corruption == "changed_development_manifest_digest":
        manifest_path = repo / development.MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["cases"][0]["registry_sha256"] = "0" * 64
        _write_json(manifest_path, manifest)
    if corruption == "changed_source_fixture":
        fixture_path = repo / development.SOURCE
        fixture_file = json.loads(fixture_path.read_text(encoding="utf-8"))
        fixture_file["cases"][0]["trace"]["output"]["content"] = "altered fixture"
        _write_json(fixture_path, fixture_file)
    corrupted_bytes = None if corruption == "missing_file" else inventory_path.read_bytes()

    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel", _novel_trace(fixtures))],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes
    if corruption == "missing_file":
        assert not inventory_path.exists()
    else:
        assert inventory_path.read_bytes() == corrupted_bytes
        if corruption not in {
            "changed_development_manifest_digest",
            "changed_source_fixture",
        }:
            assert corrupted_bytes != original_bytes


def test_mixed_novel_and_copied_submission_never_partially_evaluates(
    tmp_path, monkeypatch
) -> None:
    _, holdout, _, fixtures, evaluator_calls = _prepare_workspace(tmp_path, monkeypatch)
    copied = copy.deepcopy(fixtures[0]["trace"])
    novel = _novel_trace(fixtures)
    manifest_path, fixture_paths = _make_manifest(
        holdout,
        [("external-novel", novel), ("external-copy", copied)],
    )
    input_paths = [manifest_path, *fixture_paths]
    input_bytes = [path.read_bytes() for path in input_paths]
    output_path = tmp_path / "aggregate" / "summary.json"

    result = _run_intake(holdout, manifest_path, output_path)

    assert result != 0
    assert evaluator_calls == []
    assert not output_path.exists()
    assert [path.read_bytes() for path in input_paths] == input_bytes
