from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import pytest

from evaluation.governance import sha256_file
from evaluation.report_paths import (
    canonical_report_path,
    canonicalize_artifact_hashes,
    canonicalize_historical_path,
    validate_canonical_report_path,
)
from evaluation.run_fnr_r3_candidate import (
    HISTORICAL_OUTPUTS,
    OUTPUTS,
    _canonicalize_historical_report,
    _artifact_hashes,
)


def test_path_objects_emit_the_same_posix_identity_on_both_platforms() -> None:
    windows = PureWindowsPath(r"evaluation\manifests\controls.json")
    posix = PurePosixPath("evaluation/manifests/controls.json")

    assert canonical_report_path(windows) == canonical_report_path(posix)
    assert canonical_report_path(Path("evaluation/manifests/controls.json")) == (
        "evaluation/manifests/controls.json"
    )


@pytest.mark.parametrize(
    "path",
    [
        PurePosixPath("/evaluation/controls.json"),
        PureWindowsPath(r"C:\evaluation\controls.json"),
        PureWindowsPath(r"..\evaluation\controls.json"),
    ],
)
def test_absolute_and_escaping_path_objects_are_rejected(path: PurePath) -> None:
    with pytest.raises(ValueError):
        canonical_report_path(path)


@pytest.mark.parametrize(
    "key",
    [
        "",
        "/evaluation/controls.json",
        r"evaluation\controls.json",
        "evaluation//controls.json",
        "evaluation/../controls.json",
        "evaluation/./controls.json",
        "C:/evaluation/controls.json",
        "evaluation/control. ",
        "evaluation/CON.json",
    ],
)
def test_noncanonical_or_nonportable_keys_are_rejected(key: str) -> None:
    with pytest.raises(ValueError):
        validate_canonical_report_path(key)


def test_legacy_separator_compatibility_is_narrow_and_collision_safe() -> None:
    assert canonicalize_historical_path(
        r"evaluation\manifests\controls.json"
    ) == "evaluation/manifests/controls.json"
    with pytest.raises(ValueError):
        canonicalize_historical_path(r"..\outside.json")
    with pytest.raises(ValueError):
        canonicalize_historical_path(r"evaluation\manifests/controls.json")
    with pytest.raises(ValueError):
        canonicalize_artifact_hashes(
            {
                r"evaluation\controls.json": "a" * 64,
                "evaluation/controls.json": "b" * 64,
            },
            allow_historical_separators=True,
        )


def test_duplicate_json_object_keys_are_rejected() -> None:
    from evaluation.run_fnr_r3_candidate import _reject_duplicate_json_keys

    with pytest.raises(ValueError, match="duplicate JSON key"):
        json.loads(
            '{"artifact_hashes":{"evaluation/a.json":"%s",'
            '"evaluation/a.json":"%s"}}' % ("a" * 64, "b" * 64),
            object_pairs_hook=_reject_duplicate_json_keys,
        )


def test_artifact_identity_remains_case_sensitive() -> None:
    hashes = canonicalize_artifact_hashes(
        {"evaluation/A.json": "a" * 64, "evaluation/a.json": "b" * 64}
    )
    assert list(hashes) == ["evaluation/A.json", "evaluation/a.json"]


def test_artifact_content_hash_uses_documented_line_ending_semantics(
    tmp_path: Path,
) -> None:
    lf = tmp_path / "lf.txt"
    crlf = tmp_path / "crlf.txt"
    lf.write_bytes(b"line one\nline two\n")
    crlf.write_bytes(b"line one\r\nline two\r\n")

    assert hashlib.sha256(lf.read_bytes()).hexdigest() != hashlib.sha256(
        crlf.read_bytes()
    ).hexdigest()
    assert sha256_file(lf) == sha256_file(crlf)


def test_historical_comparison_normalizes_only_documented_path_fields() -> None:
    report = {
        "artifact_hashes": {r"evaluation\controls.json": "a" * 64},
        "pre_registration": {
            "protocol": r"evaluation\protocol.md",
            "manifest": r"evaluation\manifest.json",
            "exposure_inventory": r"evaluation\exposures.json",
        },
        "unrelated_metadata": {"path": r"C:\local\machine-only"},
    }

    normalized = _canonicalize_historical_report(copy.deepcopy(report))

    assert normalized["artifact_hashes"] == {"evaluation/controls.json": "a" * 64}
    assert normalized["pre_registration"]["protocol"] == "evaluation/protocol.md"
    assert normalized["pre_registration"]["manifest"] == "evaluation/manifest.json"
    assert normalized["pre_registration"]["exposure_inventory"] == (
        "evaluation/exposures.json"
    )
    assert normalized["unrelated_metadata"] == report["unrelated_metadata"]
    assert report["artifact_hashes"] == {r"evaluation\controls.json": "a" * 64}


def test_r3e_outputs_are_distinct_from_frozen_r3_reports() -> None:
    assert [path.name for path in HISTORICAL_OUTPUTS] == [
        "false-negative-candidate-r3-v1.json",
        "false-negative-composed-candidate-r3-v1.json",
    ]
    assert [path.name for path in OUTPUTS] == [
        "false-negative-candidate-r3e-v1.json",
        "false-negative-composed-candidate-r3e-v1.json",
    ]
    assert all("\\" not in key for key in _artifact_hashes())


def test_generated_successor_reports_keep_exploratory_gates() -> None:
    for path in OUTPUTS:
        report = json.loads(path.read_text(encoding="utf-8"))
        checks = {row["id"]: row["pass"] for row in report["acceptance_checks"]}
        assert report["portable_report_version"] == "AK-FNR-R3E-V1"
        assert report["verdict"] == "REVIEW_REQUIRED"
        assert checks["pre-registration-committed-before-implementation"] is False
        assert checks["hosted-ci-at-final-head"] is False
