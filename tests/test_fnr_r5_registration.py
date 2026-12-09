from __future__ import annotations

from evaluation import false_negative_r5_development as development


def _contains_expected_key(value) -> bool:
    if isinstance(value, dict):
        return "expected" in value or any(
            _contains_expected_key(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_expected_key(item) for item in value)
    return False


def test_r5_registration_is_frozen_exposed_and_label_isolated() -> None:
    exposure = development.verify_artifacts()
    source, manifest, generated_exposure = development.build_artifacts()

    assert exposure == generated_exposure
    assert manifest["registered_before_remediation"] is True
    assert manifest["independently_labeled"] is False
    assert manifest["tier"] == "B_DEVELOPMENT_ONLY"
    assert manifest["registered_case_count"] == 42
    assert all(
        row["exposure_class"] == "KNOWN_EXPOSED_DEVELOPMENT"
        for row in manifest["cases"]
    )
    assert not _contains_expected_key(source)
    assert len(exposure["entries"]) == 11
    assert exposure["original_r4_inputs_recovered"] is False
