"""Generate or verify immutable Tier A and Tier B dataset manifests."""

from __future__ import annotations

import argparse
import sys

from evaluation.governance import (
    REPOSITORY_ROOT,
    TIER_A_MANIFEST,
    TIER_B_MANIFEST,
    EXPOSURE_INVENTORY,
    build_known_exposure_inventory,
    build_tier_a_manifest,
    build_tier_b_manifest,
    pinned_repository_manifests,
    render_manifest,
    validate_manifest,
    validate_tier_separation,
)


def _check_or_write(path: Path, expected: dict, *, write: bool) -> None:
    rendered = render_manifest(expected)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPOSITORY_ROOT).as_posix()}")
        return
    if not path.is_file() or path.read_text(encoding="utf-8") != rendered:
        raise ValueError(
            f"{path.relative_to(REPOSITORY_ROOT).as_posix()} is stale; "
            "review fixture changes and regenerate with --write."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    write = args.write
    try:
        expected_a = build_tier_a_manifest()
        expected_b = build_tier_b_manifest()
        expected_exposures = build_known_exposure_inventory()
        _check_or_write(REPOSITORY_ROOT / TIER_A_MANIFEST, expected_a, write=write)
        _check_or_write(REPOSITORY_ROOT / TIER_B_MANIFEST, expected_b, write=write)
        _check_or_write(REPOSITORY_ROOT / EXPOSURE_INVENTORY, expected_exposures, write=write)
        manifests = pinned_repository_manifests()
        tier_a = validate_manifest(manifests[0])
        tier_b = validate_manifest(manifests[1])
        validate_tier_separation([tier_a, tier_b])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Dataset manifest validation failed: {exc}", file=sys.stderr)
        return 2
    if not write:
        print(
            f"Dataset manifests valid: Tier A={tier_a['case_count']}, "
            f"Tier B={tier_b['case_count']}; no detectable A/B duplicates."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
