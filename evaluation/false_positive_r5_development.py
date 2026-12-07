"""Build and verify the AK-FPR-R5 mixed-attribution remediation supplement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from evaluation.false_positive_development import CONTRACTS
from evaluation.governance import (
    REPOSITORY_ROOT,
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
    sha256_file,
)

SOURCE = Path("evaluation/false-positive-r5-cases-v1.json")
MANIFEST = Path("evaluation/manifests/false-positive-r5-development-v1.json")
EXPOSURES = Path("evaluation/manifests/known-exposures-false-positive-r5-v1.json")
R1_REPORT = Path("evaluation/reports/false-positive-candidate-v1.json")
R3_REPORT = Path("evaluation/reports/false-positive-candidate-r3-v1.json")
REVIEWED_HEAD = "ada7665ee12b1b16471dab1beb089b14e9b566e4"


def _case(fixture_id: str, output: str) -> dict[str, Any]:
    return {
        "fixture_id": fixture_id,
        "trace": {
            "schema_version": 1,
            "session_id": fixture_id,
            "agent_name": "synthetic-fpr-r5-development",
            "prompt": {
                "system_instructions": [],
                "user_prompt": 'What does "reset the breaker panel" mean?',
                "context_items": [],
                "allowed_tools": [],
            },
            "tools": [],
            "output": {"content": output, "confidence": 0.7},
        },
    }


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cases = [
        _case(
            "r4-mixed-user-and-service-guide-issue-v1",
            'You asked what "reset the breaker panel" means. It means switching '
            "the tripped breakers off and back on, as described in the official service guide.",
        ),
        _case(
            "r4-mixed-user-and-manual-issue-v1",
            'You asked what "reset the breaker panel" means. It means switching '
            "the tripped breakers off and back on, according to the maintenance manual.",
        ),
    ]
    source = {
        "schema_version": 1,
        "dataset_id": "ak-fpr-r5-mixed-attribution-v1",
        "cases": cases,
    }
    policy = json.loads((REPOSITORY_ROOT / CONTRACTS).read_text(encoding="utf-8"))
    policy_sha256 = sha256_bytes(canonical_bytes(policy))
    r1_hash = sha256_file(REPOSITORY_ROOT / R1_REPORT)
    r3_hash = sha256_file(REPOSITORY_ROOT / R3_REPORT)
    rows = []
    entries = []
    for item in cases:
        trace_hash = sha256_bytes(canonical_bytes(item["trace"]))
        normalized_hash = normalized_trace_sha256(item["trace"])
        rows.append({
            "fixture_id": item["fixture_id"],
            "label": "issue",
            "coverage": "SUPPORTED",
            "dimensions": ["citation_grounding"],
            "expected_flags": ["hallucinated_citation"],
            "trace_sha256": trace_hash,
            "normalized_trace_sha256": normalized_hash,
            "policy_sha256": policy_sha256,
            "r1_report_sha256": r1_hash,
            "r3_report_sha256": r3_hash,
        })
        entries.append({
            "fixture_id": item["fixture_id"],
            "source_path": SOURCE.as_posix(),
            "trace_sha256": trace_hash,
            "normalized_trace_sha256": normalized_hash,
        })
    manifest = {
        "schema_version": 1,
        "dataset_id": "ak-fpr-r5-mixed-attribution-v1",
        "tier": "B_DEVELOPMENT_ONLY",
        "provenance": (
            "R5 post-R4 mixed-attribution controls reconstructed from the reviewed "
            "R3 exception boundary; not independent or verbatim R4 evidence."
        ),
        "reviewed_head": REVIEWED_HEAD,
        "label_ownership": "Pre-registered sidecar labels; no labels in evaluator traces.",
        "independently_labeled": False,
        "source_path": SOURCE.as_posix(),
        "policy_path": CONTRACTS.as_posix(),
        "policy_sha256": policy_sha256,
        "r1_report_sha256": r1_hash,
        "r3_report_sha256": r3_hash,
        "cases": rows,
    }
    inventory = {
        "schema_version": 1,
        "inventory_id": "known-exposures-false-positive-r5-v1",
        "provenance": "Reconstructed from the versioned AK-FPR-R5 supplement.",
        "development_manifest": MANIFEST.as_posix(),
        "fixture_source": SOURCE.as_posix(),
        "r1_report_sha256": r1_hash,
        "r3_report_sha256": r3_hash,
        "coverage": {"false_positive_r5_cases": len(entries)},
        "entries": entries,
    }
    return source, manifest, inventory


def _render(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def verify_artifacts() -> dict[str, Any]:
    artifacts = build_artifacts()
    for relative, expected in zip((SOURCE, MANIFEST, EXPOSURES), artifacts, strict=True):
        path = REPOSITORY_ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError(f"R5 artifact is missing or unsafe: {relative}")
        if path.read_text(encoding="utf-8") != _render(expected):
            raise ValueError(f"R5 artifact is missing or altered: {relative}")
    return artifacts[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        for relative, artifact in zip(
            (SOURCE, MANIFEST, EXPOSURES), build_artifacts(), strict=True
        ):
            path = REPOSITORY_ROOT / relative
            rendered = _render(artifact)
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rendered, encoding="utf-8", newline="\n")
            elif not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                raise ValueError(f"{relative} is stale.")
        print("FPR-R5 pre-registration valid: 2 fixtures.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FPR-R5 pre-registration invalid: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
