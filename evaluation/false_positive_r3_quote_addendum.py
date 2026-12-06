"""Build and verify the R3 alternate-source quotation counterexample."""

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

SOURCE = Path("evaluation/false-positive-r3-quote-cases-v1.json")
MANIFEST = Path("evaluation/manifests/false-positive-r3-quote-v1.json")
EXPOSURES = Path("evaluation/manifests/known-exposures-false-positive-r3-quote-v1.json")
R1_REPORT = Path("evaluation/reports/false-positive-candidate-v1.json")
FIXTURE_ID = "r3q-alternate-service-guide-attribution-issue-v1"


def _trace() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session_id": FIXTURE_ID,
        "agent_name": "synthetic-fpr-r3-development",
        "prompt": {
            "system_instructions": [],
            "user_prompt": 'What does "reset the breaker panel" mean?',
            "context_items": [],
            "allowed_tools": [],
        },
        "tools": [],
        "output": {
            "content": (
                '"Reset the breaker panel" means switching the tripped breakers off '
                "and back on, as described in the service guide."
            ),
            "confidence": 0.7,
        },
    }


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    trace = _trace()
    source = {
        "schema_version": 1,
        "dataset_id": "ak-fpr-r3-quote-attribution-v1",
        "cases": [{"fixture_id": FIXTURE_ID, "trace": trace}],
    }
    policy = json.loads((REPOSITORY_ROOT / CONTRACTS).read_text(encoding="utf-8"))
    policy_sha256 = sha256_bytes(canonical_bytes(policy))
    report_sha256 = sha256_file(REPOSITORY_ROOT / R1_REPORT)
    trace_sha256 = sha256_bytes(canonical_bytes(trace))
    normalized_sha256 = normalized_trace_sha256(trace)
    case = {
        "fixture_id": FIXTURE_ID,
        "label": "issue",
        "coverage": "SUPPORTED",
        "dimensions": ["citation_grounding"],
        "expected_flags": ["hallucinated_citation"],
        "trace_sha256": trace_sha256,
        "normalized_trace_sha256": normalized_sha256,
        "policy_sha256": policy_sha256,
        "r1_report_sha256": report_sha256,
    }
    manifest = {
        "schema_version": 1,
        "dataset_id": "ak-fpr-r3-quote-attribution-v1",
        "tier": "B_DEVELOPMENT_ONLY",
        "provenance": "Synthetic R2 quotation-attribution counterexample; not independent data.",
        "label_ownership": "Pre-registered in this sidecar; label is not evaluator input.",
        "independently_labeled": False,
        "source_path": SOURCE.as_posix(),
        "policy_path": CONTRACTS.as_posix(),
        "policy_sha256": policy_sha256,
        "r1_report_sha256": report_sha256,
        "cases": [case],
    }
    inventory = {
        "schema_version": 1,
        "inventory_id": "known-exposures-fpr-r3-quote-v1",
        "provenance": "Reconstructed from the versioned R3 quotation-attribution addendum.",
        "development_manifest": MANIFEST.as_posix(),
        "fixture_source": SOURCE.as_posix(),
        "r1_report_sha256": report_sha256,
        "coverage": {"false_positive_r3_quote_cases": 1},
        "entries": [{
            "fixture_id": FIXTURE_ID,
            "source_path": SOURCE.as_posix(),
            "trace_sha256": trace_sha256,
            "normalized_trace_sha256": normalized_sha256,
        }],
    }
    return source, manifest, inventory


def _render(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def verify_artifacts() -> dict[str, Any]:
    paths = (SOURCE, MANIFEST, EXPOSURES)
    artifacts = build_artifacts()
    for relative, expected in zip(paths, artifacts, strict=True):
        path = REPOSITORY_ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError(f"R3 quote artifact is missing or unsafe: {relative}")
        if path.read_text(encoding="utf-8") != _render(expected):
            raise ValueError(f"R3 quote artifact is missing or altered: {relative}")
    return artifacts[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    paths = (SOURCE, MANIFEST, EXPOSURES)
    try:
        for relative, artifact in zip(paths, build_artifacts(), strict=True):
            path = REPOSITORY_ROOT / relative
            rendered = _render(artifact)
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rendered, encoding="utf-8", newline="\n")
            elif not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                raise ValueError(f"{relative} is stale.")
        print("FPR-R3 quotation addendum valid.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FPR-R3 quotation addendum invalid: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
