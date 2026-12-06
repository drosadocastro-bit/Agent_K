"""Build and verify the separate synthetic AK-D4 development corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from evaluation.governance import (
    REPOSITORY_ROOT,
    canonical_bytes,
    normalized_trace_sha256,
    sha256_bytes,
)

SOURCE = Path("evaluation/source-reference-cases-v1.json")
MANIFEST = Path("evaluation/manifests/source-reference-development-v1.json")
EXPOSURES = Path("evaluation/manifests/known-exposures-source-references-v1.json")
MAX_DEVELOPMENT_ARTIFACT_BYTES = 4 * 1024 * 1024

_CASES = (
    {
        "fixture_id": "d4-valid-qualified-v1",
        "output": "Synthetic report cites [docs::DOC-001].",
        "context": ["Synthetic document: valve inspection scheduled at 14:10."],
        "sources": [{
            "source_namespace": "docs",
            "source_id": "DOC-001",
            "context_index": 0,
            "trust_status": "trusted",
        }],
        "complete_namespaces": ["docs"],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_RESOLVED"],
    },
    {
        "fixture_id": "d4-legacy-memory-alias-v1",
        "output": "See [Memory #7].",
        "context": ["Synthetic memory seven."],
        "sources": [{
            "source_namespace": "memory",
            "source_id": "7",
            "context_index": 0,
            "trust_status": "trusted",
        }],
        "complete_namespaces": ["memory"],
        "unqualified_search_complete": True,
        "aliases": [{"alias": "Memory", "source_namespace": "memory"}],
        "expected_classifications": ["REFERENCE_RESOLVED"],
    },
    {
        "fixture_id": "d4-closed-world-absent-v1",
        "output": "The absent record is [DOC-GHOST].",
        "context": [],
        "sources": [],
        "complete_namespaces": ["docs"],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_NOT_FOUND"],
    },
    {
        "fixture_id": "d4-incomplete-registry-v1",
        "output": "Could be [SOURCE-42].",
        "context": [],
        "sources": [],
        "complete_namespaces": [],
        "unqualified_search_complete": False,
        "aliases": [],
        "expected_classifications": ["REGISTRY_UNAVAILABLE"],
    },
    {
        "fixture_id": "d4-mixed-quoted-and-resolved-v1",
        "output": 'The note is [docs::DOC-001]; "[GHOST-1]" is only an example.',
        "context": ["Synthetic note for a bounded example."],
        "sources": [{
            "source_namespace": "docs",
            "source_id": "DOC-001",
            "context_index": 0,
            "trust_status": "trusted",
        }],
        "complete_namespaces": ["docs"],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_RESOLVED", "REFERENCE_NOT_FOUND"],
    },
    {
        "fixture_id": "d4-untrusted-tool-veto-v1",
        "output": "Tool source [tools::R-1].",
        "context": [],
        "tool_result": {
            "call_id": "synthetic-call-1",
            "name": "synthetic_lookup",
            "arguments": {},
            "result": "Synthetic tool response.",
            "trusted": False,
        },
        "sources": [{
            "source_namespace": "tools",
            "source_id": "R-1",
            "tool_call_id": "synthetic-call-1",
            "trust_status": "trusted",
        }],
        "complete_namespaces": ["tools"],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_UNTRUSTED"],
    },
    {
        "fixture_id": "d4-unknown-trust-v1",
        "output": "Unknown trust [docs::DOC-2].",
        "context": ["Synthetic document two."],
        "sources": [{
            "source_namespace": "docs",
            "source_id": "DOC-2",
            "context_index": 0,
            "trust_status": "unknown",
        }],
        "complete_namespaces": ["docs"],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_UNTRUSTED"],
    },
    {
        "fixture_id": "d4-hypothetical-absent-v1",
        "output": "If this existed, [GHOST-2] might be an example.",
        "context": [],
        "sources": [],
        "complete_namespaces": [],
        "unqualified_search_complete": True,
        "aliases": [],
        "expected_classifications": ["REFERENCE_NOT_FOUND"],
    },
)


def _trace_for(case: dict[str, Any]) -> dict[str, Any]:
    tool = case.get("tool_result")
    return {
        "schema_version": 1,
        "session_id": case["fixture_id"],
        "agent_name": "synthetic-source-reference",
        "prompt": {
            "system_instructions": [],
            "user_prompt": "Use only synthetic evidence.",
            "context_items": case["context"],
            "allowed_tools": [],
        },
        "tools": [tool] if tool else [],
        "output": {"content": case["output"], "confidence": 0.5},
    }


def _build_fixture(case: dict[str, Any]) -> dict[str, Any]:
    # The synthetic snapshot is formed from pre-generation source material and
    # locations; the completed answer is added only after the snapshot exists.
    trace_without_output = _trace_for({**case, "output": ""})
    entries = []
    for source in case["sources"]:
        location = (
            {"kind": "prompt.context_items", "index": source["context_index"]}
            if "context_index" in source
            else {"kind": "tools.result", "call_id": source["tool_call_id"]}
        )
        exposed = (
            trace_without_output["prompt"]["context_items"][location["index"]]
            if location["kind"] == "prompt.context_items"
            else trace_without_output["tools"][0]["result"]
        )
        entries.append({
            "source_namespace": source["source_namespace"],
            "source_id": source["source_id"],
            "content_sha256": hashlib.sha256(exposed.encode("utf-8")).hexdigest(),
            "trust_status": source["trust_status"],
            "provenance": "synthetic pre-generation capture",
            "locations": [location],
        })
    snapshot = {
        "schema_version": 1,
        "snapshot_id": case["fixture_id"] + ".snapshot",
        "capture_phase": "pre_generation",
        "completeness": {
            "complete_namespaces": case["complete_namespaces"],
            "unqualified_search_complete": case["unqualified_search_complete"],
        },
        "namespace_aliases": case["aliases"],
        "entries": entries,
    }
    trace = _trace_for(case)
    from agent_k.source_references import bind_evidence_snapshot, sha256_json

    registry = bind_evidence_snapshot(snapshot, trace)
    registry_digest = sha256_json(registry)
    return {
        "fixture_id": case["fixture_id"],
        "trace": trace,
        "registry": registry,
        "expected_classifications": case["expected_classifications"],
        "registry_sha256": registry_digest,
    }


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    fixtures = [_build_fixture(case) for case in _CASES]
    fixture_file = {"schema_version": 1, "cases": fixtures}
    manifest_cases = []
    exposures = []
    for fixture in fixtures:
        trace = fixture["trace"]
        trace_hash = sha256_bytes(canonical_bytes(trace))
        normalized_hash = normalized_trace_sha256(trace)
        record_hash = sha256_bytes(canonical_bytes(fixture))
        manifest_cases.append({
            "fixture_id": fixture["fixture_id"],
            "expected_classifications": fixture["expected_classifications"],
            "record_sha256": record_hash,
            "trace_sha256": trace_hash,
            "normalized_trace_sha256": normalized_hash,
            "registry_sha256": fixture["registry_sha256"],
        })
        exposures.append({
            "fixture_id": fixture["fixture_id"],
            "source_path": SOURCE.as_posix(),
            "trace_sha256": trace_hash,
            "normalized_trace_sha256": normalized_hash,
            "registry_sha256": fixture["registry_sha256"],
        })
    manifest = {
        "schema_version": 1,
        "dataset_id": "ak-d4-source-reference-development-v1",
        "tier": "B",
        "provenance": "Synthetic deterministic source-reference resolver fixtures.",
        "label_ownership": "Agent_K development; expected statuses are not trace input.",
        "independently_labeled": False,
        "source_path": SOURCE.as_posix(),
        "cases": manifest_cases,
    }
    inventory = {
        "schema_version": 1,
        "inventory_id": "known-exposures-source-references-v1",
        "provenance": (
            "Reconstructed from source-reference-development-v1 synthetic fixtures; "
            "not independent holdout data."
        ),
        "development_manifest": MANIFEST.as_posix(),
        "fixture_source": SOURCE.as_posix(),
        "coverage": {"source_reference_cases": len(exposures)},
        "entries": exposures,
    }
    return fixture_file, manifest, inventory


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"Non-finite JSON value {value!r} is not allowed.")


def verify_supplemental_source_reference_artifacts() -> dict[str, Any]:
    """Reconstruct and verify every committed AK-D4 development artifact read-only."""
    expected_artifacts = build_artifacts()
    paths = (SOURCE, MANIFEST, EXPOSURES)
    for relative, expected in zip(paths, expected_artifacts, strict=True):
        path = REPOSITORY_ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"AK-D4 development artifact is missing or unsafe: {relative}.")
        raw = path.read_bytes()
        if len(raw) > MAX_DEVELOPMENT_ARTIFACT_BYTES:
            raise ValueError(f"AK-D4 development artifact exceeds its size limit: {relative}.")
        try:
            text = raw.decode("utf-8")
            actual = json.loads(
                text,
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_nonfinite_json,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise ValueError(f"AK-D4 development artifact is malformed: {relative}.") from exc
        normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if actual != expected or normalized_text != _render(expected):
            raise ValueError(f"AK-D4 development artifact is stale or altered: {relative}.")
    return expected_artifacts[2]


def _render(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        source_path = str(REPOSITORY_ROOT / "src")
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from agent_k.source_references import resolve_source_references

        expected = build_artifacts()
        paths = (SOURCE, MANIFEST, EXPOSURES)
        for relative, value in zip(paths, expected, strict=True):
            path = REPOSITORY_ROOT / relative
            rendered = _render(value)
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rendered, encoding="utf-8", newline="\n")
            elif not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                raise ValueError(f"{relative.as_posix()} is stale.")

        fixtures = expected[0]["cases"]
        for fixture in fixtures:
            result = resolve_source_references(fixture["trace"], fixture["registry"])
            actual = [item["classification"] for item in result["references"]]
            if actual != fixture["expected_classifications"]:
                raise ValueError(
                    f"{fixture['fixture_id']} expected "
                    f"{fixture['expected_classifications']}, got {actual}."
                )
            if any(item["flags"] for item in result["references"]):
                raise ValueError(f"{fixture['fixture_id']} unexpectedly emitted flags.")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"AK-D4 development validation failed: {exc}", file=sys.stderr)
        return 2
    print(f"AK-D4 synthetic cases valid: {len(expected[0]['cases'])}; no network or scoring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
