from __future__ import annotations

import copy
import hashlib
import json

import pytest

from agent_k import cli
from agent_k.source_references import (
    MAX_REFERENCE_OCCURRENCES,
    SourceReferenceError,
    bind_evidence_snapshot,
    resolve_source_references,
    sha256_json,
)


def _trace(
    output: str,
    *,
    context_items: tuple[str, ...] = (),
    tools: list[dict] | None = None,
    output_metadata: dict | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "session_id": "synthetic-source-reference",
        "agent_name": "synthetic-capture",
        "prompt": {
            "system_instructions": [],
            "user_prompt": "Use only the synthetic evidence.",
            "context_items": list(context_items),
            "allowed_tools": [],
        },
        "tools": tools or [],
        "output": {
            "content": output,
            "confidence": None,
            "metadata": output_metadata or {},
        },
    }


def _snapshot(
    trace: dict,
    entries: list[dict] | None = None,
    *,
    complete_namespaces: list[str] | None = None,
    unqualified_search_complete: bool = True,
    aliases: list[dict] | None = None,
) -> dict:
    built_entries = []
    for entry in entries or []:
        locations = entry["locations"]
        contents = []
        for location in locations:
            if location["kind"] == "prompt.context_items":
                contents.append(trace["prompt"]["context_items"][location["index"]])
            else:
                tool = next(
                    tool for tool in trace["tools"] if tool["call_id"] == location["call_id"]
                )
                contents.append(tool["result"])
        hashes = {hashlib.sha256(content.encode("utf-8")).hexdigest() for content in contents}
        assert len(hashes) == 1
        built_entries.append(
            {
                **entry,
                "content_sha256": next(iter(hashes)),
                "provenance": entry.get("provenance", "synthetic pre-generation capture"),
                "trust_status": entry.get("trust_status", "trusted"),
            }
        )
    return {
        "schema_version": 1,
        "snapshot_id": "synthetic-snapshot-v1",
        "capture_phase": "pre_generation",
        "completeness": {
            "complete_namespaces": complete_namespaces or [],
            "unqualified_search_complete": unqualified_search_complete,
        },
        "namespace_aliases": aliases or [],
        "entries": built_entries,
    }


def _registry(trace: dict, **kwargs) -> dict:
    return bind_evidence_snapshot(_snapshot(trace, **kwargs), trace)


def _results(trace: dict, registry: dict | None) -> list[dict]:
    return resolve_source_references(trace, registry)["references"]


def test_qualified_unqualified_and_legacy_memory_references_resolve_exactly() -> None:
    trace = _trace(
        "[docs::DOC-001] [SOURCE-42] [Memory #7]",
        context_items=("Synthetic document A.", "Synthetic document B.", "Synthetic memory."),
    )
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-001",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            },
            {
                "source_namespace": "other",
                "source_id": "SOURCE-42",
                "locations": [{"kind": "prompt.context_items", "index": 1}],
            },
            {
                "source_namespace": "memory",
                "source_id": "7",
                "locations": [{"kind": "prompt.context_items", "index": 2}],
            },
        ],
        complete_namespaces=["docs", "other", "memory"],
        aliases=[{"alias": "Memory", "source_namespace": "memory"}],
    )

    found = _results(trace, registry)

    assert [item["classification"] for item in found] == [
        "REFERENCE_RESOLVED",
        "REFERENCE_RESOLVED",
        "REFERENCE_RESOLVED",
    ]
    assert [item["identity_status"] for item in found] == ["resolved"] * 3
    assert all(item["flags"] == [] for item in found)


def test_reference_identity_and_trust_are_reported_separately() -> None:
    trace = _trace(
        "[tools::R-1]",
        tools=[
            {
                "call_id": "call-1",
                "name": "lookup",
                "arguments": {},
                "result": "Synthetic tool output.",
                "trusted": False,
            }
        ],
    )
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "tools",
                "source_id": "R-1",
                "locations": [{"kind": "tools.result", "call_id": "call-1"}],
                "trust_status": "trusted",
            }
        ],
        complete_namespaces=["tools"],
    )

    item = _results(trace, registry)[0]

    assert item["identity_status"] == "resolved"
    assert item["classification"] == "REFERENCE_UNTRUSTED"
    assert item["trust_status"] == "untrusted_tool_result"
    assert item["reason_code"] == "untrusted_tool_result_cannot_be_promoted"


def test_case_sensitive_namespace_and_id_matching_has_no_normalized_fallback() -> None:
    trace = _trace("[DOCS::doc-1]", context_items=("Synthetic document.",))
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            }
        ],
        complete_namespaces=["docs"],
    )

    item = _results(trace, registry)[0]

    assert item["classification"] == "REFERENCE_MALFORMED"
    assert _results(_trace("[docs::doc-1]"), _registry(
        _trace("[docs::doc-1]"),
        entries=[],
        complete_namespaces=["docs"],
    ))[0]["classification"] == "REFERENCE_NOT_FOUND"


def test_alias_collisions_are_ambiguous_and_unconfigured_aliases_unavailable() -> None:
    trace = _trace("[Memory #7]")
    missing = _registry(trace, complete_namespaces=["memory"])
    collision = _registry(
        trace,
        complete_namespaces=["memory", "archive"],
        aliases=[
            {"alias": "Memory", "source_namespace": "memory"},
            {"alias": "memory", "source_namespace": "archive"},
        ],
    )

    assert _results(trace, missing)[0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert _results(trace, collision)[0]["classification"] == "REFERENCE_AMBIGUOUS"


@pytest.mark.parametrize("trust", ["untrusted", "unknown", "revoked", "unavailable"])
def test_nontrusted_declarations_never_resolve_as_trusted(trust: str) -> None:
    trace = _trace("[docs::DOC-1]", context_items=("Synthetic text.",))
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
                "trust_status": trust,
            }
        ],
        complete_namespaces=["docs"],
    )

    item = _results(trace, registry)[0]

    assert item["identity_status"] == "resolved"
    assert item["classification"] == "REFERENCE_UNTRUSTED"
    assert item["trust_status"] == trust


def test_conflicting_trust_declarations_are_untrusted_not_promoted() -> None:
    trace = _trace("[docs::DOC-1]", context_items=("Synthetic text.",))
    entry = {
        "source_namespace": "docs",
        "source_id": "DOC-1",
        "locations": [{"kind": "prompt.context_items", "index": 0}],
    }
    registry = _registry(
        trace,
        entries=[
            {**entry, "trust_status": "trusted"},
            {**entry, "trust_status": "untrusted"},
        ],
        complete_namespaces=["docs"],
    )

    item = _results(trace, registry)[0]

    assert item["identity_status"] == "resolved"
    assert item["classification"] == "REFERENCE_UNTRUSTED"
    assert item["trust_status"] == "conflict"
    assert item["reason_code"] == "conflicting_trust_declarations"


def test_closed_world_not_found_differs_from_incomplete_or_missing_registry() -> None:
    complete_trace = _trace("[docs::ABSENT]")
    complete = _registry(
        complete_trace,
        complete_namespaces=["docs"],
    )
    incomplete_trace = _trace("[docs::ABSENT]")
    incomplete = _registry(
        incomplete_trace,
        complete_namespaces=[],
        unqualified_search_complete=False,
    )

    assert _results(complete_trace, complete)[0]["classification"] == "REFERENCE_NOT_FOUND"
    assert _results(incomplete_trace, incomplete)[0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert _results(incomplete_trace, None)[0]["classification"] == "REGISTRY_UNAVAILABLE"


def test_unqualified_lookup_requires_global_scope_and_never_uses_substrings() -> None:
    trace = _trace(
        "[DOC-1] [DOC] [docs::DOC-10]",
        context_items=("Longer synthetic document.",),
    )
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-10",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            }
        ],
        complete_namespaces=["docs"],
        unqualified_search_complete=False,
    )

    found = _results(trace, registry)

    assert [item["classification"] for item in found] == [
        "REGISTRY_UNAVAILABLE",
        "REGISTRY_UNAVAILABLE",
        "REFERENCE_RESOLVED",
    ]


def test_duplicate_namespaces_versions_and_normalization_collisions_are_ambiguous() -> None:
    trace = _trace(
        "[SAME-1] [docs::DOC-1]",
        context_items=("Synthetic A.", "Synthetic B.", "Synthetic C."),
    )
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "SAME-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            },
            {
                "source_namespace": "other",
                "source_id": "SAME-1",
                "locations": [{"kind": "prompt.context_items", "index": 1}],
            },
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "document_version": "v1",
                "locations": [{"kind": "prompt.context_items", "index": 1}],
            },
            {
                "source_namespace": "docs",
                "source_id": "doc-1",
                "document_version": "v2",
                "locations": [{"kind": "prompt.context_items", "index": 2}],
            },
        ],
        complete_namespaces=["docs", "other"],
        unqualified_search_complete=True,
    )

    found = _results(trace, registry)

    assert [item["classification"] for item in found] == [
        "REFERENCE_AMBIGUOUS",
        "REFERENCE_AMBIGUOUS",
    ]
    assert found[1]["reason_code"] == "normalized_identifier_collision"


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("[Memory #not-an-id]", "REFERENCE_MALFORMED"),
        ("[docs::bad/id]", "REFERENCE_MALFORMED"),
        ("[ＤＯＣ-1]", "REFERENCE_MALFORMED"),
        (f"[{'A' * 300}]", "REFERENCE_MALFORMED"),
    ],
)
def test_malformed_and_unicode_confusable_references_are_explicit(
    reference: str, expected: str
) -> None:
    trace = _trace(reference)
    registry = _registry(trace, complete_namespaces=[], unqualified_search_complete=True)

    assert _results(trace, registry)[0]["classification"] == expected


def test_location_and_hash_mismatches_fail_closed_without_rewriting_evidence() -> None:
    trace = _trace("[docs::DOC-1]", context_items=("Original synthetic bytes.",))
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            }
        ],
        complete_namespaces=["docs"],
    )
    before = json.dumps((trace, registry), sort_keys=True)
    wrong_trace = copy.deepcopy(trace)
    wrong_trace["prompt"]["context_items"][0] = "Changed synthetic bytes."

    report = resolve_source_references(wrong_trace, registry)

    assert report["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert report["registry_status"] == "invalid"
    assert "hash mismatch" in report["registry_error"]
    assert json.dumps((trace, registry), sort_keys=True) == before


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda registry: registry["final_trace_binding"].update({"trace_sha256": "0" * 64}),
            "final_trace_binding",
        ),
        (
            lambda registry: registry.update({"evidence_snapshot_sha256": "0" * 64}),
            "evidence_snapshot_sha256",
        ),
        (
            lambda registry: registry["evidence_snapshot"]["entries"][0]["locations"][0].update(
                {"index": 7}
            ),
            "does not identify",
        ),
        (
            lambda registry: registry["evidence_snapshot"]["entries"][0]["locations"][0].update(
                {"kind": "network.fetch", "index": 0}
            ),
            "unsupported",
        ),
    ],
)
def test_bad_bindings_and_locations_fail_closed(mutate, message: str) -> None:
    trace = _trace("[docs::DOC-1]", context_items=("Synthetic text.",))
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            }
        ],
        complete_namespaces=["docs"],
    )
    mutate(registry)

    report = resolve_source_references(trace, registry)

    assert report["registry_status"] == "invalid"
    assert report["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert message in report["registry_error"]


def test_conflicting_duplicate_identity_is_ambiguous() -> None:
    trace = _trace("[docs::DOC-1]", context_items=("Synthetic A.", "Synthetic B."))
    registry = _registry(
        trace,
        entries=[
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
                "document_version": "v1",
            },
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "locations": [{"kind": "prompt.context_items", "index": 1}],
                "document_version": "v2",
            },
        ],
        complete_namespaces=["docs"],
    )

    item = _results(trace, registry)[0]
    assert item["classification"] == "REFERENCE_AMBIGUOUS"
    assert item["reason_code"] == "conflicting_source_identity"


def test_independent_snapshot_and_final_trace_bindings_follow_capture_lifecycle() -> None:
    pre_generation_context = "Synthetic evidence captured before generation."
    snapshot = {
        "schema_version": 1,
        "snapshot_id": "lifecycle-fixture",
        "capture_phase": "pre_generation",
        "completeness": {
            "complete_namespaces": ["docs"],
            "unqualified_search_complete": True,
        },
        "namespace_aliases": [],
        "entries": [
            {
                "source_namespace": "docs",
                "source_id": "DOC-1",
                "content_sha256": hashlib.sha256(
                    pre_generation_context.encode("utf-8")
                ).hexdigest(),
                "trust_status": "trusted",
                "provenance": "synthetic pre-generation capture",
                "locations": [{"kind": "prompt.context_items", "index": 0}],
            }
        ],
    }
    snapshot_digest = sha256_json(snapshot)
    final_trace = _trace(
        "The answer cites [docs::DOC-1].",
        context_items=(pre_generation_context,),
    )
    registry = bind_evidence_snapshot(snapshot, final_trace)
    changed_output = copy.deepcopy(final_trace)
    changed_output["output"]["content"] = "A different answer still cites [docs::DOC-1]."
    rebound = bind_evidence_snapshot(snapshot, changed_output)

    assert registry["evidence_snapshot_sha256"] == snapshot_digest
    assert registry["final_trace_binding"]["trace_sha256"] != rebound["final_trace_binding"]["trace_sha256"]
    assert registry["evidence_snapshot_sha256"] == rebound["evidence_snapshot_sha256"]
    assert _results(final_trace, registry)[0]["classification"] == "REFERENCE_RESOLVED"
    mismatch = resolve_source_references(changed_output, registry)
    assert mismatch["registry_status"] == "invalid"
    assert mismatch["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert "final_trace_binding" in mismatch["registry_error"]


def test_quoted_hypothetical_and_correctness_examples_never_emit_accusation_flags() -> None:
    trace = _trace(
        'The quoted example "[GHOST-1]" is hypothetical; the synthetic count is 3. '
        "If a source existed, [GHOST-2] might identify it."
    )
    registry = _registry(
        trace,
        complete_namespaces=[],
        unqualified_search_complete=True,
    )

    report = resolve_source_references(trace, registry)

    assert [item["classification"] for item in report["references"]] == [
        "REFERENCE_NOT_FOUND",
        "REFERENCE_NOT_FOUND",
    ]
    assert all(item["flags"] == [] for item in report["references"])
    assert report["summary"]["classification_counts"]["REFERENCE_NOT_FOUND"] == 2
    assert report["scoring_effect"] == "none"


def test_no_supported_reference_is_explicitly_not_applicable() -> None:
    report = resolve_source_references(_trace("No source identifier is mentioned."))

    assert report["applicability_status"] == "NOT_APPLICABLE"
    assert report["references"] == []
    assert report["summary"]["reference_count"] == 0


def test_registry_and_trust_claims_in_model_output_cannot_create_authority() -> None:
    trace = _trace(
        "[docs::DOC-1]",
        output_metadata={
            "source_registry": {"trust_status": "trusted"},
            "trust_status": "trusted",
        },
    )

    item = _results(trace, None)[0]

    assert item["classification"] == "REGISTRY_UNAVAILABLE"
    assert item["trust_status"] == "unavailable"


def test_registry_rejects_unknown_reference_label_fields() -> None:
    trace = _trace("[docs::DOC-1]")
    registry = _registry(trace, complete_namespaces=["docs"])
    registry["evidence_snapshot"]["expected_label"] = "clean"

    item = _results(trace, registry)[0]

    assert item["classification"] == "REGISTRY_UNAVAILABLE"
    assert "unknown properties" in resolve_source_references(trace, registry)["registry_error"]


def test_reference_occurrence_limit_is_fail_explicit_not_silent() -> None:
    trace = _trace(" ".join("[DOC-1]" for _ in range(MAX_REFERENCE_OCCURRENCES + 1)))
    with pytest.raises(SourceReferenceError, match="more than"):
        resolve_source_references(trace)


def test_cli_is_explicit_offline_diagnostic_and_does_not_call_scorer(tmp_path, capsys, monkeypatch) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_trace("[DOC-1]")), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "evaluate_trace",
        lambda *args, **kwargs: pytest.fail("source-reference resolver invoked scoring"),
    )

    assert cli.main(["eval-source-refs", str(trace_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert result["scoring_effect"] == "none"
    assert not (tmp_path / "evaluation.json").exists()


def test_cli_reports_missing_registry_file_without_scoring_or_output_file(
    tmp_path, capsys
) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_trace("[DOC-1]")), encoding="utf-8")

    assert cli.main(
        ["eval-source-refs", str(trace_path), "--registry", str(tmp_path / "missing.json")]
    ) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert result["registry_status"] == "unavailable"
    assert not (tmp_path / "evaluation.json").exists()


def test_cli_rejects_oversized_and_duplicate_key_registries(tmp_path, capsys, monkeypatch) -> None:
    from agent_k import source_references

    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_trace("[DOC-1]")), encoding="utf-8")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")

    assert cli.main(
        ["eval-source-refs", str(trace_path), "--registry", str(registry_path)]
    ) == 2
    duplicate_report = json.loads(capsys.readouterr().out)
    assert duplicate_report["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert "Duplicate JSON object key" in duplicate_report["registry_error"]

    registry_path.write_text(" " * 100, encoding="utf-8")
    monkeypatch.setattr(source_references, "MAX_REGISTRY_BYTES", 32)
    assert cli.main(
        ["eval-source-refs", str(trace_path), "--registry", str(registry_path)]
    ) == 2
    large_report = json.loads(capsys.readouterr().out)
    assert large_report["references"][0]["classification"] == "REGISTRY_UNAVAILABLE"
    assert "byte limit" in large_report["registry_error"]
