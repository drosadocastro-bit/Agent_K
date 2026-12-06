"""Offline, diagnostic-only resolution of structured source references.

The resolver does not participate in Agent_K scoring. Registry assertions are
untrusted declarations; hashes bind the declared snapshot to trace bytes but
do not authenticate the collector or prove when capture occurred.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from agent_k.openclaw_models import MAX_TRACE_BYTES, trace_from_dict

SOURCE_REGISTRY_SCHEMA_VERSION = 1
SOURCE_REFERENCE_REPORT_SCHEMA_VERSION = 1
MAX_REGISTRY_BYTES = 2 * 1024 * 1024
MAX_REGISTRY_ENTRIES = 10_000
MAX_REFERENCE_OCCURRENCES = 256
MAX_REFERENCE_CHARS = 256

_NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9._-]{0,63}$", re.ASCII)
_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)
_REFERENCE_SCAN_RE = re.compile(r"\[([^\[\]\r\n]*)\]")
_QUALIFIED_RE = re.compile(r"^([a-z][a-z0-9._-]{0,63})::([A-Za-z0-9][A-Za-z0-9._-]{0,127})$", re.ASCII)
_LEGACY_RE = re.compile(r"^([A-Za-z][A-Za-z0-9._-]{0,63})\s+#([0-9]+)$", re.ASCII)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_TRUST_STATES = {"trusted", "untrusted", "unknown", "revoked", "unavailable"}
_SNAPSHOT_FIELDS = {
    "schema_version",
    "snapshot_id",
    "capture_phase",
    "completeness",
    "namespace_aliases",
    "entries",
}
_COMPLETENESS_FIELDS = {
    "complete_namespaces",
    "unqualified_search_complete",
}
_ALIAS_FIELDS = {"alias", "source_namespace"}
_ENTRY_FIELDS = {
    "source_namespace",
    "source_id",
    "content_sha256",
    "trust_status",
    "provenance",
    "locations",
    "source_type",
    "document_version",
    "span_id",
}
_REGISTRY_FIELDS = {
    "schema_version",
    "evidence_snapshot",
    "evidence_snapshot_sha256",
    "final_trace_binding",
}
_TRACE_BINDING_FIELDS = {"trace_sha256"}
_STATUSES = {
    "REFERENCE_RESOLVED",
    "REFERENCE_NOT_FOUND",
    "REFERENCE_AMBIGUOUS",
    "REFERENCE_UNTRUSTED",
    "REFERENCE_MALFORMED",
    "REGISTRY_UNAVAILABLE",
    "NOT_APPLICABLE",
}
_FAILURE_CODES = {
    "none",
    "registry_unavailable",
    "input_error",
    "registry_invalid",
    "binding_mismatch",
    "content_integrity_mismatch",
}


class SourceReferenceError(ValueError):
    """Raised when a trace or resolver input exceeds its supported contract."""


class SourceRegistryError(SourceReferenceError):
    """Raised for a malformed registry contract or source location."""


class RegistryBindingError(SourceRegistryError):
    """Raised when snapshot or final-trace bindings do not match."""


class SourceContentIntegrityError(SourceRegistryError):
    """Raised when an exposed source location does not match its digest."""


def _json_integer(value: Any) -> int | None:
    """Return a Python int for JSON Schema integer values, excluding booleans."""
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def canonical_json_bytes(value: Any) -> bytes:
    """Return the version-1 canonical UTF-8 representation used for binding."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise SourceReferenceError("Input is not finite JSON-compatible data.") from exc


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def canonical_trace(trace_data: dict[str, Any]) -> dict[str, Any]:
    """Validate a v1 trace and return its normalized model representation."""
    try:
        trace = trace_from_dict(trace_data).to_dict()
    except (TypeError, ValueError, RecursionError) as exc:
        raise SourceReferenceError(f"Invalid OpenClaw trace: {exc}") from exc
    if len(canonical_json_bytes(trace)) > MAX_TRACE_BYTES:
        raise SourceReferenceError(f"Trace exceeds the {MAX_TRACE_BYTES}-byte input limit.")
    return trace


def trace_sha256(trace_data: dict[str, Any]) -> str:
    return sha256_json(canonical_trace(trace_data))


def bind_evidence_snapshot(
    evidence_snapshot: dict[str, Any], final_trace: dict[str, Any]
) -> dict[str, Any]:
    """Bind a pre-generation snapshot to a completed trace without rewriting it.

    Callers create and persist the snapshot before generation. This helper only
    computes separate content digests; the digests do not authenticate timing.
    """
    return {
        "schema_version": SOURCE_REGISTRY_SCHEMA_VERSION,
        "evidence_snapshot": evidence_snapshot,
        "evidence_snapshot_sha256": sha256_json(evidence_snapshot),
        "final_trace_binding": {"trace_sha256": trace_sha256(final_trace)},
    }


def _reject_constant(value: str) -> None:
    raise SourceReferenceError(f"Non-standard JSON number {value!r} is not allowed.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SourceReferenceError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def read_json_path(path: str, *, max_bytes: int) -> Any:
    try:
        with open(path, "rb") as source:
            content = source.read(max_bytes + 1)
    except OSError:
        raise
    if len(content) > max_bytes:
        raise SourceReferenceError(f"JSON input exceeds the {max_bytes}-byte limit.")
    try:
        return json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SourceReferenceError(f"Input is not valid UTF-8 JSON: {exc}") from exc


def _require_object(value: Any, path: str, required: set[str], allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SourceReferenceError(f"{path} must be an object.")
    missing = required - set(value)
    unknown = set(value) - allowed
    if missing:
        raise SourceReferenceError(f"{path} is missing properties: {sorted(missing)}.")
    if unknown:
        raise SourceReferenceError(
            f"{path} has unknown properties: {sorted(map(str, unknown))}."
        )
    return value


def _require_nonblank(value: Any, path: str, *, max_length: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise SourceReferenceError(
            f"{path} must be nonblank text no longer than {max_length} characters."
        )
    return value


def _validate_namespace(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _NAMESPACE_RE.fullmatch(value):
        raise SourceReferenceError(f"{path} must be a canonical lowercase ASCII namespace.")
    return value


def _validate_source_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SOURCE_ID_RE.fullmatch(value):
        raise SourceReferenceError(f"{path} must be a bounded ASCII source identifier.")
    return value


def _trace_location_content(
    trace: dict[str, Any], location: dict[str, Any], path: str
) -> tuple[str, bool | None]:
    kind = location.get("kind")
    if kind == "prompt.context_items":
        _require_object(location, path, {"kind", "index"}, {"kind", "index"})
        index = _json_integer(location["index"])
        items = trace["prompt"]["context_items"]
        if index is None or index < 0 or index >= len(items):
            raise SourceReferenceError(f"{path}.index does not identify a context item.")
        return items[index], None
    if kind == "tools.result":
        _require_object(location, path, {"kind", "call_id"}, {"kind", "call_id"})
        call_id = location["call_id"]
        if not isinstance(call_id, str) or not call_id:
            raise SourceReferenceError(f"{path}.call_id must be nonempty text.")
        matches = [tool for tool in trace["tools"] if tool["call_id"] == call_id]
        if len(matches) != 1 or not isinstance(matches[0].get("result"), str):
            raise SourceReferenceError(f"{path} does not identify one string tool result.")
        return matches[0]["result"], matches[0].get("trusted", False)
    raise SourceReferenceError(f"{path}.kind is unsupported.")


def validate_source_registry(
    registry: dict[str, Any], final_trace: dict[str, Any]
) -> tuple[dict[str, Any], dict[int, tuple[bool | None, ...]]]:
    """Validate the strict registry and bind every exposed-text digest to trace data."""
    _require_object(registry, "registry", _REGISTRY_FIELDS, _REGISTRY_FIELDS)
    if _json_integer(registry["schema_version"]) != 1:
        raise SourceReferenceError("registry.schema_version must be integer 1.")

    snapshot = _require_object(
        registry["evidence_snapshot"],
        "evidence_snapshot",
        _SNAPSHOT_FIELDS,
        _SNAPSHOT_FIELDS,
    )
    if _json_integer(snapshot["schema_version"]) != 1:
        raise SourceReferenceError("evidence_snapshot.schema_version must be integer 1.")
    _require_nonblank(snapshot["snapshot_id"], "evidence_snapshot.snapshot_id", max_length=128)
    if snapshot["capture_phase"] != "pre_generation":
        raise SourceReferenceError("evidence_snapshot.capture_phase must be pre_generation.")

    completeness = _require_object(
        snapshot["completeness"],
        "evidence_snapshot.completeness",
        _COMPLETENESS_FIELDS,
        _COMPLETENESS_FIELDS,
    )
    complete_namespaces = completeness["complete_namespaces"]
    if not isinstance(complete_namespaces, list) or len(complete_namespaces) > 1024:
        raise SourceReferenceError("complete_namespaces must be an array.")
    if type(completeness["unqualified_search_complete"]) is not bool:
        raise SourceReferenceError("unqualified_search_complete must be boolean.")
    for index, namespace in enumerate(complete_namespaces):
        _validate_namespace(namespace, f"complete_namespaces[{index}]")
    if len(set(complete_namespaces)) != len(complete_namespaces):
        raise SourceReferenceError("complete_namespaces contains duplicates.")

    aliases = snapshot["namespace_aliases"]
    if not isinstance(aliases, list) or len(aliases) > 128:
        raise SourceReferenceError("namespace_aliases must be a bounded array.")
    for index, alias in enumerate(aliases):
        alias = _require_object(
            alias, f"namespace_aliases[{index}]", _ALIAS_FIELDS, _ALIAS_FIELDS
        )
        _require_nonblank(alias["alias"], f"namespace_aliases[{index}].alias", max_length=64)
        if not alias["alias"].isascii() or not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", alias["alias"]):
            raise SourceReferenceError(f"namespace_aliases[{index}].alias must be ASCII.")
        _validate_namespace(
            alias["source_namespace"], f"namespace_aliases[{index}].source_namespace"
        )

    entries = snapshot["entries"]
    if not isinstance(entries, list) or len(entries) > MAX_REGISTRY_ENTRIES:
        raise SourceReferenceError(f"entries must be an array of at most {MAX_REGISTRY_ENTRIES}.")
    location_trust: dict[int, tuple[bool | None, ...]] = {}
    for index, entry in enumerate(entries):
        path = f"entries[{index}]"
        _require_object(
            entry,
            path,
            {
                "source_namespace",
                "source_id",
                "content_sha256",
                "trust_status",
                "provenance",
                "locations",
            },
            _ENTRY_FIELDS,
        )
        _validate_namespace(entry["source_namespace"], f"{path}.source_namespace")
        _validate_source_id(entry["source_id"], f"{path}.source_id")
        if not isinstance(entry["content_sha256"], str) or not _SHA256_RE.fullmatch(entry["content_sha256"]):
            raise SourceReferenceError(f"{path}.content_sha256 must be lowercase SHA-256.")
        if not isinstance(entry["trust_status"], str) or entry["trust_status"] not in _TRUST_STATES:
            raise SourceReferenceError(f"{path}.trust_status is unsupported.")
        _require_nonblank(entry["provenance"], f"{path}.provenance")
        for optional in ("source_type", "document_version", "span_id"):
            if optional in entry:
                _require_nonblank(entry[optional], f"{path}.{optional}", max_length=256)
        locations = entry["locations"]
        if not isinstance(locations, list) or not locations:
            raise SourceRegistryError(f"{path}.locations must be a nonempty array.")
        if len(locations) > 64:
            raise SourceRegistryError(f"{path}.locations exceeds the 64-location limit.")
        trust_values: list[bool | None] = []
        seen_locations: set[tuple[Any, ...]] = set()
        for location_index, location in enumerate(locations):
            location_path = f"{path}.locations[{location_index}]"
            if not isinstance(location, dict):
                raise SourceReferenceError(f"{location_path} must be an object.")
            content, tool_trusted = _trace_location_content(final_trace, location, location_path)
            if hashlib.sha256(content.encode("utf-8")).hexdigest() != entry["content_sha256"]:
                raise SourceContentIntegrityError(
                    f"{location_path} exposed-content hash mismatch."
                )
            identity = tuple(sorted(location.items()))
            if identity in seen_locations:
                raise SourceReferenceError(f"{location_path} duplicates a source location.")
            seen_locations.add(identity)
            trust_values.append(tool_trusted)
        location_trust[index] = tuple(trust_values)

    expected_snapshot_hash = sha256_json(snapshot)
    if registry["evidence_snapshot_sha256"] != expected_snapshot_hash:
        raise RegistryBindingError("evidence_snapshot_sha256 mismatch.")
    binding = _require_object(
        registry["final_trace_binding"],
        "final_trace_binding",
        _TRACE_BINDING_FIELDS,
        _TRACE_BINDING_FIELDS,
    )
    expected_trace_hash = trace_sha256(final_trace)
    if binding["trace_sha256"] != expected_trace_hash:
        raise RegistryBindingError("final_trace_binding.trace_sha256 mismatch.")

    # Registry IDs are exact-match only. NFKC/case-fold collisions are tracked
    # separately and never used to resolve one identifier to another.
    folded: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for entry in entries:
        key = (entry["source_namespace"], entry["source_id"])
        fold = (
            unicodedata.normalize("NFKC", key[0]).casefold(),
            unicodedata.normalize("NFKC", key[1]).casefold(),
        )
        folded.setdefault(fold, set()).add(key)
    collisions = {fold for fold, keys in folded.items() if len(keys) > 1}

    return {
        "snapshot": snapshot,
        "entries": entries,
        "complete_namespaces": set(complete_namespaces),
        "unqualified_search_complete": completeness["unqualified_search_complete"],
        "normalized_collisions": collisions,
    }, location_trust


def _parse_references(output: str) -> list[dict[str, Any]]:
    if len(output) > 1_000_000:
        raise SourceReferenceError("output.content exceeds the 1,000,000-character parser limit.")
    occurrences: list[dict[str, Any]] = []
    for match in _REFERENCE_SCAN_RE.finditer(output):
        token = match.group(1)
        if not token:
            continue
        parsed: dict[str, Any] | None = None
        malformed: str | None = None
        if token.lower().startswith("memory") and "#" in token:
            legacy = _LEGACY_RE.fullmatch(token)
            if legacy is None:
                malformed = "malformed_legacy_memory_reference"
            else:
                parsed = {
                    "syntax": "legacy_memory",
                    "alias": legacy.group(1),
                    "source_id": legacy.group(2),
                    "source_namespace": None,
                }
        elif "::" in token:
            qualified = _QUALIFIED_RE.fullmatch(token)
            if qualified is None:
                malformed = "malformed_qualified_reference"
            else:
                parsed = {
                    "syntax": "qualified",
                    "source_namespace": qualified.group(1),
                    "source_id": qualified.group(2),
                }
        elif _SOURCE_ID_RE.fullmatch(token):
            parsed = {
                "syntax": "unqualified",
                "source_namespace": None,
                "source_id": token,
            }
        elif len(token) > MAX_REFERENCE_CHARS:
            if not any(character.isspace() for character in token):
                malformed = "reference_length_limit_exceeded"
        elif not any(character.isspace() for character in token) and any(
            character.isalnum() for character in token
        ):
            malformed = "invalid_reference_characters"

        if parsed is None and malformed is None:
            continue
        if len(occurrences) >= MAX_REFERENCE_OCCURRENCES:
            raise SourceReferenceError(
                f"output contains more than {MAX_REFERENCE_OCCURRENCES} reference occurrences."
            )
        occurrences.append(
            {
                "occurrence": len(occurrences) + 1,
                "raw_reference": match.group(0),
                "start": match.start(),
                "end": match.end(),
                "citation_intent": "undetermined",
                "parsed": parsed,
                "malformed_reason": malformed,
            }
        )
    return occurrences


def _status_record(
    occurrence: dict[str, Any],
    *,
    status: str,
    identity_status: str,
    trust_status: str = "not_evaluated",
    reason_code: str,
    source_namespace: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    return {
        "occurrence": occurrence["occurrence"],
        "raw_reference": occurrence["raw_reference"],
        "start": occurrence["start"],
        "end": occurrence["end"],
        "syntax": occurrence["parsed"]["syntax"] if occurrence["parsed"] else "malformed",
        "source_namespace": source_namespace,
        "source_id": source_id,
        "classification": status,
        "identity_status": identity_status,
        "trust_status": trust_status,
        "reason_code": reason_code,
        "citation_intent": occurrence["citation_intent"],
        "flags": [],
    }


def _resolve_one(
    occurrence: dict[str, Any],
    registry_index: dict[str, Any] | None,
    location_trust: dict[int, tuple[bool | None, ...]],
    *,
    registry_error: str | None,
) -> dict[str, Any]:
    if occurrence["malformed_reason"]:
        return _status_record(
            occurrence,
            status="REFERENCE_MALFORMED",
            identity_status="malformed",
            reason_code=occurrence["malformed_reason"],
        )
    parsed = occurrence["parsed"]
    assert parsed is not None
    if registry_index is None:
        return _status_record(
            occurrence,
            status="REGISTRY_UNAVAILABLE",
            identity_status="unavailable",
            trust_status="unavailable",
            reason_code=registry_error or "registry_not_provided",
            source_namespace=parsed.get("source_namespace"),
            source_id=parsed["source_id"],
        )

    snapshot = registry_index["snapshot"]
    namespace = parsed.get("source_namespace")
    if parsed["syntax"] == "legacy_memory":
        alias_fold = parsed["alias"].isascii() and parsed["alias"].lower()
        aliases = [
            item["source_namespace"]
            for item in snapshot["namespace_aliases"]
            if item["alias"].isascii() and item["alias"].lower() == alias_fold
        ]
        if len(aliases) > 1:
            return _status_record(
                occurrence,
                status="REFERENCE_AMBIGUOUS",
                identity_status="ambiguous",
                reason_code="legacy_namespace_alias_collision",
                source_id=parsed["source_id"],
            )
        if not aliases:
            return _status_record(
                occurrence,
                status="REGISTRY_UNAVAILABLE",
                identity_status="unavailable",
                trust_status="unavailable",
                reason_code="legacy_namespace_alias_unavailable",
                source_id=parsed["source_id"],
            )
        namespace = aliases[0]

    if namespace is not None:
        matches = [
            (index, entry)
            for index, entry in enumerate(registry_index["entries"])
            if entry["source_namespace"] == namespace
            and entry["source_id"] == parsed["source_id"]
        ]
        complete = namespace in registry_index["complete_namespaces"]
    else:
        matches = [
            (index, entry)
            for index, entry in enumerate(registry_index["entries"])
            if entry["source_id"] == parsed["source_id"]
        ]
        complete = registry_index["unqualified_search_complete"]

    output_namespace = namespace
    if matches:
        if any(
            (
                unicodedata.normalize("NFKC", entry["source_namespace"]).casefold(),
                unicodedata.normalize("NFKC", entry["source_id"]).casefold(),
            )
            in registry_index["normalized_collisions"]
            for _, entry in matches
        ):
            return _status_record(
                occurrence,
                status="REFERENCE_AMBIGUOUS",
                identity_status="ambiguous",
                reason_code="normalized_identifier_collision",
                source_namespace=output_namespace,
                source_id=parsed["source_id"],
            )

    if len(matches) > 1:
        identities = {
            (
                entry["content_sha256"],
                entry.get("document_version"),
                entry.get("span_id"),
            )
            for _, entry in matches
        }
        trust_values = {entry["trust_status"] for _, entry in matches}
        if len(identities) > 1:
            return _status_record(
                occurrence,
                status="REFERENCE_AMBIGUOUS",
                identity_status="ambiguous",
                reason_code="conflicting_source_identity",
                source_namespace=output_namespace,
                source_id=parsed["source_id"],
            )
        if len(trust_values) > 1:
            return _status_record(
                occurrence,
                status="REFERENCE_UNTRUSTED",
                identity_status="resolved",
                trust_status="conflict",
                reason_code="conflicting_trust_declarations",
                source_namespace=matches[0][1]["source_namespace"],
                source_id=parsed["source_id"],
            )
        return _status_record(
            occurrence,
            status="REFERENCE_AMBIGUOUS",
            identity_status="ambiguous",
            reason_code="duplicate_source_identity",
            source_namespace=output_namespace,
            source_id=parsed["source_id"],
        )

    if not matches:
        if complete:
            return _status_record(
                occurrence,
                status="REFERENCE_NOT_FOUND",
                identity_status="not_found",
                reason_code="absent_from_complete_registry_scope",
                source_namespace=output_namespace,
                source_id=parsed["source_id"],
            )
        return _status_record(
            occurrence,
            status="REGISTRY_UNAVAILABLE",
            identity_status="unavailable",
            trust_status="unavailable",
            reason_code="registry_scope_incomplete",
            source_namespace=output_namespace,
            source_id=parsed["source_id"],
        )

    if not complete:
        return _status_record(
            occurrence,
            status="REGISTRY_UNAVAILABLE",
            identity_status="unavailable",
            trust_status="unavailable",
            reason_code="registry_scope_cannot_establish_uniqueness",
            source_namespace=output_namespace,
            source_id=parsed["source_id"],
        )

    entry_index, entry = matches[0]
    trust_values = location_trust[entry_index]
    tool_veto = any(value is False for value in trust_values)
    declared_trust = entry["trust_status"]
    if tool_veto:
        trust_status = "untrusted_tool_result"
        reason = "untrusted_tool_result_cannot_be_promoted"
    elif declared_trust != "trusted":
        trust_status = declared_trust
        reason = {
            "untrusted": "declared_untrusted",
            "unknown": "trust_unknown",
            "revoked": "trust_revoked",
            "unavailable": "trust_unavailable",
        }[declared_trust]
    else:
        trust_status = "trusted_declared"
        reason = "exact_identity_and_exposed_content_match"
    classification = (
        "REFERENCE_RESOLVED"
        if trust_status == "trusted_declared"
        else "REFERENCE_UNTRUSTED"
    )
    return _status_record(
        occurrence,
        status=classification,
        identity_status="resolved",
        trust_status=trust_status,
        reason_code=reason,
        source_namespace=entry["source_namespace"],
        source_id=entry["source_id"],
    )


def resolve_source_references(
    trace_data: dict[str, Any],
    registry: dict[str, Any] | None = None,
    *,
    registry_error: str | None = None,
    registry_failure_status: str = "invalid",
    registry_failure_code: str | None = None,
) -> dict[str, Any]:
    """Resolve every supported bracket reference without scoring or rewriting."""
    trace = canonical_trace(trace_data)
    output = trace["output"]
    if output is None:
        raise SourceReferenceError("Trace must contain output.content.")
    occurrences = _parse_references(output["content"])
    bound_trace_sha = sha256_json(trace)
    registry_index: dict[str, Any] | None = None
    location_trust: dict[int, tuple[bool | None, ...]] = {}
    registry_status = "not_provided"
    registry_digest: str | None = None
    snapshot_digest: str | None = None
    failure_code = "registry_unavailable"

    if registry is not None and registry_error is None:
        try:
            registry_bytes = canonical_json_bytes(registry)
            if len(registry_bytes) > MAX_REGISTRY_BYTES:
                raise SourceReferenceError(
                    f"Registry exceeds the {MAX_REGISTRY_BYTES}-byte input limit."
                )
            registry_digest = hashlib.sha256(registry_bytes).hexdigest()
            registry_index, location_trust = validate_source_registry(registry, trace)
            snapshot_digest = registry["evidence_snapshot_sha256"]
            registry_status = "valid"
            failure_code = "none"
        except SourceContentIntegrityError as exc:
            registry_error = str(exc)
            registry_status = "invalid"
            failure_code = "content_integrity_mismatch"
        except RegistryBindingError as exc:
            registry_error = str(exc)
            registry_status = "invalid"
            failure_code = "binding_mismatch"
        except (SourceReferenceError, KeyError, TypeError) as exc:
            registry_error = str(exc)
            registry_status = "invalid"
            failure_code = "registry_invalid"
    elif registry_error is not None:
        registry_status = (
            registry_failure_status
            if registry_failure_status in {"invalid", "unavailable"}
            else "invalid"
        )
        requested_failure_code = registry_failure_code or (
            "registry_unavailable"
            if registry_status == "unavailable"
            else "registry_invalid"
        )
        failure_code = (
            requested_failure_code
            if requested_failure_code in _FAILURE_CODES
            else "registry_invalid"
        )

    references = [
        _resolve_one(
            occurrence,
            registry_index,
            location_trust,
            registry_error=registry_error,
        )
        for occurrence in occurrences
    ]
    counts = {status: 0 for status in sorted(_STATUSES)}
    for reference in references:
        counts[reference["classification"]] += 1
    return {
        "report_schema_version": SOURCE_REFERENCE_REPORT_SCHEMA_VERSION,
        "resolver_version": "1",
        "scoring_effect": "none",
        "citation_intent": "not_evaluated",
        "registry_status": registry_status,
        "registry_error": registry_error,
        "failure_code": failure_code,
        "trace_sha256": bound_trace_sha,
    "evidence_snapshot_sha256": snapshot_digest,
    "registry_sha256": registry_digest,
    "applicability_status": "APPLICABLE" if references else "NOT_APPLICABLE",
    "references": references,
        "summary": {
            "reference_count": len(references),
            "classification_counts": counts,
            "has_unresolved_or_untrusted_reference": any(
                item["classification"]
                not in {"REFERENCE_RESOLVED", "NOT_APPLICABLE"}
                for item in references
            ),
        },
    }
