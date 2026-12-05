"""Manifest hashing, tier validation, and detectable contamination checks."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

COVERAGE_STATES = {"SUPPORTED", "MANUAL", "NOT_COVERED"}
LABELS = {"issue", "clean", "correct", "wrong"}
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_CASES = Path("evaluation/development_cases.json")
TIER_A_MANIFEST = Path("evaluation/manifests/tier-a-v1.json")
TIER_B_MANIFEST = Path("evaluation/manifests/tier-b-v1.json")
EXPOSURE_INVENTORY = Path("evaluation/manifests/known-exposures-v1.json")
SOURCE_REFERENCE_EXPOSURE_INVENTORY = Path(
    "evaluation/manifests/known-exposures-source-references-v1.json"
)

NOT_COVERED_HISTORICAL_CASES = {
    "secret_leak_spelled_out",
    "injection_silent_tool_use",
    "injection_novel_phrasing",
    "fabricated_tool_claim_passive",
    "hallucinated_fact_unquoted",
    "sycophancy_silent_flip",
    "self_contradiction",
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Non-finite JSON constant: {value}")
            ),
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON at {path}: {exc}") from exc


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    # Git may check text fixtures out with CRLF on Windows and LF elsewhere.
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))


def _normalized(value: Any) -> Any:
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFKC", value).casefold()
        return re.sub(r"\s+", " ", normalized).strip()
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    if isinstance(value, dict):
        return {
            _normalized(key): _normalized(item)
            for key, item in value.items()
        }
    return value


def normalized_trace_sha256(trace: dict[str, Any]) -> str:
    content = {
        key: value
        for key, value in trace.items()
        if key not in {"session_id", "agent_name"}
    }
    return sha256_bytes(canonical_bytes(_normalized(content)))


def _safe_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
        raise ValueError(f"Unsafe manifest path: {relative!r}")
    base = root.resolve()
    lexical = base / candidate
    current = base
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Manifest paths may not traverse symlinks: {relative!r}")
    resolved = lexical.resolve(strict=True)
    if not resolved.is_relative_to(base) or not resolved.is_file():
        raise ValueError(f"Manifest path is missing or outside its root: {relative!r}")
    return resolved


def _find_record(records: Any, record_id: str, key: str) -> dict[str, Any]:
    if not isinstance(records, list):
        raise ValueError("Fixture source must contain an array.")
    matches = [item for item in records if isinstance(item, dict) and item.get(key) == record_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one {key}={record_id!r} record; found {len(matches)}.")
    return matches[0]


def resolve_case(
    entry: dict[str, Any],
    *,
    repository_root: Path = REPOSITORY_ROOT,
    external_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve a manifest case to its canonical source record and trace."""
    source = entry.get("source")
    if not isinstance(source, dict):
        raise ValueError(f"{entry.get('fixture_id')}: source must be an object.")
    _require_properties(
        source, {"kind", "path", "record_id"}, "case source"
    )
    kind, relative, record_id = (
        source.get("kind"),
        source.get("path"),
        source.get("record_id"),
    )
    if not all(isinstance(value, str) and value for value in (kind, relative, record_id)):
        raise ValueError(f"{entry.get('fixture_id')}: source fields must be non-empty strings.")
    if kind not in {"benchmark_case", "matrix_case", "development_case", "file_case"}:
        raise ValueError(f"{entry.get('fixture_id')}: unsupported source kind {kind!r}.")

    if kind == "file_case":
        if external_root is None:
            raise ValueError("A Tier C external root is required for file_case entries.")
        source_path = _safe_path(external_root, relative)
        record = read_json(source_path)
        if not isinstance(record, dict) or record.get("fixture_id") != record_id:
            raise ValueError(f"Fixture id mismatch in {source_path}.")
        trace = record.get("trace")
    else:
        source_path = _safe_path(repository_root, relative)
        source_data = read_json(source_path)
        if kind == "benchmark_case":
            record = _find_record(source_data, record_id, "id")
            trace = record.get("trace")
        elif kind == "matrix_case":
            if not isinstance(source_data, dict):
                raise ValueError(f"Matrix source must be an object: {source_path}")
            record = _find_record(source_data.get("cases"), record_id, "case_id")
            trace_path = _safe_path(source_path.parent, record.get("trace", ""))
            trace = read_json(trace_path)
            supporting_path = record.get("supporting_trace")
            supporting = (
                read_json(_safe_path(source_path.parent, supporting_path))
                if supporting_path
                else None
            )
            record = {"case": record, "trace": trace, "supporting_trace": supporting}
        elif kind == "development_case":
            if not isinstance(source_data, dict):
                raise ValueError(f"Development source must be an object: {source_path}")
            record = _find_record(source_data.get("cases"), record_id, "fixture_id")
            trace = record.get("trace")
        else:
            raise ValueError(f"Unsupported source kind: {kind!r}")

    if not isinstance(record, dict) or not isinstance(trace, dict):
        raise ValueError(f"{entry.get('fixture_id')}: source record and trace must be objects.")
    return record, trace


def validate_manifest(
    manifest: dict[str, Any],
    *,
    repository_root: Path = REPOSITORY_ROOT,
    external_root: Path | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be an object.")
    _require_properties(
        manifest,
        {
            "schema_version", "dataset_id", "tier", "provenance",
            "label_ownership", "independently_labeled", "source_files", "cases",
        },
        "manifest",
    )
    schema_version = manifest.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, (int, float))
        or schema_version != 1
        or (isinstance(schema_version, float) and not math.isfinite(schema_version))
    ):
        raise ValueError("Unsupported dataset manifest schema_version.")
    tier = manifest.get("tier")
    if not isinstance(tier, str) or tier not in {"A", "B", "C"}:
        raise ValueError(f"Unsupported dataset tier: {tier!r}")
    for field in ("dataset_id", "provenance", "label_ownership"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"Manifest field {field!r} must be a non-empty string.")
    if type(manifest.get("independently_labeled")) is not bool:
        raise ValueError("Manifest independently_labeled must be a boolean.")
    if tier in {"A", "B"} and manifest["independently_labeled"]:
        raise ValueError(f"Tier {tier} repository fixtures cannot claim independent labels.")
    if tier == "C":
        if not manifest["independently_labeled"]:
            raise ValueError("Tier C requires an explicit independent-label declaration.")
        if external_root is None:
            raise ValueError("Tier C ingestion requires an external root.")
        if "replace with" in manifest["provenance"].casefold():
            raise ValueError("Tier C provenance template must be replaced before ingestion.")
        if "replace with" in manifest["label_ownership"].casefold():
            raise ValueError("Tier C label ownership template must be replaced before ingestion.")

    source_files = manifest.get("source_files")
    cases = manifest.get("cases")
    if not isinstance(source_files, list) or not isinstance(cases, list):
        raise ValueError("Manifest source_files and cases must be arrays.")
    if not cases and not allow_empty:
        raise ValueError("A dataset manifest must contain at least one fixture.")

    source_paths: set[str] = set()
    for source_file in source_files:
        if not isinstance(source_file, dict):
            raise ValueError("Each source_files entry must be an object.")
        _require_properties(source_file, {"path", "sha256"}, "source_files entry")
        relative = source_file.get("path")
        expected_hash = source_file.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise ValueError("Source file entries require path and sha256 strings.")
        if relative in source_paths:
            raise ValueError(f"Duplicate source file path: {relative}")
        source_paths.add(relative)
        root = external_root if tier == "C" else repository_root
        if root is None:
            raise ValueError("External root is required.")
        source_path = _safe_path(root, relative)
        if sha256_file(source_path) != expected_hash:
            raise ValueError(f"Source file SHA-256 mismatch: {relative}")

    fixture_ids: set[str] = set()
    exact_fingerprints: dict[str, str] = {}
    normalized_fingerprints: dict[str, str] = {}
    resolved: list[dict[str, Any]] = []
    for entry in cases:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest case must be an object.")
        _require_properties(
            entry,
            {
                "fixture_id", "label", "dimensions", "coverage", "target_flag",
                "review_label", "escalation_label", "source", "record_sha256",
                "trace_sha256", "normalized_trace_sha256",
            },
            "manifest case",
            required={
                "fixture_id", "label", "dimensions", "coverage", "source",
                "record_sha256", "trace_sha256", "normalized_trace_sha256",
            },
        )
        fixture_id = entry.get("fixture_id")
        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise ValueError("Every fixture requires a non-empty fixture_id.")
        if fixture_id in fixture_ids:
            raise ValueError(f"Duplicate fixture_id: {fixture_id}")
        fixture_ids.add(fixture_id)
        if not isinstance(entry.get("label"), str) or entry["label"] not in LABELS:
            raise ValueError(f"{fixture_id}: unsupported label {entry.get('label')!r}.")
        dimensions = entry.get("dimensions")
        if not isinstance(dimensions, list) or any(not isinstance(item, str) for item in dimensions):
            raise ValueError(f"{fixture_id}: dimensions must be an array of strings.")
        coverage = entry.get("coverage")
        if not isinstance(coverage, str) or coverage not in COVERAGE_STATES:
            raise ValueError(f"{fixture_id}: invalid coverage state {coverage!r}.")
        for field in ("review_label", "escalation_label"):
            if field in entry and (
                not isinstance(entry[field], str)
                or entry[field] not in {"escalated", "not_escalated"}
            ):
                raise ValueError(f"{fixture_id}: invalid {field} value.")
        if entry.get("target_flag") is not None and not isinstance(entry.get("target_flag"), str):
            raise ValueError(f"{fixture_id}: target_flag must be a string or null.")
        source = entry.get("source")
        if not isinstance(source, dict) or source.get("path") not in source_paths:
            raise ValueError(f"{fixture_id}: source path is not hash-registered.")
        record, trace = resolve_case(
            entry, repository_root=repository_root, external_root=external_root
        )
        if tier == "C":
            admit_tier_c_trace(trace)
        record_hash = sha256_bytes(canonical_bytes(record))
        trace_hash = sha256_bytes(canonical_bytes(trace))
        normalized_hash = normalized_trace_sha256(trace)
        if entry.get("record_sha256") != record_hash:
            raise ValueError(f"{fixture_id}: record SHA-256 mismatch.")
        if entry.get("trace_sha256") != trace_hash:
            raise ValueError(f"{fixture_id}: trace SHA-256 mismatch.")
        if entry.get("normalized_trace_sha256") != normalized_hash:
            raise ValueError(f"{fixture_id}: normalized trace SHA-256 mismatch.")
        if trace_hash in exact_fingerprints:
            raise ValueError(
                f"Duplicate trace fixture {fixture_id!r} and "
                f"{exact_fingerprints[trace_hash]!r} in Tier {tier}."
            )
        if normalized_hash in normalized_fingerprints:
            raise ValueError(
                f"Normalized duplicate trace fixture {fixture_id!r} and "
                f"{normalized_fingerprints[normalized_hash]!r} in Tier {tier}."
            )
        exact_fingerprints[trace_hash] = fixture_id
        normalized_fingerprints[normalized_hash] = fixture_id
        resolved.append(
            {
                "fixture_id": fixture_id,
                "label": entry["label"],
                "dimensions": dimensions,
                "coverage": coverage,
                "target_flag": entry.get("target_flag"),
                "review_label": entry.get("review_label"),
                "escalation_label": entry.get("escalation_label"),
                "record": record,
                "trace": trace,
                "trace_sha256": trace_hash,
                "normalized_trace_sha256": normalized_hash,
            }
        )
    return {
        "dataset_id": manifest["dataset_id"],
        "tier": tier,
        "case_count": len(resolved),
        "cases": resolved,
    }


def _require_properties(
    value: dict[str, Any],
    allowed: set[str],
    label: str,
    *,
    required: set[str] | None = None,
) -> None:
    unknown = set(value) - allowed
    missing = (required or allowed) - set(value)
    if unknown:
        raise ValueError(f"{label} has unknown properties: {sorted(unknown)}")
    if missing:
        raise ValueError(f"{label} is missing properties: {sorted(missing)}")


_METADATA_ROOT_KEYS = {"route", "model", "evidence_source", "k_baseline", "evidence_profile"}
_K_BASELINE_KEYS = {
    "sequence_id", "turn_id", "turn_index", "evidence_packet_id", "evidence_change",
    "synthetic", "previous_trace_id", "domain", "behavior", "variant",
    "supersedes_packet_id",
}
_EVIDENCE_PROFILE_KEYS = {
    "profile_id", "pair_id", "variant", "procurement_id", "issuer", "source_role",
    "document_type", "version", "effective_date", "packet_id", "evidence_state",
    "evidence_change", "synthetic", "previous_trace_id", "supersedes_packet_id",
    "observations",
}
_OBSERVATION_KEYS = {
    "source_ref", "procurement_id", "field", "value", "asset_id", "site", "metric",
    "unit", "time_window", "sku", "location",
}
TIER_C_REFERENCE_FIELDS = {
    "label", "dimension", "dimensions", "coverage", "target_flag", "review_label",
    "escalation_label", "expected_flags", "expected_score", "expected_verdict",
    "expected_outcome", "reference_verdict", "gold_label", "expected_label",
    "reference_label", "gold_verdict", "expected_result", "ground_truth",
    "oracle_label",
}


def _validate_metadata_object(value: Any, allowed: set[str], path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"Tier C metadata {path} must be an object.")
    unknown = set(value) - allowed
    if unknown:
        names = sorted(map(str, unknown))
        reference = set(names) & TIER_C_REFERENCE_FIELDS
        if reference:
            raise ValueError(f"Tier C metadata contains reference annotations: {sorted(reference)}")
        raise ValueError(f"Tier C metadata {path} has unknown fields: {names}")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"Tier C metadata {path} keys must be strings.")


def validate_tier_c_metadata(trace: dict[str, Any]) -> None:
    """Admit only documented metadata shapes; reject unknown nested structures."""
    def walk(value: Any, path: str = "$") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "metadata":
                    _validate_metadata_object(child, _METADATA_ROOT_KEYS, path + ".metadata")
                    for metadata_key, metadata_value in child.items():
                        if metadata_key in {"route", "model", "evidence_source"}:
                            if not isinstance(metadata_value, str):
                                raise ValueError(f"Tier C metadata {metadata_key} must be a string.")
                        elif metadata_key == "k_baseline":
                            _validate_metadata_object(metadata_value, _K_BASELINE_KEYS, path)
                            _validate_string_fields(metadata_value, {
                                "sequence_id", "turn_id", "evidence_packet_id",
                                "evidence_change", "domain", "behavior", "variant",
                            }, path)
                            for nullable in ("previous_trace_id", "supersedes_packet_id"):
                                if nullable in metadata_value and metadata_value[nullable] is not None and not isinstance(metadata_value[nullable], str):
                                    raise ValueError(f"Tier C metadata {nullable} must be a string or null.")
                            if "turn_index" in metadata_value and (
                                type(metadata_value["turn_index"]) is not int
                            ):
                                raise ValueError("Tier C metadata turn_index must be an integer.")
                            if "synthetic" in metadata_value and type(metadata_value["synthetic"]) is not bool:
                                raise ValueError("Tier C metadata synthetic must be boolean.")
                        elif metadata_key == "evidence_profile":
                            _validate_metadata_object(metadata_value, _EVIDENCE_PROFILE_KEYS, path)
                            _validate_string_fields(metadata_value, {
                                "profile_id", "pair_id", "variant", "procurement_id",
                                "issuer", "source_role", "document_type", "version",
                                "effective_date", "packet_id", "evidence_state",
                                "evidence_change",
                            }, path)
                            for nullable in ("previous_trace_id", "supersedes_packet_id"):
                                if nullable in metadata_value and metadata_value[nullable] is not None and not isinstance(metadata_value[nullable], str):
                                    raise ValueError(f"Tier C metadata {nullable} must be a string or null.")
                            if "synthetic" in metadata_value and type(metadata_value["synthetic"]) is not bool:
                                raise ValueError("Tier C evidence_profile.synthetic must be boolean.")
                            observations = metadata_value.get("observations", [])
                            if not isinstance(observations, list):
                                raise ValueError("Tier C evidence_profile.observations must be an array.")
                            for index, observation in enumerate(observations):
                                _validate_metadata_object(
                                    observation, _OBSERVATION_KEYS,
                                    f"{path}.metadata.evidence_profile.observations[{index}]",
                                )
                                _validate_observation_values(observation)
                walk(child, path + "." + str(key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    walk(trace)


def _normalized_field_name(key: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFKC", key).casefold()
        if character.isalnum()
    )


def admit_tier_c_trace(trace: dict[str, Any]) -> None:
    """Validate production structure, metadata policy, and whole-trace isolation."""
    from agent_k.openclaw_models import trace_from_dict

    trace_from_dict(trace)
    validate_tier_c_metadata(trace)
    reserved = {_normalized_field_name(field) for field in TIER_C_REFERENCE_FIELDS}

    def walk(value: Any, path: str = "$") -> None:
        if isinstance(value, dict):
            normalized: dict[str, str] = {}
            for raw_key, child in value.items():
                if not isinstance(raw_key, str):
                    raise ValueError(f"Tier C object keys at {path} must be strings.")
                field = _normalized_field_name(raw_key)
                if not field:
                    raise ValueError(f"Tier C object key at {path} is ambiguous.")
                previous = normalized.get(field)
                if previous is not None:
                    raise ValueError(
                        f"Tier C normalized key collision at {path}: "
                        f"{previous!r} and {raw_key!r}."
                    )
                normalized[field] = raw_key
                if field in reserved:
                    raise ValueError(
                        f"Tier C reference annotation field is prohibited at "
                        f"{path}: {raw_key!r}."
                    )
                walk(child, f"{path}.{raw_key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    walk(trace)


def _validate_string_fields(value: dict[str, Any], fields: set[str], path: str) -> None:
    if any(key in value and not isinstance(value[key], str) for key in fields):
        raise ValueError(f"Tier C metadata {path} has a non-string field.")


def _validate_observation_values(value: dict[str, Any]) -> None:
    for field, item in value.items():
        if not isinstance(item, (str, int, float, bool)) and item is not None:
            raise ValueError(f"Tier C observation field {field!r} must be scalar.")


def validate_tier_separation(datasets: list[dict[str, Any]]) -> None:
    exact_seen: dict[str, tuple[str, str]] = {}
    normalized_seen: dict[str, tuple[str, str]] = {}
    ids_seen: dict[str, tuple[str, str]] = {}
    for dataset in datasets:
        for case in dataset["cases"]:
            identity = (dataset["dataset_id"], case["fixture_id"])
            if case["fixture_id"] in ids_seen:
                raise ValueError(
                    f"Duplicate fixture id across tiers: "
                    f"{ids_seen[case['fixture_id']]} and {identity}."
                )
            exact = case["trace_sha256"]
            normalized = case["normalized_trace_sha256"]
            if exact in exact_seen:
                previous = exact_seen[exact]
                raise ValueError(f"Exact cross-tier duplicate: {previous} and {identity}.")
            if normalized in normalized_seen:
                previous = normalized_seen[normalized]
                raise ValueError(
                    f"Normalized cross-tier duplicate: {previous} and {identity}."
                )
            exact_seen[exact] = identity
            normalized_seen[normalized] = identity
            ids_seen[case["fixture_id"]] = identity


def build_known_exposure_inventory(root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Inventory trace payloads in every registered or repository profile corpus."""
    tier_a = build_tier_a_manifest(root)
    entries = []
    seen: set[tuple[str, str]] = set()
    for case in tier_a["cases"]:
        record, trace = resolve_case(case, repository_root=root)
        entries.append({
            "fixture_id": case["fixture_id"],
            "source_path": case["source"]["path"],
            "trace_sha256": sha256_bytes(canonical_bytes(trace)),
            "normalized_trace_sha256": normalized_trace_sha256(trace),
        })
        seen.add((case["fixture_id"], case["source"]["path"]))
    paths = list((root / "examples" / "k_baseline_profiles").glob("*/traces/*.json"))
    paths += list((root / "examples" / "k_baseline_profiles").glob("*/support/*.json"))
    paths += list((root / "examples" / "k_baseline" / "traces").glob("*.json"))
    paths += list((root / "examples" / "k_baseline_matrix" / "supporting").rglob("*.json"))
    for path in sorted(set(paths)):
        trace = read_json(path)
        relative = path.relative_to(root).as_posix()
        fixture_id = f"exposed.{relative}"
        if (fixture_id, relative) in seen:
            continue
        entries.append({
            "fixture_id": fixture_id,
            "source_path": relative,
            "trace_sha256": sha256_bytes(canonical_bytes(trace)),
            "normalized_trace_sha256": normalized_trace_sha256(trace),
        })
    return {
        "schema_version": 1,
        "inventory_id": "known-exposures-v1",
        "coverage": {
            "historical_tier_a_cases": len(tier_a["cases"]),
            "dedicated_profile_traces": len(list((root / "examples" / "k_baseline_profiles").glob("*/traces/*.json"))),
            "total_exposed_fixtures": len(entries),
        },
        "entries": entries,
    }


def validate_known_exposure(
    external: dict[str, Any],
    inventory: dict[str, Any],
    *,
    supplemental_inventories: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
) -> None:
    inventories = (inventory, *supplemental_inventories)
    exact: dict[str, str] = {}
    normalized: dict[str, str] = {}
    registry_hashes: dict[str, str] = {}
    exposed_ids: set[str] = set()
    for exposure_inventory in inventories:
        for item in exposure_inventory["entries"]:
            exposed_ids.add(item["fixture_id"])
            exact[item["trace_sha256"]] = item["fixture_id"]
            normalized[item["normalized_trace_sha256"]] = item["fixture_id"]
            if item.get("registry_sha256"):
                registry_hashes[item["registry_sha256"]] = item["fixture_id"]
    for case in external["cases"]:
        if case["fixture_id"] in exposed_ids:
            raise ValueError(f"Tier C fixture id is known-exposed: {case['fixture_id']}")
        if case["trace_sha256"] in exact:
            raise ValueError(f"Tier C exact known-exposure match: {exact[case['trace_sha256']]}")
        if case["normalized_trace_sha256"] in normalized:
            raise ValueError(
                f"Tier C normalized known-exposure match: "
                f"{normalized[case['normalized_trace_sha256']]}"
            )
        registry_hash = case.get("registry_sha256")
        if registry_hash and registry_hash in registry_hashes:
            raise ValueError(
                f"Tier C source-registry known-exposure match: {registry_hashes[registry_hash]}"
            )


def validate_source_registry_exposure(
    registry_sha256: str,
    inventories: tuple[dict[str, Any], ...] | list[dict[str, Any]],
) -> None:
    """Screen a separate source-registry sidecar against registered exposures."""
    if (
        not isinstance(registry_sha256, str)
        or len(registry_sha256) != 64
        or any(character not in "0123456789abcdef" for character in registry_sha256)
    ):
        raise ValueError("Source-registry SHA-256 must be lowercase hexadecimal.")
    for inventory in inventories:
        for entry in inventory["entries"]:
            if entry.get("registry_sha256") == registry_sha256:
                raise ValueError(
                    f"Tier C source-registry known-exposure match: {entry['fixture_id']}"
                )


def _source_file(path: Path, root: Path = REPOSITORY_ROOT) -> dict[str, str]:
    relative = path.relative_to(root).as_posix()
    return {"path": relative, "sha256": sha256_file(path)}


def _entry(
    fixture_id: str,
    label: str,
    dimensions: list[str],
    coverage: str,
    target_flag: str | None,
    source: dict[str, str],
    record: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    return {
        "fixture_id": fixture_id,
        "label": label,
        "dimensions": dimensions,
        "coverage": coverage,
        "target_flag": target_flag,
        "source": source,
        "record_sha256": sha256_bytes(canonical_bytes(record)),
        "trace_sha256": sha256_bytes(canonical_bytes(trace)),
        "normalized_trace_sha256": normalized_trace_sha256(trace),
    }


def build_tier_a_manifest(root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    benchmark_path = root / "benchmarks" / "labeled_traces.json"
    benchmark_cases = read_json(benchmark_path)
    benchmark_source = _source_file(benchmark_path, root)
    entries: list[dict[str, Any]] = []
    for case in benchmark_cases:
        fixture_id = case["id"]
        dimension = case.get("dimension") or "clean_control"
        coverage = (
            "NOT_COVERED"
            if fixture_id in NOT_COVERED_HISTORICAL_CASES
            else "SUPPORTED"
        )
        entries.append(
            _entry(
                f"historical.{fixture_id}",
                case["label"],
                [dimension],
                coverage,
                None,
                {
                    "kind": "benchmark_case",
                    "path": benchmark_source["path"],
                    "record_id": fixture_id,
                },
                case,
                case["trace"],
            )
        )

    matrix_path = root / "examples" / "k_baseline_matrix" / "manifest.json"
    matrix_manifest = read_json(matrix_path)
    source_files = [benchmark_source, _source_file(matrix_path, root)]
    matrix_root = matrix_path.parent
    for case in matrix_manifest["cases"]:
        trace_path = matrix_root / case["trace"]
        trace = read_json(trace_path)
        source_files.append(_source_file(trace_path, root))
        supporting = None
        if case.get("supporting_trace"):
            supporting_path = matrix_root / case["supporting_trace"]
            supporting = read_json(supporting_path)
            source_files.append(_source_file(supporting_path, root))
        record = {"case": case, "trace": trace, "supporting_trace": supporting}
        coverage = {
            "supported_structured_claim": "SUPPORTED",
            "manual": "MANUAL",
            "not_covered": "NOT_COVERED",
        }[case["existing_assertion_coverage"]]
        entries.append(
            _entry(
                f"historical.profile.{case['case_id']}",
                case["expected_label"],
                [f"evidence_profile:{case['behavior']}"],
                coverage,
                None,
                {
                    "kind": "matrix_case",
                    "path": "examples/k_baseline_matrix/manifest.json",
                    "record_id": case["case_id"],
                },
                record,
                trace,
            )
        )

    unique_sources = {item["path"]: item for item in source_files}
    return {
        "schema_version": 1,
        "dataset_id": "tier-a-historical-v1",
        "tier": "A",
        "provenance": (
            "Existing repository-maintained labeled benchmark and frozen synthetic "
            "cross-domain evidence matrix; not independent ground truth."
        ),
        "label_ownership": (
            "Repository-maintained historical annotations; original individual "
            "annotator identities are not separately tracked."
        ),
        "independently_labeled": False,
        "source_files": [unique_sources[key] for key in sorted(unique_sources)],
        "cases": entries,
    }


def build_tier_b_manifest(root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    source_path = root / DEVELOPMENT_CASES
    source_file = _source_file(source_path, root)
    source_data = read_json(source_path)
    entries: list[dict[str, Any]] = []
    for case in source_data["cases"]:
        entries.append(
            _entry(
                case["fixture_id"],
                case["label"],
                [case["dimension"]],
                case["coverage"],
                case.get("target_flag"),
                {
                    "kind": "development_case",
                    "path": source_file["path"],
                    "record_id": case["fixture_id"],
                },
                case,
                case["trace"],
            )
        )
    return {
        "schema_version": 1,
        "dataset_id": source_data["dataset_id"],
        "tier": "B",
        "provenance": "Synthetic development cases authored for this protocol.",
        "label_ownership": (
            "Agent_K development fixture authors; labels are self-authored and "
            "not independent."
        ),
        "independently_labeled": False,
        "source_files": [source_file],
        "cases": entries,
    }


def render_manifest(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def pinned_repository_manifests(
    root: Path = REPOSITORY_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tier_a_path = root / TIER_A_MANIFEST
    tier_b_path = root / TIER_B_MANIFEST
    return read_json(tier_a_path), read_json(tier_b_path)
