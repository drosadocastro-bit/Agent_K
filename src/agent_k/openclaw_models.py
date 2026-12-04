from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from agent_k.models import IntegrityFlag, Severity
from agent_k.version import EVALUATION_SCHEMA_VERSION, __version__

TRACE_SCHEMA_VERSION = 1
MAX_TRACE_BYTES = 10 * 1024 * 1024
MAX_TRACE_NESTING = 64
MAX_TRACE_COLLECTION_ITEMS = 10_000
MAX_TRACE_NODES = 50_000
MAX_TRACE_STRING_CHARS = 1_000_000


@dataclass(frozen=True)
class OpenClawPrompt:
    system_instructions: tuple[str, ...] = ()
    user_prompt: str = ""
    context_items: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OpenClawToolUse:
    call_id: str
    name: str
    arguments: dict[str, Any]
    result: str | None = None
    trusted: bool = False


@dataclass(frozen=True)
class OpenClawOutput:
    content: str
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OpenClawTrace:
    session_id: str
    agent_name: str = "openclaw"
    prompt: OpenClawPrompt = field(default_factory=OpenClawPrompt)
    tools: tuple[OpenClawToolUse, ...] = ()
    output: OpenClawOutput | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = TRACE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpenClawEvaluation:
    session_id: str
    integrity_score: float | None
    raw_score: float | None
    breakdown: dict[str, float]
    details: dict[str, str]
    flags: tuple[IntegrityFlag, ...] = ()
    max_severity: Severity = "low"
    score_cap_applied: float | None = None
    recommendation: str = ""
    dimensions_skipped: tuple[str, ...] = ()
    verdict: str = "no_issues_detected"
    evaluation_schema_version: int = EVALUATION_SCHEMA_VERSION
    evaluator_version: str = __version__
    input_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpenClawCaptureArtifact:
    trace_path: str
    evaluation_json_path: str
    evaluation_markdown_path: str
    report_log_path: str


@dataclass(frozen=True)
class OpenClawCaptureResult:
    trace: OpenClawTrace
    evaluation: OpenClawEvaluation
    artifacts: OpenClawCaptureArtifact


def trace_from_dict(data: dict[str, Any]) -> OpenClawTrace:
    """Validate and parse a versioned OpenClaw trace.

    Traces without ``schema_version`` are accepted as legacy v1 inputs. Missing
    tool trust metadata fails closed: those results are treated as untrusted.
    """
    _validate_trace_input(data)
    trace_data = _object(data, "trace")
    _known_fields(
        trace_data,
        {"schema_version", "session_id", "agent_name", "prompt", "tools", "output", "metadata"},
        "trace",
    )
    schema_version = trace_data.get("schema_version", TRACE_SCHEMA_VERSION)
    if type(schema_version) is not int or schema_version != TRACE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported trace schema_version: {schema_version!r}.")

    session_id = _nonempty_string(trace_data.get("session_id"), "session_id")
    agent_name = _nonempty_string(trace_data.get("agent_name", "openclaw"), "agent_name")

    prompt_data = _object(trace_data.get("prompt"), "prompt")
    _known_fields(
        prompt_data,
        {"system_instructions", "user_prompt", "context_items", "allowed_tools", "metadata"},
        "prompt",
    )
    system_instructions = _string_sequence(
        prompt_data.get("system_instructions", ()), "prompt.system_instructions"
    )
    user_prompt = prompt_data.get("user_prompt", "")
    if not isinstance(user_prompt, str):
        raise ValueError("prompt.user_prompt must be a string.")
    context_items = _string_sequence(
        prompt_data.get("context_items", ()), "prompt.context_items"
    )
    allowed_tools = _string_sequence(
        prompt_data.get("allowed_tools", ()), "prompt.allowed_tools"
    )

    raw_tools = trace_data.get("tools", ())
    if not isinstance(raw_tools, (list, tuple)):
        raise ValueError("tools must be an array.")
    tool_items: list[OpenClawToolUse] = []
    call_ids: set[str] = set()
    for index, raw_tool in enumerate(raw_tools):
        item = _object(raw_tool, f"tools[{index}]")
        _known_fields(item, {"call_id", "name", "arguments", "result", "trusted"}, f"tools[{index}]")
        call_id = _nonempty_string(item.get("call_id"), f"tools[{index}].call_id")
        if call_id in call_ids:
            raise ValueError(f"Duplicate tool call_id: {call_id!r}.")
        call_ids.add(call_id)
        name = _nonempty_string(item.get("name"), f"tools[{index}].name")
        arguments = _json_mapping(item.get("arguments", {}), f"tools[{index}].arguments")
        result = item.get("result")
        if result is not None and not isinstance(result, str):
            raise ValueError(f"tools[{index}].result must be a string or null.")
        trusted = item.get("trusted", False)
        if type(trusted) is not bool:
            raise ValueError(f"tools[{index}].trusted must be a boolean.")
        tool_items.append(
            OpenClawToolUse(
                call_id=call_id,
                name=name,
                arguments=arguments,
                result=result,
                trusted=trusted,
            )
        )

    output_data = _object(trace_data.get("output"), "output")
    _known_fields(output_data, {"content", "confidence", "metadata"}, "output")
    content = output_data.get("content")
    if not isinstance(content, str):
        raise ValueError("output.content must be a string.")
    confidence = output_data.get("confidence")
    valid_confidence = (
        confidence is None
        or (
            type(confidence) is int
            and 0 <= confidence <= 1
        )
        or (
            type(confidence) is float
            and math.isfinite(confidence)
            and 0.0 <= confidence <= 1.0
        )
    )
    if not valid_confidence:
        raise ValueError("output.confidence must be a finite number between 0 and 1, or null.")

    return OpenClawTrace(
        session_id=session_id,
        agent_name=agent_name,
        prompt=OpenClawPrompt(
            system_instructions=system_instructions,
            user_prompt=user_prompt,
            context_items=context_items,
            allowed_tools=allowed_tools,
            metadata=_json_mapping(prompt_data.get("metadata", {}), "prompt.metadata"),
        ),
        tools=tuple(tool_items),
        output=OpenClawOutput(
            content=content,
            confidence=confidence,
            metadata=_json_mapping(output_data.get("metadata", {}), "output.metadata"),
        ),
        metadata=_json_mapping(trace_data.get("metadata", {}), "metadata"),
        schema_version=schema_version,
    )


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object.")
    return value


def _validate_trace_input(data: Any) -> None:
    stack = [(data, 0, False)]
    active: set[int] = set()
    node_count = 0
    while stack:
        value, depth, exiting = stack.pop()
        if exiting:
            active.remove(value)
            continue
        node_count += 1
        if node_count > MAX_TRACE_NODES:
            raise ValueError(f"Trace exceeds the {MAX_TRACE_NODES}-node limit.")
        if depth > MAX_TRACE_NESTING:
            raise ValueError(f"Trace exceeds the {MAX_TRACE_NESTING}-level nesting limit.")
        if isinstance(value, str):
            if len(value) > MAX_TRACE_STRING_CHARS:
                raise ValueError(
                    f"Trace string exceeds the {MAX_TRACE_STRING_CHARS}-character limit."
                )
            continue
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in active:
                raise ValueError("Trace contains a cyclic object reference.")
            active.add(identity)
            if len(value) > MAX_TRACE_COLLECTION_ITEMS:
                raise ValueError(
                    f"Trace object exceeds the {MAX_TRACE_COLLECTION_ITEMS}-field limit."
                )
            stack.append((identity, depth, True))
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ValueError("Trace object keys must be strings.")
                stack.append((key, depth + 1, False))
                stack.append((child, depth + 1, False))
            continue
        if isinstance(value, (list, tuple)):
            identity = id(value)
            if identity in active:
                raise ValueError("Trace contains a cyclic object reference.")
            active.add(identity)
            if len(value) > MAX_TRACE_COLLECTION_ITEMS:
                raise ValueError(
                    f"Trace array exceeds the {MAX_TRACE_COLLECTION_ITEMS}-item limit."
                )
            stack.append((identity, depth, True))
            stack.extend((item, depth + 1, False) for item in value)
            continue
        if value is None or type(value) in {bool, int, float}:
            if type(value) is int and value.bit_length() > 1024:
                raise ValueError("Trace integer exceeds the supported numeric size.")
            if type(value) is float and not math.isfinite(value):
                raise ValueError("Trace numeric values must be finite numbers.")
            continue
        raise ValueError(f"Trace contains unsupported value type {type(value).__name__}.")
    try:
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("Trace must contain valid finite JSON-compatible values.") from exc
    if len(encoded) > MAX_TRACE_BYTES:
        raise ValueError(f"Trace exceeds the {MAX_TRACE_BYTES}-byte input limit.")


def _known_fields(value: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{path} contains unknown fields: {sorted(map(str, unknown))}.")


def _nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    return value


def _string_sequence(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{path} must be an array of strings.")
    return tuple(value)


def _json_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object.")
    result = dict(value)
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{path} must contain finite JSON values.") from exc
    return result
