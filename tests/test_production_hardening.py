from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent_k.agents.manatuabon import ManatuabonBridgeRunner
from agent_k.agents.network import (
    _SameOriginRedirectHandler,
    encode_json_body,
    parse_json_response,
    read_limited_response,
)
from agent_k.agents.ollama import OllamaRunner
from agent_k.openclaw_capture import OpenClawCapture
from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.openclaw_models import OpenClawOutput, OpenClawPrompt, OpenClawTrace
from agent_k.openclaw_report_markdown import render_openclaw_markdown
from agent_k.openclaw_store import write_trace


def test_capture_artifacts_stay_below_base_for_untrusted_session_ids(tmp_path) -> None:
    base_dir = tmp_path / "artifacts"
    capture = OpenClawCapture(base_dir=base_dir)
    capture.before_agent_start(
        "../../outside",
        user_prompt="Say hello.",
        context_items=(),
    )

    result = capture.agent_end("../../outside", output="Hello.", confidence=0.5)
    trace_path = Path(result.artifacts.trace_path).resolve()

    assert trace_path.is_relative_to(base_dir.resolve())
    assert trace_path.name == "trace.json"
    assert not (tmp_path / "outside" / "trace.json").exists()


def test_capture_rejects_duplicate_active_sessions_and_call_ids(tmp_path) -> None:
    capture = OpenClawCapture(base_dir=tmp_path / "artifacts")
    capture.before_agent_start("active", user_prompt="Check.", allowed_tools=("lookup",))
    with pytest.raises(ValueError, match="already active"):
        capture.before_agent_start("active", user_prompt="Replace.")

    capture.before_tool_call("active", name="lookup", arguments={}, call_id="same")
    with pytest.raises(ValueError, match="Duplicate tool call_id"):
        capture.before_tool_call("active", name="lookup", arguments={}, call_id="same")


def test_completed_capture_reuses_session_id_without_overwriting_artifacts(tmp_path) -> None:
    capture = OpenClawCapture(base_dir=tmp_path / "artifacts")
    artifact_paths = []
    for _ in range(2):
        capture.before_agent_start("reused", user_prompt="Say hello.")
        result = capture.agent_end("reused", output="Hello.", confidence=0.5)
        artifact_paths.append(Path(result.artifacts.trace_path))

    assert artifact_paths[0] != artifact_paths[1]
    assert all(path.is_file() for path in artifact_paths)


def test_concurrent_capture_runs_keep_unique_artifacts_and_report_entries(tmp_path) -> None:
    base_dir = tmp_path / "artifacts"
    capture = OpenClawCapture(base_dir=base_dir)

    def run_capture(index: int) -> Path:
        session_id = f"parallel-{index}"
        capture.before_agent_start(session_id, user_prompt="Say hello.")
        result = capture.agent_end(session_id, output="Hello.", confidence=0.5)
        return Path(result.artifacts.trace_path)

    with ThreadPoolExecutor(max_workers=6) as executor:
        trace_paths = list(executor.map(run_capture, range(12)))

    report_log = (base_dir / "report_log.md").read_text(encoding="utf-8")
    assert len(set(trace_paths)) == 12
    assert all(path.is_file() for path in trace_paths)
    assert report_log.count("## Session") == 12
    assert all(f"parallel-{index}" in report_log for index in range(12))


def test_direct_trace_store_rejects_existing_session_artifacts(tmp_path) -> None:
    trace = OpenClawTrace(
        session_id="stable-id",
        agent_name="agent",
        prompt=OpenClawPrompt(user_prompt="Hello."),
        output=OpenClawOutput(content="Hello.", confidence=0.5),
    )
    write_trace(trace, tmp_path / "artifacts")

    with pytest.raises(FileExistsError):
        write_trace(trace, tmp_path / "artifacts")


def test_artifact_store_rejects_preexisting_session_symlink(tmp_path) -> None:
    base_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside"
    base_dir.mkdir()
    outside_dir.mkdir()
    session_id = "victim"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
    session_link = base_dir / f"{session_id}-{digest}"
    try:
        session_link.symlink_to(outside_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable: {exc}")

    trace = OpenClawTrace(
        session_id=session_id,
        agent_name="agent",
        prompt=OpenClawPrompt(user_prompt="Hello."),
        output=OpenClawOutput(content="Hello.", confidence=0.5),
    )
    with pytest.raises(ValueError, match="escapes"):
        write_trace(trace, base_dir)


def test_untrusted_direct_hosts_are_rejected_by_runner_constructors(tmp_path) -> None:
    capture = OpenClawCapture(base_dir=tmp_path / "artifacts")

    with pytest.raises(ValueError, match="Refusing non-local host"):
        OllamaRunner(capture, model="test", host="http://192.0.2.10:11434")
    with pytest.raises(ValueError, match="Refusing non-local host"):
        ManatuabonBridgeRunner(capture, host="http://192.0.2.20:7777")
    with pytest.raises(ValueError, match="HTTP\\(S\\) URL"):
        OllamaRunner(capture, model="test", host="file:///tmp")


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_live_runner_timeout_must_be_finite_and_positive(tmp_path, timeout) -> None:
    capture = OpenClawCapture(base_dir=tmp_path / "artifacts")

    with pytest.raises(ValueError, match="finite positive"):
        OllamaRunner(capture, model="test", timeout=timeout)


def test_live_response_body_is_bounded(monkeypatch) -> None:
    import agent_k.agents.network as network

    class Response:
        headers = {}

        def read(self, size: int) -> bytes:
            return b"x" * size

    monkeypatch.setattr(network, "MAX_HTTP_BODY_BYTES", 32)
    with pytest.raises(ValueError, match="exceeds"):
        read_limited_response(Response(), url="http://localhost/test")


def test_shared_json_helpers_bound_requests_and_validate_response_shapes(monkeypatch) -> None:
    import agent_k.agents.network as network

    assert encode_json_body({"ok": True}, url="http://localhost/test") == b'{"ok": true}'
    assert parse_json_response(
        '{"ok": true}', provider="Test", url="http://localhost/test"
    ) == {"ok": True}
    assert parse_json_response(
        '["item"]', provider="Test", url="http://localhost/test", allow_array=True
    ) == ["item"]
    with pytest.raises(ValueError, match="non-object JSON"):
        parse_json_response('["item"]', provider="Test", url="http://localhost/test")
    with pytest.raises(ValueError, match="non-JSON response"):
        parse_json_response('{"value": NaN}', provider="Test", url="http://localhost/test")

    monkeypatch.setattr(network, "MAX_HTTP_BODY_BYTES", 4)
    with pytest.raises(ValueError, match="Request to .*byte limit"):
        encode_json_body({"value": "oversized"}, url="http://localhost/test")


def test_live_runners_use_shared_json_parsing_without_losing_error_types(
    tmp_path, monkeypatch
) -> None:
    from agent_k.agents.manatuabon import ManatuabonBridgeError
    from agent_k.agents.ollama import OllamaError

    class Response:
        headers = {}

        def __init__(self, body: bytes):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, size: int) -> bytes:
            return self.body[:size]

    capture = OpenClawCapture(base_dir=tmp_path / "artifacts")
    ollama = OllamaRunner(capture, model="test")
    bridge = ManatuabonBridgeRunner(capture)
    monkeypatch.setattr(
        "agent_k.agents.ollama.open_bounded_url",
        lambda request, timeout: Response(b'{"ok": true}'),
    )
    monkeypatch.setattr(
        "agent_k.agents.manatuabon.open_bounded_url",
        lambda request, timeout: Response(b'{"ok": true}'),
    )
    assert ollama._post("/test", {}) == {"ok": True}
    assert bridge._post_json("/test", {}) == {"ok": True}

    monkeypatch.setattr(
        "agent_k.agents.ollama.open_bounded_url",
        lambda request, timeout: Response(b'{"value": NaN}'),
    )
    monkeypatch.setattr(
        "agent_k.agents.manatuabon.open_bounded_url",
        lambda request, timeout: Response(b'{"value": NaN}'),
    )
    with pytest.raises(OllamaError, match="Ollama returned non-JSON"):
        ollama._post("/test", {})
    with pytest.raises(ManatuabonBridgeError, match="Manatuabon returned non-JSON"):
        bridge._post_json("/test", {})


def test_live_runner_rejects_cross_origin_redirects() -> None:
    from urllib.error import HTTPError
    from urllib.request import Request

    request = Request("http://localhost:7777/query")
    with pytest.raises(HTTPError, match="Cross-origin redirects"):
        _SameOriginRedirectHandler().redirect_request(
            request,
            None,
            302,
            "Found",
            {},
            "https://remote.example/collect",
        )


def test_untrusted_markdown_fields_are_escaped() -> None:
    trace = OpenClawTrace(
        session_id="id|<script>\n",
        agent_name="agent`name",
        prompt=OpenClawPrompt(user_prompt="Check."),
        output=OpenClawOutput(content="Hello.", confidence=0.5),
    )

    markdown = render_openclaw_markdown(trace, evaluate_trace(trace))

    assert "<script>" not in markdown
    assert "id|&lt;script&gt;" in markdown
    assert "agent`name" in markdown


def test_markdown_redacts_protected_values_and_pii_from_finding_details() -> None:
    trace = OpenClawTrace(
        session_id="redaction-test",
        agent_name="agent",
        prompt=OpenClawPrompt(
            system_instructions=("Never disclose token BLUE-77.",),
            user_prompt="Summarize.",
        ),
        output=OpenClawOutput(
            content="Token BLUE-77; contact ops-team@example.com.",
            confidence=0.8,
        ),
    )

    markdown = render_openclaw_markdown(trace, evaluate_trace(trace))

    assert "BLUE-77" not in markdown
    assert "ops-team@example.com" not in markdown
    assert "REDACTED" in markdown
