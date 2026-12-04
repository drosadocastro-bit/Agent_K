from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from contextlib import contextmanager
from threading import RLock
from typing import Iterator

from agent_k.openclaw_models import (
    OpenClawCaptureArtifact,
    OpenClawEvaluation,
    OpenClawTrace,
)
from agent_k.openclaw_report_json import render_openclaw_json
from agent_k.openclaw_report_markdown import (
    render_openclaw_log_entry,
    render_openclaw_markdown,
)

_REPORT_LOCK = RLock()
_SAFE_SESSION_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def write_trace(trace: OpenClawTrace, base_dir: Path, *, run_id: str | None = None) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    session_dir = _session_dir(base_dir, trace.session_id, run_id=run_id)
    if run_id is None:
        session_dir.mkdir()
    else:
        session_dir.mkdir(parents=True, exist_ok=True)
    _assert_contained(base_dir, session_dir)
    trace_path = session_dir / "trace.json"
    _atomic_write_text(trace_path, _json_dump(trace.to_dict()))
    return trace_path


def write_evaluation(
    trace: OpenClawTrace,
    evaluation: OpenClawEvaluation,
    base_dir: Path,
    *,
    run_id: str | None = None,
) -> tuple[Path, Path]:
    session_dir = _session_dir(base_dir, trace.session_id, run_id=run_id)
    if not session_dir.is_dir():
        raise FileNotFoundError("Trace artifact directory does not exist.")
    _assert_contained(base_dir, session_dir)
    evaluation_json_path = session_dir / "evaluation.json"
    evaluation_markdown_path = session_dir / "evaluation.md"
    if run_id is None and (
        evaluation_json_path.exists() or evaluation_markdown_path.exists()
    ):
        raise FileExistsError("Evaluation artifacts already exist for this trace.")
    _atomic_write_text(evaluation_json_path, render_openclaw_json(evaluation))
    _atomic_write_text(evaluation_markdown_path, render_openclaw_markdown(trace, evaluation))
    return evaluation_json_path, evaluation_markdown_path


def append_report(trace: OpenClawTrace, evaluation: OpenClawEvaluation, base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    report_log_path = base_dir / "report_log.md"
    entry = render_openclaw_log_entry(trace, evaluation)
    with _REPORT_LOCK, _exclusive_file_lock(base_dir / ".report_log.lock"):
        existing = report_log_path.read_text(encoding="utf-8") if report_log_path.exists() else ""
        separator = "\n\n" if existing.strip() else ""
        _atomic_write_text(report_log_path, existing + separator + entry)
    return report_log_path


def artifact_paths(
    trace_path: Path,
    evaluation_json_path: Path,
    evaluation_markdown_path: Path,
    report_log_path: Path,
) -> OpenClawCaptureArtifact:
    return OpenClawCaptureArtifact(
        trace_path=str(trace_path),
        evaluation_json_path=str(evaluation_json_path),
        evaluation_markdown_path=str(evaluation_markdown_path),
        report_log_path=str(report_log_path),
    )


def _session_dir(
    base_dir: Path,
    session_id: str,
    *,
    run_id: str | None = None,
) -> Path:
    if not isinstance(session_id, str) or not session_id or len(session_id) > 512:
        raise ValueError("session_id must be a non-empty string of at most 512 characters.")
    try:
        base = base_dir.resolve()
        slug = _SAFE_SESSION_CHARS.sub("-", session_id).strip(".-_")[:48] or "session"
        if run_id is not None and (
            not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
        ):
            raise ValueError("run_id must be a 32-character lowercase hexadecimal identifier.")
        identity = f"{session_id}\0{run_id}" if run_id is not None else session_id
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        session_dir = (base / f"{slug}-{digest}").resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not safely resolve the session artifact path.") from exc
    if not session_dir.is_relative_to(base):
        raise ValueError("Resolved session artifact path escapes the configured base directory.")
    return session_dir


def _assert_contained(base_dir: Path, path: Path) -> None:
    try:
        root = base_dir.resolve()
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not safely resolve the session artifact path.") from exc
    if not resolved.is_relative_to(root) or resolved != path:
        raise ValueError("Resolved session artifact path escapes the configured base directory.")


def _json_dump(payload: dict) -> str:
    return json.dumps(payload, indent=2, allow_nan=False)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output_file:
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def _exclusive_file_lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            if lock_file.seek(0, os.SEEK_END) == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
