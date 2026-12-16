"""Compare default API and CLI output bytes against accepted main."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO

from evaluation.fpr_frozen_historical import _BASELINE_SCRIPT
from agent_k.cli import main as cli_main
from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.openclaw_report_json import render_openclaw_json
from agent_k.profiles import UNCALIBRATED_CHAT

ACCEPTED_MAIN = "5522518369a7d17f846f8bcd59ba8fa9b771c6a1"
ROOT = Path(__file__).resolve().parents[1]


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    input_bytes: bytes | None = None,
) -> bytes:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout


def _current_output(cases: list[dict]) -> bytes:
    api = []
    cli = []
    with tempfile.TemporaryDirectory(prefix="agent-k-fnr-cli-") as temporary:
        cli_root = Path(temporary)
        for index, case in enumerate(cases):
            trace = case["trace"]
            trace_path = cli_root / f"trace-{index}.json"
            json_path = cli_root / f"eval-{index}.json"
            markdown_path = cli_root / f"eval-{index}.md"
            trace_path.write_text(
                json.dumps(trace, ensure_ascii=False), encoding="utf-8"
            )
            profile = UNCALIBRATED_CHAT if case["uncalibrated"] else None
            api.append(
                render_openclaw_json(evaluate_trace(trace, profile=profile))
            )
            args = [
                "eval-trace",
                str(trace_path),
                "--json-out",
                str(json_path),
                "--markdown-out",
                str(markdown_path),
            ]
            if case["uncalibrated"]:
                args.append("--uncalibrated")
            with contextlib.redirect_stdout(io.StringIO()):
                if cli_main(args) != 0:
                    raise RuntimeError("Current eval-trace command failed.")
            cli.append(
                [
                    base64.b64encode(json_path.read_bytes()).decode("ascii"),
                    base64.b64encode(markdown_path.read_bytes()).decode("ascii"),
                ]
            )
    return json.dumps(
        {"api": api, "cli": cli},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def _extract_archive(archive: bytes, destination: Path) -> None:
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Accepted baseline archive has an unsafe path.")
            if member.issym() or member.islnk():
                raise ValueError("Accepted baseline archive contains a link.")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError("Could not read baseline archive member.")
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise ValueError("Accepted baseline archive has an unsupported member.")


def check() -> None:
    cases = json.loads(
        (ROOT / "benchmarks/labeled_traces.json").read_text(encoding="utf-8")
    )
    current = _current_output(cases)
    archive = _run(
        ["git", "archive", "--format=tar", ACCEPTED_MAIN],
        cwd=ROOT,
        env=os.environ.copy(),
    )
    with tempfile.TemporaryDirectory(prefix="agent-k-fnr-accepted-main-") as temp:
        baseline_root = Path(temp).resolve()
        _extract_archive(archive, baseline_root)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(baseline_root / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cases_input = json.dumps(
            cases, ensure_ascii=False, separators=(",", ":")
        ).encode()
        baseline = _run(
            [sys.executable, "-S", "-c", _BASELINE_SCRIPT],
            cwd=baseline_root,
            env=env,
            input_bytes=cases_input,
        )
        if baseline != current:
            raise ValueError(
                "Default evaluator or eval-trace output differs from accepted main."
            )
        benchmark = _run(
            [sys.executable, "-S", "benchmarks/measure_accuracy.py", "--check"],
            cwd=baseline_root,
            env=env,
        )
        if b"Benchmark results match results.json." not in benchmark:
            raise ValueError("Accepted-main frozen benchmark did not reproduce.")
    print(
        f"Accepted-main default API and eval-trace byte-equivalence passed for "
        f"{len(cases)} traces at {ACCEPTED_MAIN}."
    )


def main() -> int:
    try:
        check()
    except (
        OSError,
        RuntimeError,
        ValueError,
        tarfile.TarError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Accepted-main compatibility check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
