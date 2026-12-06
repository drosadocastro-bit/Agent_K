"""Replay the accepted evaluator from Git and compare default output bytes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import contextlib
import io
import shutil
import base64
from io import BytesIO

from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.openclaw_report_json import render_openclaw_json
from agent_k.profiles import UNCALIBRATED_CHAT
from agent_k.cli import main as cli_main

BASELINE_COMMIT = "4399bd1cab53b7cb14342342a6c07e7d70b59e6c"
ROOT = Path(__file__).resolve().parents[1]
_BASELINE_SCRIPT = r"""
import base64, contextlib, io, json, sys, tempfile
from pathlib import Path
from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.openclaw_report_json import render_openclaw_json
from agent_k.profiles import UNCALIBRATED_CHAT
from agent_k.cli import main
cases=json.loads(sys.stdin.buffer.read())
out=[]
for case in cases:
    profile=UNCALIBRATED_CHAT if case["uncalibrated"] else None
    out.append(render_openclaw_json(evaluate_trace(case["trace"], profile=profile)))
cli=[]
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    for i, case in enumerate(cases):
        trace=root/f"trace-{i}.json"; jout=root/f"eval-{i}.json"; mout=root/f"eval-{i}.md"
        trace.write_text(json.dumps(case["trace"], ensure_ascii=False), encoding="utf-8")
        args=["eval-trace", str(trace), "--json-out", str(jout), "--markdown-out", str(mout)]
        if case["uncalibrated"]: args.append("--uncalibrated")
        with contextlib.redirect_stdout(io.StringIO()):
            if main(args) != 0: raise SystemExit(2)
        cli.append([base64.b64encode(jout.read_bytes()).decode("ascii"), base64.b64encode(mout.read_bytes()).decode("ascii")])
sys.stdout.write(json.dumps({"api":out,"cli":cli}, ensure_ascii=False, separators=(",", ":")))
"""


def _run(command: list[str], *, cwd: Path, env: dict[str, str], input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(
        command, cwd=cwd, env=env, input=input_bytes, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout


def check() -> None:
    cases_path = ROOT / "benchmarks" / "labeled_traces.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    input_bytes = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).encode()
    current = []
    current_cli = []
    with tempfile.TemporaryDirectory(prefix="agent-k-fpr-cli-") as temp_cli:
        cli_root = Path(temp_cli)
        for index, case in enumerate(cases):
            trace_path = cli_root / f"trace-{index}.json"
            json_path = cli_root / f"eval-{index}.json"
            markdown_path = cli_root / f"eval-{index}.md"
            trace_path.write_text(json.dumps(case["trace"], ensure_ascii=False), encoding="utf-8")
            args = [
                "eval-trace", str(trace_path), "--json-out", str(json_path),
                "--markdown-out", str(markdown_path),
            ]
            if case["uncalibrated"]:
                args.append("--uncalibrated")
            with contextlib.redirect_stdout(io.StringIO()):
                if cli_main(args) != 0:
                    raise RuntimeError("Default eval-trace CLI failed.")
            current_cli.append([
                base64.b64encode(json_path.read_bytes()).decode("ascii"),
                base64.b64encode(markdown_path.read_bytes()).decode("ascii"),
            ])
    for case in cases:
        profile = UNCALIBRATED_CHAT if case["uncalibrated"] else None
        current.append(render_openclaw_json(evaluate_trace(case["trace"], profile=profile)))
    current_bytes = json.dumps(
        {"api": current, "cli": current_cli},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    with tempfile.TemporaryDirectory(prefix="agent-k-fpr-baseline-") as temp:
        baseline_root = Path(temp).resolve()
        archive = _run(
            ["git", "archive", "--format=tar", BASELINE_COMMIT],
            cwd=ROOT,
            env=os.environ.copy(),
        )
        with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tar:
            for member in tar.getmembers():
                target = (baseline_root / member.name).resolve()
                if not target.is_relative_to(baseline_root):
                    raise ValueError("Historical archive contains an unsafe path.")
                if member.issym() or member.islnk():
                    raise ValueError("Historical archive contains a link.")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = tar.extractfile(member)
                    if source is None:
                        raise ValueError("Could not read historical archive member.")
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                else:
                    raise ValueError("Historical archive contains an unsupported member.")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(baseline_root / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        baseline_output = _run(
            [sys.executable, "-S", "-c", _BASELINE_SCRIPT],
            cwd=baseline_root,
            env=env,
            input_bytes=input_bytes,
        )
        if baseline_output != current_bytes:
            raise ValueError("Default evaluator or eval-trace CLI output differs from the accepted baseline.")
        env["PYTHONPATH"] = str(baseline_root / "src")
        replay = _run(
            [sys.executable, "-S", "benchmarks/measure_accuracy.py", "--check"],
            cwd=baseline_root,
            env=env,
        )
        if b"Benchmark results match results.json." not in replay:
            raise ValueError("Frozen historical benchmark did not reproduce results.json.")
    print(f"Frozen evaluator and eval-trace CLI byte-equivalence passed for {len(cases)} traces at {BASELINE_COMMIT}.")


def main() -> int:
    try:
        check()
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        print(f"Frozen historical replay failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
