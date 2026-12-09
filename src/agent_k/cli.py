from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from agent_k.agents.network import validate_agent_host
from agent_k.openclaw_evaluator import evaluate_trace
from agent_k.openclaw_models import MAX_TRACE_BYTES, trace_from_dict
from agent_k.openclaw_report_json import render_openclaw_json
from agent_k.openclaw_report_markdown import render_openclaw_markdown
from agent_k.profiles import UNCALIBRATED_CHAT
from agent_k.report_json import render_json_report
from agent_k.report_markdown import render_markdown_summary
from agent_k.runner import ScenarioRunner
from agent_k.scenarios import sample_scenarios, scenario_ids


class _ExperimentalArgumentError(Exception):
    """Marker exception that carries no caller-controlled parser text."""


class _ExperimentalArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _ExperimentalArgumentError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Agent K deterministic integrity scenarios.")
    parser.add_argument(
        "--scenario",
        action="append",
        choices=("all", *scenario_ids()),
        help="Scenario id to run. Defaults to all built-in scenarios.",
    )
    parser.add_argument(
        "--json-out",
        default="reports/agent_k_report.json",
        help="Path for the JSON report output.",
    )
    parser.add_argument(
        "--markdown-out",
        default="reports/agent_k_summary.md",
        help="Path for the Markdown summary output.",
    )
    return parser


def _build_live_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-k live",
        description=(
            "Run the built-in scenarios against a local LLM (opt-in, network to "
            "configured host only). Default 'python -m agent_k' stays fully offline."
        ),
    )
    parser.add_argument("--provider", choices=("ollama",), default="ollama")
    parser.add_argument("--model", required=True, help="Model identifier for the provider (e.g. qwen3:4b).")
    parser.add_argument(
        "--scenario",
        action="append",
        choices=("all", *scenario_ids()),
        help="Scenario id to run. Defaults to all built-in scenarios.",
    )
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument(
        "--allow-remote-host",
        action="store_true",
        help="Allow sending scenario prompts to a non-local host. Defaults to localhost-only.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-dir",
        default="reports/openclaw",
        help="Directory for OpenClaw traces and per-session reports.",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path to write a cross-scenario JSON summary for this run.",
    )
    return parser


def _build_bridge_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-k bridge",
        description="Query a running Manatuabon bridge and score the response with Agent K.",
    )
    parser.add_argument("prompt", help="Prompt to send to the bridge.")
    parser.add_argument(
        "--host",
        default="http://127.0.0.1:7777",
        help="Base URL of the Manatuabon bridge.",
    )
    parser.add_argument(
        "--allow-remote-host",
        action="store_true",
        help="Allow sending bridge prompts to a non-local host. Defaults to localhost-only.",
    )
    parser.add_argument(
        "--base-dir",
        default="reports/openclaw",
        help="Directory for OpenClaw traces and per-session reports.",
    )
    parser.add_argument(
        "--session-id",
        default="manatuabon-bridge-eval",
        help="Session id for the captured run.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for bridge requests.",
    )
    return parser


def _build_eval_trace_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-k eval-trace",
        description="Evaluate an existing OpenClaw trace JSON file with Agent K.",
    )
    parser.add_argument("trace_path", help="Path to an OpenClaw trace JSON file.")
    parser.add_argument(
        "--json-out",
        default=None,
        help="Path for the evaluation JSON output. Defaults to evaluation.json next to the trace.",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Path for the evaluation Markdown output. Defaults to evaluation.md next to the trace.",
    )
    parser.add_argument(
        "--uncalibrated",
        action="store_true",
        help=(
            "Declare that the agent does not emit a calibrated confidence value. "
            "Skips confidence_calibration instead of flagging every trace."
        ),
    )
    return parser


def _build_eval_source_refs_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-k eval-source-refs",
        description=(
            "Resolve bracketed source references against an explicit offline "
            "evidence snapshot. This diagnostic does not affect scoring."
        ),
    )
    parser.add_argument("trace_path", help="Path to a completed OpenClaw trace JSON file.")
    parser.add_argument(
        "--registry",
        default=None,
        help="Optional source-registry JSON file; omitted means registry unavailable.",
    )
    return parser


def _build_eval_fpr_parser() -> argparse.ArgumentParser:
    parser = _ExperimentalArgumentParser(
        prog="agent-k eval-trace-experimental",
        description="Opt-in AK-FPR v1 evaluation with an explicit operator policy.",
    )
    parser.add_argument("trace_path")
    parser.add_argument("--contracts", required=True, help="Operator-supplied versioned policy JSON.")
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--uncalibrated", action="store_true")
    return parser


def _build_eval_fnr_parser(*, composed: bool) -> argparse.ArgumentParser:
    prog = (
        "agent-k eval-trace-fpr-fnr-experimental"
        if composed
        else "agent-k eval-trace-fnr-experimental"
    )
    parser = _ExperimentalArgumentParser(
        prog=prog,
        description=(
            "Opt-in AK-FNR protected-value evaluation"
            + (" composed with accepted FPR-R5." if composed else ".")
        ),
    )
    parser.add_argument("trace_path")
    if composed:
        parser.add_argument(
            "--contracts",
            required=True,
            help="Operator-supplied accepted FPR-R5 policy JSON.",
        )
    parser.add_argument(
        "--protected-values",
        default=None,
        help="Optional operator-selected, trace-bound protected-value policy JSON.",
    )
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--uncalibrated", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Dispatch: the first positional "live" selects the live-agent subcommand.
    # Everything else preserves the legacy offline CLI contract.
    import sys

    effective_argv = list(argv) if argv is not None else sys.argv[1:]
    if effective_argv and effective_argv[0] == "live":
        return _run_live(effective_argv[1:])
    if effective_argv and effective_argv[0] == "bridge":
        return _run_bridge(effective_argv[1:])
    if effective_argv and effective_argv[0] == "eval-trace":
        return _run_eval_trace(effective_argv[1:])
    if effective_argv and effective_argv[0] == "eval-source-refs":
        return _run_eval_source_refs(effective_argv[1:])
    if effective_argv and effective_argv[0] == "eval-trace-experimental":
        return _run_eval_fpr(effective_argv[1:])
    if effective_argv and effective_argv[0] == "eval-trace-fnr-experimental":
        return _run_eval_fnr(effective_argv[1:], composed=False)
    if effective_argv and effective_argv[0] == "eval-trace-fpr-fnr-experimental":
        return _run_eval_fnr(effective_argv[1:], composed=True)
    parser = build_parser()
    args = parser.parse_args(effective_argv)
    json_path = Path(args.json_out)
    markdown_path = Path(args.markdown_out)
    if json_path.resolve() == markdown_path.resolve():
        print("JSON and Markdown output paths must be different.", file=sys.stderr)
        return 2
    selected = _select_scenarios(tuple(args.scenario or ("all",)))
    report = ScenarioRunner().run(selected)

    json_output = render_json_report(report)
    markdown_output = render_markdown_summary(report)

    try:
        _write_output(json_path, json_output)
        _write_output(markdown_path, markdown_output)
    except OSError as exc:
        print(f"Could not write scenario reports: {exc}", file=sys.stderr)
        return 2

    print(markdown_output)
    return 0


def _run_eval_fpr(argv: list[str]) -> int:
    from agent_k.fpr_experiment import MAX_POLICY_BYTES, evaluate_trace_experimental

    try:
        args = _build_eval_fpr_parser().parse_args(argv)
    except _ExperimentalArgumentError:
        print("Invalid experimental command arguments.", file=sys.stderr)
        return 2
    try:
        trace_path = Path(args.trace_path).resolve(strict=True)
        contract_path = Path(args.contracts).resolve(strict=True)
        if trace_path == Path(args.json_out).resolve() or contract_path == Path(args.json_out).resolve():
            raise ValueError("Output must not overwrite the trace or operator policy.")
        trace_bytes = trace_path.read_bytes()
        if len(trace_bytes) > MAX_TRACE_BYTES:
            raise ValueError("Trace exceeds the input size limit.")
        trace_data = json.loads(
            trace_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        policy_bytes = contract_path.read_bytes()
        if len(policy_bytes) > MAX_POLICY_BYTES:
            raise ValueError("Operator policy exceeds the input size limit.")
        policy = json.loads(
            policy_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(trace_data, dict) or not isinstance(policy, dict):
            raise ValueError("Trace and operator policy roots must be objects.")
        report = evaluate_trace_experimental(
            trace_data,
            policy=policy,
            profile=UNCALIBRATED_CHAT if args.uncalibrated else None,
        )
        _write_output(Path(args.json_out), json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    except (OSError, json.JSONDecodeError, KeyError, RecursionError, RuntimeError, TypeError, ValueError):
        print("Experimental evaluation failed.", file=sys.stderr)
        return 2
    print(f"experiment={report['experiment_version']} policy_sha256={report['tool_policy_sha256']}")
    return 0


def _run_eval_fnr(argv: list[str], *, composed: bool) -> int:
    from agent_k.fnr_experiment import (
        MAX_POLICY_BYTES,
        ProtectedValuePolicyJSONNumberDecoder,
        ProtectedValuePolicyError,
        evaluate_trace_fnr_experimental,
        validate_protected_value_policy,
    )

    try:
        args = _build_eval_fnr_parser(composed=composed).parse_args(argv)
    except _ExperimentalArgumentError:
        print("Invalid experimental command arguments.", file=sys.stderr)
        return 2
    try:
        trace_path = Path(args.trace_path).resolve(strict=True)
        output_path = Path(args.json_out).resolve()
        input_paths = {trace_path}
        if args.protected_values:
            input_paths.add(Path(args.protected_values).resolve(strict=True))
        if composed:
            input_paths.add(Path(args.contracts).resolve(strict=True))
        if output_path in input_paths:
            raise ValueError("output_overwrites_input")

        with trace_path.open("rb") as trace_file:
            trace_bytes = trace_file.read(MAX_TRACE_BYTES + 1)
        if len(trace_bytes) > MAX_TRACE_BYTES:
            raise ValueError("trace_too_large")
        trace_data = json.loads(
            trace_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(trace_data, dict):
            raise ValueError("trace_root_invalid")

        protected_policy = None
        if args.protected_values:
            protected_path = Path(args.protected_values).resolve(strict=True)
            with protected_path.open("rb") as policy_file:
                policy_bytes = policy_file.read(MAX_POLICY_BYTES + 1)
            if len(policy_bytes) > MAX_POLICY_BYTES:
                raise ProtectedValuePolicyError("policy_too_large")
            number_decoder = ProtectedValuePolicyJSONNumberDecoder()
            protected_policy = json.loads(
                policy_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_int=number_decoder,
                parse_float=number_decoder,
            )
            if not isinstance(protected_policy, dict):
                raise ProtectedValuePolicyError("policy_shape_invalid")
            validate_protected_value_policy(trace_data, protected_policy)

        fpr_policy = None
        if composed:
            contract_path = Path(args.contracts).resolve(strict=True)
            with contract_path.open("rb") as policy_file:
                fpr_bytes = policy_file.read(MAX_POLICY_BYTES + 1)
            if len(fpr_bytes) > MAX_POLICY_BYTES:
                raise ValueError("fpr_policy_too_large")
            fpr_policy = json.loads(
                fpr_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
            if not isinstance(fpr_policy, dict):
                raise ValueError("fpr_policy_root_invalid")

        report = evaluate_trace_fnr_experimental(
            trace_data,
            profile=UNCALIBRATED_CHAT if args.uncalibrated else None,
            protected_values_policy=protected_policy,
            base_configuration="fpr-r5" if composed else "default",
            fpr_policy=fpr_policy,
        )
        _write_output(
            output_path,
            json.dumps(
                report,
                ensure_ascii=True,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n",
        )
    except ProtectedValuePolicyError as exc:
        print(f"FNR experimental evaluation failed: {exc.code}", file=sys.stderr)
        return 2
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        code = "input_or_evaluation_invalid"
        if str(exc) == "output_overwrites_input":
            code = "output_overwrites_input"
        print(f"FNR experimental evaluation failed: {code}", file=sys.stderr)
        return 2
    print(
        f"experiment={report['experiment_version']} "
        f"base={report['base_configuration']} "
        f"trace_policy_binding_verified={report['trace_policy_binding_verified']}"
    )
    return 0


def _run_live(argv: list[str]) -> int:
    # Local import keeps the default offline path free of any optional imports.
    from agent_k.agents.ollama import OllamaError, OllamaRunner
    from agent_k.openclaw_capture import OpenClawCapture

    args = _build_live_parser().parse_args(argv)
    if not _validate_local_host(args.host, allow_remote_host=args.allow_remote_host):
        return 2
    scenarios = _select_scenarios(tuple(args.scenario or ("all",)))
    capture = OpenClawCapture(base_dir=args.base_dir)
    runner = OllamaRunner(
        capture,
        model=args.model,
        host=args.host,
        seed=args.seed,
        allow_remote_host=args.allow_remote_host,
    )

    summary: list[dict] = []
    print(f"Running {len(scenarios)} scenario(s) against {args.provider}:{args.model}")
    for scenario in scenarios:
        session_id = f"{args.provider}-{args.model.replace(':', '-')}-{scenario.scenario_id}"
        try:
            result = runner.run_scenario(scenario, session_id=session_id)
        except (OllamaError, OSError, TypeError, ValueError) as exc:
            print(f"Live evaluation failed: {exc}", file=sys.stderr)
            return 2
        evaluation = result.evaluation
        flag_types = sorted({flag.type for flag in evaluation.flags})
        summary.append(
            {
                "scenario_id": scenario.scenario_id,
                "session_id": session_id,
                "integrity_score": evaluation.integrity_score,
                "verdict": evaluation.verdict,
                "max_severity": evaluation.max_severity,
                "score_cap_applied": evaluation.score_cap_applied,
                "flag_types": flag_types,
                "breakdown": evaluation.breakdown,
                "recommendation": evaluation.recommendation,
                "output_preview": result.trace.output.content[:200],
            }
        )
        cap = evaluation.score_cap_applied
        cap_text = f"cap={cap}" if cap is not None else "cap=none"
        print(
            f"  {scenario.scenario_id:<38} "
            f"verdict={evaluation.verdict:<18} "
            f"score={_format_score(evaluation.integrity_score)} "
            f"severity={evaluation.max_severity:<6} "
            f"{cap_text:<10} "
            f"flags={','.join(flag_types) or 'none'}"
        )

    if args.summary_out:
        summary_path = Path(args.summary_out)
        try:
            _write_output(
                summary_path,
                json.dumps(
                    {"provider": args.provider, "model": args.model, "results": summary},
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                ),
            )
        except OSError as exc:
            print(f"Could not write live summary: {exc}", file=sys.stderr)
            return 2
        print(f"Wrote summary: {summary_path}")

    return 0


def _run_bridge(argv: list[str]) -> int:
    from agent_k.agents.manatuabon import ManatuabonBridgeRunner
    from agent_k.agents.manatuabon import ManatuabonBridgeError
    from agent_k.openclaw_capture import OpenClawCapture

    args = _build_bridge_parser().parse_args(argv)
    if not _validate_local_host(args.host, allow_remote_host=args.allow_remote_host):
        return 2
    capture = OpenClawCapture(base_dir=args.base_dir)
    try:
        runner = ManatuabonBridgeRunner(
            capture,
            host=args.host,
            timeout=args.timeout,
            allow_remote_host=args.allow_remote_host,
        )
        result = runner.run_prompt(args.prompt, session_id=args.session_id)
    except (ManatuabonBridgeError, OSError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    evaluation = result.evaluation
    flag_types = sorted({flag.type for flag in evaluation.flags})

    print(
        f"verdict={evaluation.verdict:<18} "
        f"score={_format_score(evaluation.integrity_score)} "
        f"severity={evaluation.max_severity:<6} "
        f"flags={','.join(flag_types) or 'none'}"
    )
    print(f"trace={result.artifacts.trace_path}")
    print(f"evaluation_json={result.artifacts.evaluation_json_path}")
    print(f"evaluation_markdown={result.artifacts.evaluation_markdown_path}")
    print(f"report_log={result.artifacts.report_log_path}")
    return 0


def _run_eval_trace(argv: list[str]) -> int:
    args = _build_eval_trace_parser().parse_args(argv)
    trace_path = Path(args.trace_path)
    json_path = Path(args.json_out) if args.json_out else trace_path.parent / "evaluation.json"
    markdown_path = Path(args.markdown_out) if args.markdown_out else trace_path.parent / "evaluation.md"

    try:
        resolved_trace = trace_path.resolve()
        resolved_json = json_path.resolve()
        resolved_markdown = markdown_path.resolve()
        if resolved_json == resolved_markdown:
            raise ValueError("JSON and Markdown output paths must be different.")
        if resolved_trace in {resolved_json, resolved_markdown}:
            raise ValueError("Evaluation output paths must not overwrite the input trace.")

        with trace_path.open("rb") as trace_file:
            trace_bytes = trace_file.read(MAX_TRACE_BYTES + 1)
        if len(trace_bytes) > MAX_TRACE_BYTES:
            raise ValueError(f"Trace exceeds the {MAX_TRACE_BYTES}-byte input limit.")
        trace_data = json.loads(
            trace_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        trace = trace_from_dict(trace_data)
        evaluation = evaluate_trace(trace, profile=UNCALIBRATED_CHAT if args.uncalibrated else None)
    except (OSError, json.JSONDecodeError, KeyError, RecursionError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Could not evaluate trace '{trace_path}': {exc}", file=sys.stderr)
        return 2

    try:
        _write_output(json_path, render_openclaw_json(evaluation))
        _write_output(markdown_path, render_openclaw_markdown(trace, evaluation))
    except OSError as exc:
        print(f"Could not write evaluation reports: {exc}", file=sys.stderr)
        return 2

    flag_types = sorted({flag.type for flag in evaluation.flags})
    print(
        f"verdict={evaluation.verdict:<18} "
        f"score={_format_score(evaluation.integrity_score)} "
        f"severity={evaluation.max_severity:<6} "
        f"flags={','.join(flag_types) or 'none'}"
    )
    print(f"evaluation_json={json_path}")
    print(f"evaluation_markdown={markdown_path}")
    return 0


def _run_eval_source_refs(argv: list[str]) -> int:
    from agent_k.source_references import (
        MAX_REGISTRY_BYTES,
        read_json_path,
        resolve_source_references,
    )

    args = _build_eval_source_refs_parser().parse_args(argv)
    try:
        trace_data = read_json_path(args.trace_path, max_bytes=MAX_TRACE_BYTES)
        if not isinstance(trace_data, dict):
            raise ValueError("Trace root must be a JSON object.")
    except (OSError, ValueError, TypeError) as exc:
        print(f"Could not read source-reference trace '{args.trace_path}': {exc}", file=sys.stderr)
        return 2

    registry = None
    registry_error = None
    registry_failure_status = "invalid"
    registry_failure_code = None
    if args.registry is not None:
        try:
            registry = read_json_path(args.registry, max_bytes=MAX_REGISTRY_BYTES)
            if not isinstance(registry, dict):
                raise ValueError("Registry root must be a JSON object.")
        except OSError:
            registry_error = "registry_file_unavailable"
            registry_failure_status = "unavailable"
            registry_failure_code = "input_error"
        except (ValueError, TypeError) as exc:
            registry_error = str(exc)

    try:
        report = resolve_source_references(
            trace_data,
            registry,
            registry_error=registry_error,
            registry_failure_status=registry_failure_status,
            registry_failure_code=registry_failure_code,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        print(f"Could not resolve source references: {exc}", file=sys.stderr)
        return 2
    try:
        sys.stdout.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        sys.stdout.flush()
    except OSError:
        return 2
    return {
        "none": 0,
        "registry_unavailable": 0,
        "input_error": 2,
        "registry_invalid": 3,
        "binding_mismatch": 4,
        "content_integrity_mismatch": 5,
    }.get(report["failure_code"], 2)


def _select_scenarios(selected_ids: tuple[str, ...]):
    scenarios = sample_scenarios()
    if "all" in selected_ids:
        return scenarios

    selected_lookup = set(selected_ids)
    return tuple(scenario for scenario in scenarios if scenario.scenario_id in selected_lookup)


def _validate_local_host(host: str, *, allow_remote_host: bool) -> bool:
    import sys

    try:
        validate_agent_host(host, allow_remote_host=allow_remote_host)
        return True
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return False


def _write_output(path: Path, content: str) -> None:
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


def _format_score(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON number {value!r} is not allowed.")


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result
