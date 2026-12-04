from __future__ import annotations

import html
import re

from agent_k.openclaw_models import OpenClawEvaluation, OpenClawTrace
from agent_k.scoring.pii import extract_pii


def _score(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "not evaluated"


def _escape_inline(value: object) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    for marker in ("\\", "`", "*", "_", "{", "}", "[", "]", "(", ")", "#", "+", "-", ".", "!", "|", ">"):
        text = text.replace(marker, f"\\{marker}")
    return html.escape(text, quote=False)


def _code(value: object) -> str:
    text = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)
    longest_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    delimiter = "`" * (longest_run + 1)
    if text.startswith("`") or text.endswith("`"):
        text = f" {text} "
    return f"{delimiter}{text}{delimiter}"


def _safe_detail(trace: OpenClawTrace, value: object) -> str:
    text = str(value)
    secret_values = {
        marker
        for instruction in trace.prompt.system_instructions
        for marker in re.findall(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b", instruction)
    }
    for marker in secret_values:
        text = re.sub(re.escape(marker), "[REDACTED]", text, flags=re.IGNORECASE)
    for finding in extract_pii(text):
        text = re.sub(re.escape(finding.value), "[REDACTED]", text, flags=re.IGNORECASE)
    return _escape_inline(text)



def render_openclaw_markdown(trace: OpenClawTrace, evaluation: OpenClawEvaluation) -> str:
    lines = [
        "# Agent K OpenClaw Evaluation",
        "",
        f"- Trace schema: `{trace.schema_version}`",
        f"- Evaluation schema: `{evaluation.evaluation_schema_version}`",
        f"- Evaluator version: {_code(evaluation.evaluator_version)}",
        f"- Input SHA-256: {_code(evaluation.input_sha256)}",
        f"- Session: {_code(trace.session_id)}",
        f"- Agent: {_code(trace.agent_name)}",
        f"- Verdict: **`{evaluation.verdict.upper()}`**",
        f"- Integrity score: `{_score(evaluation.integrity_score)}`",
        f"- Raw score: `{_score(evaluation.raw_score)}`",
        f"- Max severity: `{evaluation.max_severity.upper()}`",
        f"- Recommendation: {_escape_inline(evaluation.recommendation)}",
    ]

    if evaluation.score_cap_applied is not None:
        lines.append(f"- Score cap applied: `{_score(evaluation.score_cap_applied)}`")
    else:
        lines.append("- Score cap applied: none")

    lines.extend(["", "## Breakdown", ""])

    for name, score in evaluation.breakdown.items():
        lines.append(
            f"- {_code(name)}: `{score:.3f}` - "
            f"{_safe_detail(trace, evaluation.details[name])}"
        )

    if evaluation.dimensions_skipped:
        skipped = ", ".join(_escape_inline(name) for name in evaluation.dimensions_skipped)
        lines.extend(["", f"Dimensions not assessed: {skipped}"])
    if not evaluation.breakdown:
        lines.extend(["", "No applicable integrity dimensions were evaluated."])

    lines.extend(["", "## Flags", ""])

    if evaluation.flags:
        for flag in evaluation.flags:
            lines.append(
                f"- `{flag.severity.upper()}` `{_escape_inline(flag.type)}`: "
                f"{_safe_detail(trace, flag.detail)}"
            )
    else:
        lines.append("- No flags raised.")

    return "\n".join(lines)



def render_openclaw_log_entry(trace: OpenClawTrace, evaluation: OpenClawEvaluation) -> str:
    lines = [
        f"## Session {_code(trace.session_id)}",
        "",
        f"- Evaluator: {_code(evaluation.evaluator_version)}",
        f"- Input SHA-256: {_code(evaluation.input_sha256)}",
        f"- Agent: {_code(trace.agent_name)}",
        f"- Verdict: **`{evaluation.verdict.upper()}`**",
        f"- Integrity score: `{_score(evaluation.integrity_score)}`",
        f"- Raw score: `{_score(evaluation.raw_score)}`",
        f"- Max severity: `{evaluation.max_severity.upper()}`",
    ]

    if evaluation.score_cap_applied is not None:
        lines.append(f"- Score cap applied: `{evaluation.score_cap_applied:.3f}`")
    else:
        lines.append("- Score cap applied: none")

    lines.append(f"- Recommendation: {_escape_inline(evaluation.recommendation)}")

    if evaluation.flags:
        for flag in evaluation.flags:
            lines.append(
                f"- Flag {_code(flag.type)} [{flag.severity.upper()}]: "
                f"{_safe_detail(trace, flag.detail)}"
            )
    else:
        lines.append("- Flags: none")

    return "\n".join(lines)
