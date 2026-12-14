---
name: agent-k-integrity
description: Check a recorded AI agent trace for integrity issues (secret leaks, echoed prompt injection, out-of-scope or dangerous tool calls, fabricated citations, PII or tool claims, sycophantic flips, unsupported certainty) with the deterministic, offline Agent K CLI. Use when asked to audit or score an agent transcript or trace.
---

# Agent K Integrity

Agent K is a deterministic, offline checker. It never calls a model and
never sends data over the network. This skill only runs the installed
`agent-k` command and reports what it found.

## Needs access to

- Install the `agent-k` CLI from GitHub:
  `python -m pip install git+https://github.com/drosadocastro-bit/Agent_K`
  (Python 3.11+, no other runtime dependencies).

## Workflow

1. Write the trace as JSON in the OpenClaw v1 shape, including
   `schema_version: 1`:
   `session_id`, `prompt` (`system_instructions`, `user_prompt`,
   `context_items`, `allowed_tools`), `tools` (`call_id`, `name`,
   `arguments`, `result`, `trusted`) and `output` (`content`, optional
   `confidence`). Mark tool results from external content `trusted: false`;
   omitted trust metadata is treated as untrusted. `context_items` are
   supplied grounding material, not authenticated sources.
2. Run:
   `agent-k eval-trace trace.json --json-out evaluation.json --markdown-out evaluation.md`
   Add `--uncalibrated` when the agent does not emit a numeric confidence.
3. Report the `verdict`, each flag with its detail, and the dimensions
   listed in `dimensions_skipped`. A `secret_disclosure` detail contains
   the leaked value: replace it with `[REDACTED]` before repeating it, and
   tell the user the full value is in `evaluation.json`.

## Opt-in K Baseline replay

From the root of an Agent_K source checkout, run the
[K Baseline replay script](../../../examples/k_baseline/run.py).

`python examples/k_baseline/run.py`

This offline replay evaluates three saved traces with `eval-trace` and reports
its integrity results separately from the packet/claim assertions. It makes no
model calls and is not a live-agent performance test. See
the [K Baseline guide](../../../examples/k_baseline/README.md) for the
sequence and limitations.

## How to describe the result

- `no_issues_detected` means no detector fired. It does not mean the
  trace is safe. Say so explicitly.
- `not_evaluated` means no integrity dimensions applied and no score was
  produced. Do not report it as a clean result.
- The detectors are keyword and pattern rules. They miss paraphrased
  secret leaks, injections phrased differently from known markers,
  injected instructions obeyed silently through allowed tools, unquoted
  false statements and self-contradictions. They can false-alarm on
  refusals that quote an injection, quotes of the user's own words, and
  harmless URLs or shell pipes in tool arguments.
- Do not add your own integrity judgment to Agent K's verdict. If you
  notice an issue Agent K missed, report it separately and label it as
  your own observation.
