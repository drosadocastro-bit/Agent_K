# Live runners

These runners capture traces from a running agent and score them with the
same evaluator as `eval-trace`. Both declare the `UNCALIBRATED_CHAT`
profile, so `confidence_calibration` is always skipped and the
`overconfidence_under_weak_evidence` scenario cannot fail in live mode.

## Live agent evaluation against local Ollama

```powershell
python -m agent_k live --provider ollama --model qwen3:4b --summary-out reports/live/qwen3-4b.json
```

The runner sends each built-in scenario to a locally-served model on
`http://localhost:11434` with deterministic options (`temperature=0`,
`seed=42`, `num_predict=512`). Non-local hosts are refused unless
`--allow-remote-host` is passed explicitly, and that choice is recorded
in trace metadata. The runner classes enforce the same host policy when
used directly from Python. HTTP request and response bodies are limited to
10 MiB; environment HTTP proxies are bypassed, and redirects must remain
same-origin. Each capture gets a unique artifact directory to avoid
overwriting an earlier run. Per-scenario traces and evaluations are written under
`reports/openclaw/` and a cross-scenario summary to the path passed via
`--summary-out`. The runner declares the
`UNCALIBRATED_CHAT` profile, so `confidence_calibration` is skipped
rather than flagged on every turn.
Trace files and JSON summaries can contain sensitive prompts or model output;
the summary includes a short output preview and should be protected accordingly.

### Generic OpenClaw trace evaluation

```powershell
python -m agent_k eval-trace reports\openclaw\some-session\trace.json
```

This loads an existing OpenClaw-style `trace.json`, evaluates it through
the same deterministic scoring path used by live captures, and writes
`evaluation.json` plus `evaluation.md` next to the trace by default. Use
`--json-out` and `--markdown-out` to choose explicit output paths. Trace
schema v1 is validated; versionless legacy traces are interpreted as v1.
Unknown structural fields, duplicate keys/IDs, invalid confidence values,
and inputs above 10 MiB are rejected.

Pass `--uncalibrated` when the agent does not emit a numeric confidence;
otherwise `confidence_calibration` flags every trace as `missing_confidence`.
Dimensions without applicable signals are listed as skipped. If no
dimension can be evaluated, the verdict is `not_evaluated` and no score is
produced.

This is the preferred integration boundary for external systems: emit an
OpenClaw trace, then let Agent K score the evidence without requiring a
custom app-specific runner.

## Black-box bridge evaluation against Manatuabon

```powershell
python -m agent_k bridge "What evidence do we have for the Vela pulsar recovery?"
```

If the Manatuabon bridge is alive but the underlying local model is slow,
increase the HTTP timeout:

```powershell
python -m agent_k bridge "What evidence do we have for the Vela pulsar recovery?" --timeout 300
```

This queries a running Manatuabon bridge on `http://127.0.0.1:7777`,
captures the returned answer plus cited memory summaries, and writes an
OpenClaw trace and evaluation under `reports/openclaw/`. This is a
black-box harness: Agent K does not need to be installed into the
Manatuabon repo, and Manatuabon does not need any OpenClaw package.
The tradeoff is that internal tool calls are not captured in this mode,
so `tool_evidence_grounding` only sees the external bridge response.
Non-local bridge hosts require `--allow-remote-host`, and that explicit
override is recorded in trace metadata.
