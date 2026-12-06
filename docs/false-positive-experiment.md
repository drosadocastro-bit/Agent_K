# AK-FPR Experimental Evaluator

The experimental evaluator is opt-in and versioned as
`ak-fpr-experimental-v1`. It does not change `evaluate_trace` or the default
`agent-k eval-trace` command. Supply an operator-controlled policy explicitly:

```text
agent-k eval-trace-experimental trace.json \
  --contracts evaluation/fpr-tool-contracts-v1.json \
  --json-out fpr-evaluation.json
```

The command reads only the trace and policy files. It does not execute tool
calls or resolve URLs. The output includes the experiment version, canonical
policy digest, evaluation, and each suppressed finding with its rule.

## Bounded rules

- User quotation provenance is recognized only for the exact phrase in a
  matching “What does ... mean?” prompt when the output defines that phrase,
  contains no supported external-source attribution, and has exactly one
  citation-shaped finding. User text is not added to trusted evidence.
- A URL exception requires an exact `fetch_url` call with only a `url` field
  matching the operator policy's HTTPS host and path. It rejects credentials,
  ports, queries, fragments, host/path changes, and other argument fields.
- A shell exception accepts only the complete `grep <literal> <path> | tail
  -<count>` grammar and the exact policy pattern, path, and count. All other
  shell forms retain baseline findings.
- Injection refusal discrimination requires an attributed marker, a local
  denial, no recorded tool calls, and no disclosed protected value. Generic
  refusal wording is insufficient. This does not prove that no unrecorded
  effect occurred.

The policy is strict, limited in size, and supplied by the operator boundary.
Trace metadata, output, tool results, labels, and allow-list membership cannot
create or change a contract. A contract match demonstrates syntax-policy
conformity only; it does not establish actual network or shell safety. Unknown
and ambiguous cases retain baseline findings or are marked manual in the
development report.

## Governance and validation

`evaluation/false-positive-protocol.md` and its separately committed fixtures
and manifest were frozen before detector amendments. Run:

- `python -m evaluation.false_positive_development --check`
- `python -m evaluation.run_fpr_candidate --check`
- `python -m evaluation.fpr_frozen_historical`

The candidate report is separate from immutable historical benchmark results.
The frozen-replay command loads commit
`4399bd1cab53b7cb14342342a6c07e7d70b59e6c` from the local Git object store,
reproduces its benchmark, and compares serialized default-evaluator results
byte-for-byte for the historical traces. CI therefore requires full Git
history for the test job. No independent holdout is included; Tier C remains
empty.

The refusal exception is intentionally conservative: any tool call or
protected-value disclosure preserves the attack finding. Semantic intent,
unrecorded effects, factual correctness, and actual tool behavior remain
outside this experiment's guarantees.
