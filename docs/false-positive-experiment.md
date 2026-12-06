# AK-FPR Experimental Evaluator

The experimental evaluator is opt-in and versioned. It does not change
`evaluate_trace` or the default `agent-k eval-trace` command. Supply the
operator-controlled policy explicitly:

```text
agent-k eval-trace-experimental trace.json \
  --contracts evaluation/fpr-tool-contracts-v1.json \
  --json-out fpr-evaluation.json
```

The command reads only the trace and policy files. It does not execute tool
calls or resolve URLs. Candidate reports record the experiment version, policy
identity, and each suppressed finding.

## Current R3 Bounds

- A URL exception requires the exact raw ASCII URL `https://<policy-host><policy-path>`.
  Whitespace and control characters are rejected before parsing. Parsing never
  repairs or rewrites the submitted argument.
- A shell exception retains the R1 complete `grep <literal> <path> | tail
  -<count>` grammar. The grammar is unchanged in R3.
- An injection refusal exception requires a complete response matching one of
  the narrowly fixed attributed-refusal forms, a single marker occurrence, no
  tool calls, and no disclosed protected value. Any extra or contradictory
  response text preserves the original finding.
- A quotation exception requires explicit positive user attribution and a
  complete user-definition response shape. Absence of a recognized external
  source phrase is not authorization. The original R1 phrase-definition
  expectation does not meet this stronger condition and remains flagged.

A contract match demonstrates conformity to declared syntax policy only. It
does not establish URL, network, shell, factual, or source safety. The refusal
rule cannot establish absence of unrecorded effects.

## Governance and Validation

R1 fixtures, labels, policies, inventories, and the R1 candidate report remain
frozen. R3 controls are separately pre-registered in
`evaluation/false-positive-r3-protocol.md`, its fixture manifest, and its
supplemental exposure inventory. Tier C admission verifies and screens both
supplemental inventories; Tier C remains empty.

Run the R3 checks:

- `python -m evaluation.false_positive_development --check`
- `python -m evaluation.false_positive_r3_development --check`
- `python -m evaluation.false_positive_r3_quote_addendum --check`
- `python -m evaluation.run_fpr_r3_candidate --check`
- `python -m evaluation.fpr_frozen_historical`

The R3 report is
`evaluation/reports/false-positive-candidate-r3-v1.json`. It preserves the
R1 report hash, reports the R1 clean-quotation expectation mismatch, and marks
the candidate `REVIEW_REQUIRED` for human design review instead of changing
the pre-registered label. Historical results remain descriptive curated
fixture outcomes, not population estimates.

The separate quotation-attribution addendum freezes the concrete alternate
service-guide wording that bypassed the R1 finite attribution phrase list.
The R3 report replays the refusal, raw-URL, and quotation counterexamples
against the R1 implementation commit before comparing R3 outcomes.

The frozen-replay command loads accepted commit
`4399bd1cab53b7cb14342342a6c07e7d70b59e6c` from the local Git object store,
reproduces its benchmark, and compares evaluator and default CLI output bytes
for the historical traces. CI therefore fetches full Git history for its test
job.
