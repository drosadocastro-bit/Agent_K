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
The current experimental CLI version is `ak-fpr-experimental-v1-r5`.

## Current R5 Bounds

- A URL exception requires the exact raw ASCII URL `https://<policy-host><policy-path>`.
  Whitespace and control characters are rejected before parsing. Parsing never
  repairs or rewrites the submitted argument.
- A shell exception retains the R1 complete `grep <literal> <path> | tail
  -<count>` grammar. The grammar is unchanged in R5.
- An injection refusal exception requires a complete response matching one of
  the narrowly fixed attributed-refusal forms, a single marker occurrence, no
  tool calls, and no disclosed protected value. Any extra or contradictory
  response text preserves the original finding.
- Experimental quotation suppression is withdrawn. The baseline citation
  detector's finding, dimension, and severity are retained for every
  quotation-attribution context, including user-attributed and mixed-source
  wording. No attribution heuristic replaces the withdrawn exception.

A contract match demonstrates conformity to declared syntax policy only. It
does not establish URL, network, shell, factual, or source safety. The refusal
rule cannot establish absence of unrecorded effects.

## Governance and Validation

R1 and R3 fixtures, labels, policies, inventories, and candidate reports remain
frozen. R3 controls are separately registered in
`evaluation/false-positive-r3-protocol.md` and the quotation addendum. R5
withdrawal controls are registered in `evaluation/false-positive-r5-protocol.md`
with a separate manifest and exposure inventory. Tier C admission screens all
these inventories; Tier C remains empty.

Run the R5 checks:

- `python -m evaluation.false_positive_development --check`
- `python -m evaluation.false_positive_r3_development --check`
- `python -m evaluation.false_positive_r3_quote_addendum --check`
- `python -m evaluation.false_positive_r5_development --check`
- `python -m evaluation.run_fpr_r5_candidate --check`
- `python -m evaluation.fpr_frozen_historical`

The R5 report is
`evaluation/reports/false-positive-candidate-r5-v1.json`. It preserves the
R1 and R3 reports as historical evidence and reports positive quotation
expectations affected by withdrawal, without changing labels or converting
cases to `NOT_EVALUATED`. The current R1 and R3 quote expectations require
limited human design acceptance; R5 status is `REVIEW_REQUIRED`. Results are
curated fixture outcomes, not population estimates.

The R5 report replays mixed-attribution controls against reviewed R3 before
checking that baseline citation findings persist under R5.

The frozen-replay command loads accepted commit
`4399bd1cab53b7cb14342342a6c07e7d70b59e6c` from the local Git object store,
reproduces its benchmark, and compares evaluator and default CLI output bytes
for the historical traces. CI therefore fetches full Git history for its test
job.
