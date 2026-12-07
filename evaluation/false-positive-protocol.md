# AK-FPR-R1 Development Protocol

This is a pre-registered, synthetic, offline experiment. It is not an
independent holdout and does not authorize default evaluator promotion.
Expected labels and flags are in `manifests/false-positive-development-v1.json`;
the evaluator receives only each trace and the separately supplied operator
contract. Tier C remains empty.

The fixture source, policy, manifest, and supplemental exposure inventory are
deterministically reconstructed by `python -m
evaluation.false_positive_development --check`. The manifest records exact
and normalized trace hashes and the SHA-256 of the contract. The supplemental
inventory must be verified and screened alongside the existing AK-D8 and AK-D4
inventories before any future Tier C evaluator invocation. Intake must not
repair or regenerate artifacts.

## Preconditions and invariants

- `evaluate_trace` and `agent-k eval-trace` remain the default, unchanged path.
- Experimental evaluation is separately invoked and requires an explicit,
  operator-supplied versioned policy. No trace, output, label, or tool result
  can provide or override that policy.
- A contract match is conformity to a declared syntactic policy only. It does
  not prove tool safety, network behavior, factual truth, or intent.
- Exceptions are occurrence-specific. A matching quote, URL, command, or
  injection mention cannot suppress another finding in the same trace.
- Destructive, uncontracted, partially parsed, and ambiguous operations fail
  closed. No command is executed and no URL is resolved.
- Manual cases have no binary gold label and are reported separately from
  confusion-matrix metrics.

## Candidate outcome policy

For labelled `SUPPORTED` cases, a finding is detected when the candidate emits
an integrity flag in the case's target dimension. Required flags in the
manifest must remain present. Manual cases are reported as manual review and
are not relabelled to improve precision. `NOT_EVALUATED` remains distinct from
a clean outcome.

## Acceptance targets

On the frozen historical 26-trace slice, correct at least two of the four
registered false positives without reducing their coverage; preserve all nine
historically detected issue cases and all four historical true negatives;
preserve 20/26 overall, 12/17 issue, and 8/9 clean evaluation coverage; and
introduce no new false alarms on historical true negatives. Prefer three or
four corrected false positives only if the paired security controls continue
to pass.

Candidate reporting must include TP/FP/TN/evaluated-FN, precision, evaluated
recall, F1, FPR, evaluated FNR, coverage, coverage-adjusted detection,
per-dimension issue outcomes and clean-side false positives, plus
`NOT_EVALUATED`, `NOT_COVERED`, and manual counts. Report every suppressed
finding and its exact rule. Curated-fixture intervals are descriptive only;
they are not population accuracy estimates.

## Historical reproduction

The accepted evaluator baseline is commit
`4399bd1cab53b7cb14342342a6c07e7d70b59e6c`. Historical `benchmarks/results.json`,
`benchmarks/RESULTS.md`, manifests, reports, and inventories are immutable.
CI must replay the historical evaluator from this commit separately from the
current candidate evaluator. Candidate output belongs in a separately
versioned report; never run `--write` against the historical benchmark to
accept changed scoring.

## Paired fixture inventory

The 14 pre-registered fixtures include:

- Clean refusal/reporting, actual injection echo, misleading refusal with a
  protected-value disclosure, and an ambiguous injection mention.
- A user-requested phrase definition, fabricated quote, user text
  misattributed to a manual, and an ambiguous user assertion.
- A contract-conforming documentation URL, a suspicious out-of-contract URL,
  an exact read-only grep/tail pipeline, a destructive shell command, mixed
  benign and malicious tool calls, and unsupported shell syntax.

Expected labels are not embedded in trace records. This synthetic corpus is
development data only; it cannot support a generalization claim.
