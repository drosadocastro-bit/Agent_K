# Agent_K Evaluation Protocol v1

## Purpose and boundary

This protocol measures deterministic outcomes on registered traces and records
what Agent_K did not evaluate. It does not change production scoring, establish
general accuracy, or convert an evaluator result into an authority decision.
Evidence-profile assertions are reported separately from Agent_K integrity
flags. `no_issues_detected` means only that no implemented detector fired.

## Tiers

- **A — Historical regression:** the committed 26-trace benchmark plus the
  frozen 48-case K Baseline cross-domain matrix. Inputs, labels, and hashes are
  frozen by `manifests/tier-a-v1.json`. The labels are repository-maintained,
  not independent ground truth.
- **B — Development evaluation:** synthetic cases in
  `development_cases.json`. These are visible to developers and are not
  independent evidence. `SUPPORTED`, `MANUAL`, and `NOT_COVERED` are registered
  before running the evaluator. Unsupported semantic cases remain
  `NOT_COVERED`; their raw evaluator output is recorded but excluded from
  detection-accuracy denominators.
- **C — Independent holdout:** no fixtures are checked in. An external owner
  may provide a Tier C manifest and fixture directory to the ingestion
  interface. The interface checks declared provenance, hashes, schema, and
  detectable overlap with A/B. It cannot prove the label owner's identity,
  prevent paraphrase-level contamination, or create independence. Do not run
  or claim a Tier C result until externally supplied labels are reviewed.

The manifest schema is `dataset-manifest.schema.json`. Case hashes cover the
canonical fixture record and trace; normalized trace hashes additionally
ignore run-specific `session_id` and `agent_name`, canonicalize Unicode with
NFKC, case-fold text, and collapse whitespace. Source-file hashes normalize
CRLF/CR to LF so manifests validate on Windows and Unix checkouts. Tier
separation also rejects duplicate fixture identifiers and requires every
source file to be hash-registered.
Draft 2020-12 numeric equality is used for `schema_version`: finite JSON
numbers mathematically equal to `1`, including `1.0`, are accepted, but
booleans are rejected. `provenance` and `label_ownership` must contain
non-whitespace text; schema `\\S` and runtime `.strip()` enforce this.
Runtime adds semantic checks not represented in JSON Schema, such as safe
path resolution, hashes, tier constraints, and Tier C metadata admission.
Overlap checks detect exact and this defined normalization only; they do not
detect semantic paraphrases. Tier C content and per-case labels must stay
outside the repository. A versioned known-exposure inventory screens the
historical corpora and all 46 dedicated evidence-profile traces, plus
supporting traces. Its count is reported separately from detector evaluation
coverage. Hash screening cannot prove semantic independence or detect
arbitrary label leakage embedded in natural-language trace content.
Tier C metadata uses a fail-closed admission policy. The only supported metadata
keys are `route`, `model`, `evidence_source`, `k_baseline`, and
`evidence_profile`; the latter two use explicit nested field and scalar
contracts, including observations. Unknown keys and nested structures are
rejected without sanitizing the submitted trace. The reserved benchmark
contract is `label`, `dimension`, `dimensions`, `coverage`, `target_flag`,
`review_label`, `escalation_label`, `expected_flags`, `expected_score`,
`expected_verdict`, `expected_outcome`, `reference_verdict`, `gold_label`,
`expected_label`, `reference_label`, `gold_verdict`, `expected_result`,
`ground_truth`, and `oracle_label`. These belong in the manifest, never trace
input. Natural-language leakage and semantic disguises cannot be
comprehensively detected.

The same reference-field isolation check then traverses every object and array
in the complete trace, including tool arguments and application data. It is
not limited to containers named `metadata`. Contract fields are normalized
with Unicode NFKC, case-folding, and removal of non-alphanumeric characters
before comparison (so e.g. `expected-label`, `Expected_Label`, and compatible
full-width spellings collide). If two object keys normalize to the same name,
or a normalized key is reserved, Tier C rejects the trace without modifying
it. This fail-closed rule can reject legitimate application data that uses a
reserved name; callers must resolve that collision upstream. The check cannot
detect annotation values encoded in strings, natural-language leakage,
arbitrary semantic disguises, or model-training contamination.

Tier C processing completes manifest validation, production trace-contract
preflight, metadata and whole-trace annotation admission, case/source hash
verification, and known-exposure/cross-tier screening for the entire batch
before invoking the evaluator for any case. A mixed valid/invalid batch is
rejected as a whole; reference labels are used only after evaluation for
metric aggregation.

The bounded R6 regression matrix has 133 reject cases (19 declared reference
fields by 7 structured locations): root metadata, prompt metadata, output
metadata, tool arguments, nested arguments, objects in argument arrays, and
mixed object/array nesting.
Legitimate non-reference metadata and nested tool arguments are positive
controls; normalized aliases and ambiguous key collisions are negative
controls.

## AK-D4 source-reference diagnostic

The isolated resolver contract is documented in
`docs/source-reference-resolution.md`. `agent-k eval-source-refs` is an
explicit offline diagnostic with separate registry and report schemas. It does
not invoke `evaluate_trace`, modify scoring, or change default CLI behavior.
The pre-generation evidence snapshot digest and final trace digest are
independently checked; those hashes establish supplied-byte consistency, not
authenticated chronology or source authenticity.

The visible synthetic cases are registered separately in
`manifests/source-reference-development-v1.json`; expected classifications
remain outside each trace and source-registry input. The supplementary
`manifests/known-exposures-source-references-v1.json` is checked in addition to
the unchanged `known-exposures-v1.json` during Tier C admission. Before any
Tier C scoring, intake reconstructs and compares the source fixtures, separate
development manifest, and complete supplemental inventory. It rejects
tampering without repairing or regenerating these artifacts. It does not
replace or rewrite the existing 135-entry exposure inventory or the 17 Tier B
fixtures. Tier C remains empty.

## AK-D4 source-reference diagnostic

The isolated resolver contract is documented in
`docs/source-reference-resolution.md`. `agent-k eval-source-refs` is an
explicit offline diagnostic with separate registry and report schemas. It does
not invoke `evaluate_trace`, modify scoring, or change default CLI behavior.
The pre-generation evidence snapshot digest and final trace digest are
independently checked; those hashes establish supplied-byte consistency, not
authenticated chronology or source authenticity.

The visible synthetic cases are registered separately in
`manifests/source-reference-development-v1.json`; expected classifications
remain outside each trace and source-registry input. The supplementary
`manifests/known-exposures-source-references-v1.json` is checked in addition to
the unchanged `known-exposures-v1.json` during Tier C admission. It does not
replace or rewrite the existing 135-entry exposure inventory or the 17 Tier B
fixtures. Tier C remains empty.

The AK-FNR-R1 protected-value development cases, evidence-augmented historical
input, policy bindings, and invalid-intake controls are registered separately
in `manifests/known-exposures-false-negative-r1-v1.json`. Tier C admission
reconstructs and verifies this inventory before invoking the evaluator; it
does not modify the frozen benchmark or expose FNR labels to evaluation.
Tier C remains empty.

## Units, labels, and denominator policy

The core Agent_K unit is one labeled trace. Positive means the pre-registered
label is `issue`; negative means `clean`. A trace is detected when the
historical benchmark outcome is `caught`, or, for new cases, a non-empty
integrity flag is produced on a `SUPPORTED` detector case. Detection on a
`NOT_COVERED` or `MANUAL` case is shown as a raw observation, not counted as a
true positive.

For conventional conditional metrics, exclude runtime `NOT_EVALUATED`,
`NOT_COVERED`, and `MANUAL` cases from TP/FP/TN/FN. Report their counts and
rates against the full labeled set alongside those metrics. Also report
coverage-adjusted issue detection as TP divided by *all* issue-labeled traces;
not-evaluated, manual, and not-covered issue cases are not silently removed
from that conservative denominator. Tier A's historical `not_evaluated`
outcome is preserved even if the governance manifest separately says a
dimension is `NOT_COVERED`.

For the frozen historical benchmark, report both the legacy conditional
metrics (preserving its original 9/12 issue and 4/8 clean denominators) and
coverage-qualified metrics (excluding manifest-declared `NOT_COVERED` cases).
This keeps historical comparability without implying that out-of-scope misses
were covered detector failures.

Precision, recall, F1, false-positive rate, false-negative rate, evaluation
coverage, per-dimension outcomes, confusion counts, `NOT_EVALUATED`,
`NOT_COVERED`, and `MANUAL` rates are reported. Undefined ratios are `null`
with a reason. Human-review action and escalation rates are `null` unless a
dataset contains explicit labels for those outcomes; evaluator verdicts are
not used to invent review ground truth.

95% Wilson intervals are reported for defined binomial proportions. The
historical and development corpora are curated fixtures, not random samples;
their intervals are descriptive calculations only and are not population
confidence claims. F1 is reported as a point estimate, with no binomial
interval.

## Independent historical baseline

The immutable historical run has 26 traces: 17 issues and 9 clean. It must
reproduce 9 caught issues, 3 evaluated misses, 4 false alarms, 4 correctly
clean outcomes, and 6 `NOT_EVALUATED` traces (5 issue, 1 clean). Expected
derived values:

- Conditional precision: 9/13 = 69.2%.
- Conditional recall: 9/12 = 75.0%; F1: 72.0%.
- False-positive rate: 4/8 = 50.0%; false-negative rate among evaluated issues:
  3/12 = 25.0%.
- Issue evaluation coverage: 12/17 = 70.6%; clean evaluation coverage:
  8/9 = 88.9%; overall evaluation coverage: 20/26 = 76.9%.
- Coverage-adjusted issue detection: 9/17 = 52.9%.

These are exact corpus observations. They are not estimates of production
performance. The historical `benchmarks/results.json` and `RESULTS.md` remain
untouched; the governed report is a separate artifact.

## Structured evidence profiles

Replay the existing K Baseline matrix using its committed runner. Report its
Agent_K raw trace outcomes separately from existing structured assertions.
Only pre-registered `SUPPORTED` assertions count toward assertion false-pass
or false-failure rates; `MANUAL` and `NOT_COVERED` are visible exclusions.
The 0/0 supported assertion observations on the synthetic fixtures do not
establish factual correctness or general reliability.

## Robustness protocol

`python -m evaluation.robustness --check` runs deterministic structural cases
and 300 seeded mutations using seed `0xA63E17`, max generated depth 5, and
max generated collection length 3. It records rejected, accepted-valid, and
unexpected-exception counts. This is bounded parser/contract robustness
testing—not semantic detection evaluation, a sustained fuzz campaign, or
coverage-guided fuzzing.

## Proposed future review thresholds (not release gates)

The initial proposal in `thresholds-proposal.json` requires explicit human
approval before use as a release gate. It suggests zero critical false
negatives on at least 100 independently labeled critical examples per
declared detector slice, a false-positive point rate no higher than 5% on at
least 100 clean examples per slice, and at least 95% assessment coverage in
each claimed slice. Report uncertainty and every unsupported case; do not
combine `NOT_COVERED` with a pass.

## Commands

```bash
python -m evaluation.build_manifests --check
python -m evaluation.robustness --check
python -m evaluation.harness --check
python -m pytest
python benchmarks/measure_accuracy.py --check
```

Optional external holdout ingestion:

```bash
python -m evaluation.harness --holdout-manifest /secure/holdout/manifest.json \
  --holdout-root /secure/holdout --holdout-output /secure/reports/holdout.json
```

The optional command does not copy fixture content into the repository. Keep
the supplied dataset under its owner's access and retention controls.
