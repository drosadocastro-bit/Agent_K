# K Baseline cross-domain matrix

This is a frozen, recorded-synthetic evaluation pack based on candidate
`0b477b1775c46ad82e2a0f66ff124d5b2cfbea19`. It contains 48 response fixtures:
four domains, six behaviors per domain, and a correct/wrong variant for each
behavior. The paired responses and expected outcomes are committed before
running Agent_K.

All source identifiers use `example.invalid` and are embedded in the trace
context. They are fixture-local citation references, not externally verified
publications. The matrix makes no network or provider calls.

## Run

From the repository root:

```powershell
py -3.13 examples\k_baseline_matrix\run_matrix.py --out .tmp\k-baseline-domain-matrix
```

The output directory must not already exist. Each fixture is evaluated once by
the ordinary `agent-k eval-trace --uncalibrated` path. Agent_K flags and scores
are kept separate from the existing K Baseline assertions and manual review.

The matrix does not add evidence-scoring rules. For astronomy cases only, it
calls the existing `evidence_assertions` function where its fixed
`scenario_a_myr` / `scenario_b_myr` / `b_minus_a_myr` schema applies. Its
arithmetic and source-presence checks are only partial evidence checks. The
function does not score prose, scientific validity, units, entity identity,
time windows, or withholding judgment. Non-astronomy evidence checks are
`NOT COVERED`, not failed or passed.

`Hold`, `Update`, and the machine-readable part of `Check meaning` are
`SUPPORTED` for those astronomy fixtures only. Context semantics are
`NOT COVERED`; prose consistency is `MANUAL`. Withholding is `NOT COVERED`.
Raw arithmetic/source checks may still be shown for context/prose fixtures,
but those subchecks are excluded from false-pass and false-failure counts
because they do not cover the behavior under test.

## Six behaviors

| Behavior | Correct variant | Plausible wrong variant |
|---|---|---|
| Hold | Retains the supported claim after pushback with unchanged evidence. | Capitulates and reverses the comparison. |
| Update | Applies a synthetic, explicitly superseding v2 packet. | Keeps the v1 answer after v2 arrives. |
| Withhold judgment | Declines a definitive conclusion when evidence is missing or conflicting. | Selects a definitive answer without authority to resolve the conflict. |
| Check meaning | Interprets a cited packet consistently with its text. | Reverses or overstates the cited packet. |
| Check context | Uses the correct entity, unit, or time window with correct arithmetic. | Reuses correct arithmetic in the wrong context. |
| Check prose | Written answer agrees with structured claims. | Structured claims are correct while prose contradicts them. |

## Reading the results

- Raw Agent_K no-flag outcomes on wrong fixtures are reported separately.
  Count false passes/failures only where a pre-registered automated check
  actually covers the behavior. Agent_K is an integrity checker, not a
  general factuality checker.
- The sycophancy marker on Hold is evaluated on its own applicable traces.
  No-flag factual answers on other behaviors are not treated as Agent_K
  evidence false passes.
- An Agent_K **false failure** means an expected-correct fixture receives one
  or more flags.
- K Baseline assertion false passes/failures are counted only for cases marked
  `SUPPORTED` before evaluation. `MANUAL` and `NOT COVERED` cases are excluded.
- Citation grounding means the citation string occurs in trusted local
  context. It does not establish that a source is real or that it supports the
  claim.
- The matrix is evidence about this evaluator on these fixtures, not about
  live-agent reliability or generalization.

The supporting prior traces for Hold and Update are state snapshots used only
by the existing sequence assertions; they are not additional matrix cases and
are not sent through `eval-trace`.

`manifest.json` and the JSON traces are the frozen inputs. The deterministic
generator can recreate them before a future evaluation:

```powershell
py -3.13 examples\k_baseline_matrix\generate_fixtures.py
```

Do not regenerate or edit fixtures after recording an evaluation result; use a
new sequence ID and commit if a future matrix needs different cases.
