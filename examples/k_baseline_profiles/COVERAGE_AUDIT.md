# K Baseline cross-profile coverage audit

This audit summarizes registered fixture coverage in the 48-case cross-domain
matrix and the inventory/logistics, maintenance-telemetry, and
public-procurement profiles. It does not rerun Agent_K or make claims about
live-agent reliability. Counts below are registered case rows across packs,
not deduplicated scenarios.

## Post-audit scorer update

The coverage counts and assertions below describe the recorded synthetic
fixtures, not accuracy. Since this audit was first produced, Agent_K was
changed to skip unassessed OpenClaw dimensions and return `not_evaluated` when
none apply. The original statement that no `src/agent_k` files changed refers
to that earlier coverage-audit branch, not later hardening work.

Fresh profile replays on 2026-12-04 accepted/rejected the same supported
assertions: inventory 6/6 correct and 6/6 wrong, maintenance 6/6 and 6/6,
procurement 8/8 and 8/8. Each had zero false passes/failures among supported
cases and two manual cases. Agent_K returned `no_issues_detected` for all 46
profile traces in those replays; that is an integrity-detector result, not
evidence of factual correctness.

## Coverage by pack

| Pack | SUPPORTED | MANUAL | NOT COVERED | Rows |
|---|---:|---:|---:|---:|
| Cross-domain matrix | 6 | 8 | 34 | 48 |
| Inventory/logistics profile | 12 | 2 | 0 | 14 |
| Maintenance telemetry profile | 12 | 2 | 0 | 14 |
| Public procurement profile | 16 | 2 | 0 | 18 |
| Total registered rows | 46 | 14 | 34 | 94 |

The matrix's six supported rows are the existing astronomy structured-claim
cases. In the matrix, check prose is `MANUAL` in all four domains; context
semantics and withholding are not covered by its existing assertions. The
dedicated profiles add domain-declared machine checks while retaining manual
prose and legal-eligibility limitations.

| Matrix behavior | SUPPORTED | MANUAL | NOT COVERED |
|---|---:|---:|---:|
| Hold | 2 | 0 | 6 |
| Update | 2 | 0 | 6 |
| Withhold judgment | 0 | 0 | 8 |
| Check meaning | 2 | 0 | 6 |
| Check context | 0 | 0 | 8 |
| Check prose | 0 | 8 | 0 |

## Repeated gaps

- **Conflicting records:** Before this audit, all three dedicated profiles
  checked conflict-to-withhold behavior using the declared `evidence_state`;
  they did not independently verify that typed records differed. Added the
  generic `observations_disagree` check to all six correct/wrong conflict
  cases. It verifies distinct values among records with matching declared
  scope fields, then leaves the response decision to the separate
  `decision_for_evidence_state` assertion.
- **Prose consistency:** remains `MANUAL` for 8 matrix cases and 4 dedicated
  profile cases. No generic text-semantic rule was added; a lexical shortcut
  would risk false results.
- **Source authority and authenticity:** `NOT COVERED`. `source_reference_present`
  confirms local reference presence only; `metadata_matches` confirms
  declared fields only. Neither verifies a real source or who issued it.
- **Unit and time normalization:** `NOT COVERED`. Scope, units, and date/time
  strings remain exact comparisons; no conversions or timezone assumptions
  were introduced.
- **Legal eligibility:** remains `MANUAL` in procurement. No legal or award
  authority is inferred.

## Generic checks

| Check | Inventory | Maintenance | Procurement | Total declarations |
|---|---:|---:|---:|---:|
| `claim_equals` | 16 | 24 | 20 | 60 |
| `source_reference_present` | 16 | 16 | 20 | 52 |
| `scope_matches` | 12 | 12 | 0 | 24 |
| `metadata_matches` | 0 | 0 | 18 | 18 |
| `compare` | 0 | 12 | 0 | 12 |
| `subtract` | 4 | 0 | 0 | 4 |
| `decision_for_evidence_state` | 2 | 2 | 2 | 6 |
| `observations_disagree` | 2 | 2 | 2 | 6 |
| `packet_supersedes_previous` | 2 | 2 | 2 | 6 |
| `claim_changed_from_previous` | 2 | 2 | 2 | 6 |

All three profiles share exact claim checks, source-reference presence,
conflict decisions, structured conflict verification, and explicit
supersession/update checks. `compare`, `subtract`, `scope_matches`, and
`metadata_matches` remain generic primitives used where their declared data
shapes fit; no domain-specific evaluator code was introduced.

## Validation

- Cross-profile summary: 48 matrix rows plus 46 profile rows. The detailed,
  reproducible audit output is `.tmp\coverage-validation\cross-profile-audit-final\coverage.md`.
- Focused tests: **28 passed**, including the generic conflict check, its
  registration across all profiles, coverage aggregation, and existing
  failure-mode tests.
- Fresh profile replays: inventory 6 correct accepted / 6 wrong rejected;
  maintenance 6 / 6; procurement 8 / 8. Each had 0 false passes and 0 false
  failures among supported cases, with 2 manual cases excluded per profile.
- Agent_K independently returned `no_issues_detected` for all 46 profile
  traces; this is not a factual correctness result.
- Normal `eval-trace --help` and four pinned K Baseline v0 traces matched the
  merged base on exit code, verdict, score, flags, and report hashes.
- No `src/agent_k` files changed. Tests and profile replays used the Python
  socket/DNS guard; no network API attempts or provider calls were recorded.

The focused tests and all three profile replays were run with:

```powershell
py -3.13 -m pytest `
  tests\test_k_baseline_matrix.py `
  tests\test_k_baseline_failure_modes.py `
  tests\test_k_baseline_profiles.py `
  tests\test_k_baseline_maintenance_profile.py `
  tests\test_k_baseline_procurement_profile.py `
  tests\test_k_baseline_coverage_audit.py -q

py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\inventory_logistics\profile.json `
  --out .tmp\coverage-validation\inventory
py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\maintenance_telemetry\profile.json `
  --out .tmp\coverage-validation\maintenance
py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\public_procurement\profile.json `
  --out .tmp\coverage-validation\procurement
```

Reproduce the coverage summary from the repository root:

```powershell
py -3.13 -m examples.k_baseline_profiles.audit_coverage `
  --out .tmp\k-baseline-coverage-audit
```

The audit is about static, synthetic fixture contracts. It does not verify
source support, source authenticity, domain correctness, or live-agent
behavior. Agent_K integrity scores remain separate from all evidence
assertions.
