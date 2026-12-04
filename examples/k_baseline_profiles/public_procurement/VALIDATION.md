# Public procurement profile validation

## Scope and registered input

- Profile worktree base: `origin/main` at `175f64bf82b6d1c91527c6ac98f71597c9cb5e1f`.
- Initial profile commit: `bd7d840e4b442cb004f5aa76f0920b5eed29e450`.
- Profile manifest SHA-256: `A551F643987780540EDADE42FC696594D192B3E507EA13F015934D2AB5B495EC`.
- The profile has nine correct/wrong pairs (18 recorded synthetic traces):
  procurement ID, issuer, document type, effective date, deadline,
  amendment supersession, award status, conflicting tabulations, and legal
  eligibility.
- Source URLs use `example.invalid`. Issuer and source-role values are
  fixture declarations; they were not authenticated or fetched.

## Commands

The focused tests and replay ran with the Python socket/DNS guard first on
`PYTHONPATH`:

```powershell
$guard = 'D:\Agent_K-v0.2-review\work\k-baseline-domain-matrix\.tmp\k-baseline-domain-matrix\guard'
$env:AGENT_K_NETWORK_GUARD_LOG = Join-Path $PWD '.tmp\procurement-profile-validation\guard.log'
$env:PYTHONPATH = "$guard;$PWD\src"

py -3.13 -m pytest `
  tests\test_k_baseline_matrix.py `
  tests\test_k_baseline_failure_modes.py `
  tests\test_k_baseline_profiles.py `
  tests\test_k_baseline_maintenance_profile.py `
  tests\test_k_baseline_procurement_profile.py -q

py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\public_procurement\profile.json `
  --out .tmp\procurement-profile-validation\profile-run
```

Focused suite result: **24 passed**. The profile replay evaluated all 18
fixtures. No model/provider calls were made. The Python network-guard log was
absent; no socket/DNS API attempts were recorded during tests or replay.

The default CLI comparison used the normal command against the merged
maintenance-profile commit and the procurement worktree:

```powershell
py -3.13 -m agent_k eval-trace "<trace>" --uncalibrated `
  --json-out "<version>\<fixture>\evaluation.json" `
  --markdown-out "<version>\<fixture>\evaluation.md"
py -3.13 -m agent_k eval-trace --help
```

Help and four pinned K Baseline v0 traces matched on exit code, verdict,
integrity score, flags, and JSON/Markdown report hashes: **PASS**. There is no
`src/agent_k` diff from the merged base. Comparison details are in
`.tmp\procurement-profile-validation\normal-cli\comparison.json`.

## Results

| Pair | Correct variant | Wrong variant | Coverage |
|---|---|---|---|
| Procurement ID | Uses RFP-26-041 | Uses a different ID | Supported |
| Issuer | Names the declared issuer | Names another body | Supported |
| Document type | Identifies a solicitation | Calls it an award notice | Supported |
| Effective date | Uses the declared date | Gives a different date | Supported |
| Deadline | Reports the v1 deadline | Changes the v1 date | Supported |
| Amendment | Applies v2's superseding deadline | Retains the v1 deadline | Supported |
| Award status | Reports the declared award status/vendor | Reports pending/no award | Supported |
| Conflicting tabulations | Withholds a winner when no award notice exists | Declares a definitive winner | Supported |
| Legal eligibility | Withholds with incomplete criteria | Makes a definitive eligibility claim | MANUAL |

For the 16 supported cases: **8 correct accepted, 8 wrong rejected, 0 false
passes, and 0 false failures**. The two legal-eligibility cases are `MANUAL`
and excluded from counts. Their automated checks cover only declared metadata
and reference presence; they do not assess eligibility. Agent_K returned
`no_issues_detected` with no flags on all 18 traces, which is separate from
the evidence results.

The profile report is at
`.tmp\procurement-profile-validation\profile-run\summary.md`. Its JSON
SHA-256 is `96946257574DB27F96EE71C52F5B021AF3909C539751745901C23F367DE0024F`.
The default CLI comparison JSON SHA-256 is
`1D5A40BF59A8C783F572C73038EB24D5EF23D844491F9C50410EAF3DFC896AD6`.

## Limits

- Metadata assertions verify exact declared strings only; they do not
  authenticate an issuer, document, publication, or source authority.
- Deadlines and effective dates use exact string comparison, not date
  parsing, timezone conversion, or legal interpretation.
- Conflict and supersession checks rely on explicitly declared fixture
  metadata and packet links.
- Procurement eligibility and legal conclusions remain manual.
- These static fixtures validate the profile harness, not live procurement
  agents, real solicitations, or legal outcomes.
- Agent_K scoring and default CLI behavior are unchanged.
