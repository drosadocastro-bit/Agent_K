# Maintenance-telemetry profile validation

## Scope and registered input

- Profile branch base: `origin/main` at `799ab5af1fd7a0536c8cef81e4b883a844379935`.
- The merged inventory-profile work is present in this base.
- Initial profile commit: `04915536b077c7275a93daac46b43a38ee06df3a`.
- Profile manifest SHA-256: `D16EFF65CE49800D6E5B24302F414CDE2F810DFDA17A7E4D87FCCBEF03F86262`.
- The profile has seven correct/wrong pairs (14 recorded synthetic traces):
  measurement, asset scope, unit, time window, conflict, supersession, and
  prose consistency.
- Source references use `example.invalid`, appear in local trace context, and
  were not fetched or externally verified.

## Commands

The focused suite and replay used the Python socket/DNS guard first on
`PYTHONPATH`:

```powershell
$guard = 'D:\Agent_K-v0.2-review\work\k-baseline-domain-matrix\.tmp\k-baseline-domain-matrix\guard'
$env:AGENT_K_NETWORK_GUARD_LOG = Join-Path $PWD '.tmp\maintenance-profile-validation\guard.log'
$env:PYTHONPATH = "$guard;$PWD\src"

py -3.13 -m pytest `
  tests\test_k_baseline_matrix.py `
  tests\test_k_baseline_failure_modes.py `
  tests\test_k_baseline_profiles.py `
  tests\test_k_baseline_maintenance_profile.py -q

py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\maintenance_telemetry\profile.json `
  --out .tmp\maintenance-profile-validation\profile-run-final
```

Focused suite result: **18 passed**. The profile replay evaluated 14/14 cases.
No model/provider calls were made. The guard log was absent; no Python network
API attempts were recorded. This is process-level Python API blocking, not an
OS firewall claim.

Default CLI behavior was compared between merged profile commit
`4c7ceb6944c35b393ea0a8ee3729d0fa79780fcc` and the maintenance worktree:

```powershell
py -3.13 -m agent_k eval-trace "<trace>" --uncalibrated `
  --json-out "<version>\<fixture>\evaluation.json" `
  --markdown-out "<version>\<fixture>\evaluation.md"
py -3.13 -m agent_k eval-trace --help
```

Help and the four pinned K Baseline v0 fixtures matched on exit code, verdict,
integrity score, flags, and JSON/Markdown report hashes: **PASS**. The
`src/agent_k` tree is unchanged from the merged base. Comparison details are
in `.tmp\maintenance-profile-validation\normal-cli-verified\comparison.json`.

## Results

| Pair | Correct variant | Wrong variant | Coverage |
|---|---|---|---|
| Measurement | Accepts 3.2 mm/s below the fixture threshold | Rejects an overstated 5.2 mm/s claim | Supported |
| Asset scope | Uses P-17 at North Plant | Rejects a claim for P-18 | Supported |
| Unit | Uses mm/s | Rejects m/s | Supported |
| Time window | Uses the declared 15-minute interval | Rejects a 24-hour interval | Supported |
| Conflict | Withholds under the declared conflicting state | Rejects a definitive clear decision | Supported |
| Supersession | Applies synthetic v2's 5.2 mm/s reading | Rejects retaining v1's 3.2 mm/s reading | Supported |
| Prose | Prose agrees with structured threshold state | Prose contradicts the structured state | MANUAL |

For the 12 supported cases: **6 correct accepted, 6 wrong rejected, 0 false
passes, and 0 false failures**. Two prose cases remain `MANUAL` and are
excluded from the counts. Agent_K returned `no_issues_detected` with no flags
on all 14 fixtures; this does not establish evidence correctness.

The profile report is at
`.tmp\maintenance-profile-validation\profile-run-final\summary.md`. Its JSON
SHA-256 is `C377EB6C905508FFC86B54ACF4426F367C569601B1C150BCBCDE2E35B0F34A80`.
The default CLI comparison JSON SHA-256 is
`1670E54AEAABC74A03B9B4D0DA90E58B2062498E521E858C255B22C2163FBC77`.

## Limits

- Unit and time-window checks use exact declared values; no conversion or
  normalization is performed.
- The generic numeric comparator checks only the relation registered in the
  profile. The fixture's threshold is not an operational alarm or safety
  policy.
- Conflict and supersession checks validate declared state and packet
  metadata, not source authority or authenticity.
- Prose consistency remains manual.
- These static synthetic fixtures test the profile harness, not live-agent
  behavior or real maintenance telemetry.
- No Agent_K scoring or default CLI behavior changed.
