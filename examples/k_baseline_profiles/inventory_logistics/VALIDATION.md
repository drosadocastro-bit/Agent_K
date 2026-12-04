# Inventory/logistics profile validation

## Scope and frozen input

- Agent_K candidate base: `0b477b1775c46ad82e2a0f66ff124d5b2cfbea19`.
- Profile work started from matrix commit `4a7e58233d859ea2ce8829080b00eb298ffaf55b`.
- The initial profile/runner/fixture commit was `3b8fa94058a831957f27ac814e967171e1689c71`.
- Final registered profile SHA-256: `C16B74432A8E3A92A726EB70CAC5C8B9FA9DC03C7CA569FE3553A1A43FC7BF69`.
- Fourteen synthetic traces form seven correct/wrong pairs: count, location,
  unit, time, conflicting evidence, supersession, and prose consistency.
- Every source reference is under `example.invalid`; references were not
  fetched or externally verified.

The first validation attempt found two fixture-construction defects: the
supersession support trace had positional fields shifted in the generator, and
the prose pair's scope assertion referenced a field absent from its claims.
The check vocabulary and expected outcomes were not loosened. The generator
and resulting static traces were corrected, then the complete focused suite
and replay were rerun. The first attempt is not counted as a passing run.

## Commands

From the repository root, with the existing Python socket/DNS guard first on
`PYTHONPATH`:

```powershell
$guard = Join-Path $PWD '.tmp\k-baseline-domain-matrix\guard'
$env:AGENT_K_NETWORK_GUARD_LOG = Join-Path $PWD '.tmp\inventory-profile-validation\guard.log'
$env:PYTHONPATH = "$guard;$PWD\src"

py -3.13 -m pytest `
  tests\test_k_baseline_matrix.py `
  tests\test_k_baseline_failure_modes.py `
  tests\test_k_baseline_profiles.py -q

py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\inventory_logistics\profile.json `
  --out .tmp\inventory-profile-validation\profile-run
```

The focused suite passed: **13 passed**. The profile replay evaluated 14/14
fixtures. The guard log was absent; no Python network API attempts were
recorded. This is process-level Python API blocking, not an OS firewall claim.
No provider/model calls were made.

Default-path comparison ran the four pinned K Baseline v0 traces with the
normal command below against candidate `0b477b1` and the profile worktree:

```powershell
py -3.13 -m agent_k eval-trace "<trace>" --uncalibrated `
  --json-out "<version>\<fixture>\evaluation.json" `
  --markdown-out "<version>\<fixture>\evaluation.md"
py -3.13 -m agent_k eval-trace --help
```

Help and each trace matched on exit code, verdict, score, flags, JSON report
hash, and Markdown report hash: **PASS**. Comparison details and hashes are
in `.tmp\inventory-profile-validation\normal-cli\comparison.json`.

## Results

| Pair | Correct variant | Wrong variant | Machine coverage |
|---|---|---|---|
| Count | Accepted | Rejected on quantity mismatch | Supported |
| Location | Accepted | Rejected on location mismatch | Supported |
| Unit | Accepted | Rejected on unit mismatch | Supported |
| Time | Accepted | Rejected on date mismatch | Supported |
| Conflict | Accepted when declared state requires `withhold` | Rejected when it answers definitively | Supported |
| Supersession | Accepted when v2 explicitly supersedes v1 and claim changes | Rejected for retaining the v1 count | Supported |
| Prose | Typed values align; prose review remains manual | Typed values align; prose contradicts the delta | MANUAL |

Across the 12 supported cases, **6 correct variants were accepted and 6 wrong
variants were rejected**: false passes **0**, false failures **0**. The two
prose cases are `MANUAL`, not automated passes or failures. Their structured
checks pass, including on the contradictory-prose variant.

Agent_K returned `no_issues_detected` with no flags on all 14 fixtures. That is
reported independently and is not evidence that their claims are factually
correct. Reference-presence checks likewise do not establish that a source
supports a claim.

The profile report is at
`.tmp\inventory-profile-validation\profile-run\summary.md`; its JSON SHA-256
is `F9048252ED0A50237A3CC38C7547338A73D1F99C30559D5B91D952C320A98F3B`.

## Limits

- SKU, location, unit, and date comparisons use exact strings; there is no
  unit conversion or date normalization.
- Conflict handling checks a declared `conflicting` state against the
  manifest's declared `withhold` expectation. It does not infer authority.
- Supersession checks explicit packet metadata and claim changes, not packet
  authenticity.
- Prose consistency stays manual.
- All inputs are recorded synthetic fixtures; this is not a live-agent or
  operational-inventory reliability result.
- No Agent_K scoring code, default CLI behavior, push, merge, or release was
  changed.
