# Opt-in evidence profiles

Evidence profiles are an offline companion to Agent_K, not a change to
Agent_K's integrity score or `eval-trace` behavior. A profile declares
domain-shaped fields and uses a small shared check vocabulary. The runner
reports Agent_K and evidence results separately.

## Inventory/logistics example

The profile has seven pairs (14 recorded synthetic traces): count, location,
unit, time, conflicting evidence, supersession, and prose consistency. Its
references use `example.invalid`, are embedded in the trusted trace context,
and are not fetched or externally verified.

Generate the static fixtures before evaluating them:

```powershell
py -3.13 examples\k_baseline_profiles\inventory_logistics\build_fixtures.py
```

Then run the profile from the repository root, choosing an output directory
that does not already exist:

```powershell
py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\inventory_logistics\profile.json `
  --out .tmp\inventory-profile-review
```

The runner calls the ordinary `agent-k eval-trace --uncalibrated` command once
per fixture. It adds only the declared deterministic evidence checks to a
separate report; no evidence result is folded into `integrity_score`.

## Shared assertion vocabulary

- `claim_equals`: exact typed value comparison.
- `scope_matches`: exact field comparisons, including SKU, location, unit,
  and as-of date. It performs no unit conversion or date normalization.
- `metadata_matches`: exact comparisons for declared trace metadata fields;
  it does not authenticate the issuer, document, or source.
- `observations_disagree`: checks that structured fixture records have
  different values within an exact shared scope; it does not establish which
  record is authoritative.
- `subtract`: checks integer arithmetic using named claim paths.
- `compare`: checks a declared generic numeric relation (`lt`, `le`, `gt`,
  `ge`) between finite values.
- `source_reference_present`: confirms the reference occurs in both output
  sources and trusted context. It does not determine support or authenticity.
- `decision_for_evidence_state`: checks a declared state/decision contract;
  it does not infer authority from prose.
- `packet_supersedes_previous`: checks explicit packet IDs, predecessor link,
  and synthetic marker.
- `claim_changed_from_previous`: checks that the named claim changed from the
  recorded predecessor.

Unknown check types return `NOT COVERED`, never PASS. Prose consistency is
explicitly `MANUAL`, even when every structured-field assertion passes.

## Inventory/logistics coverage

The machine profile covers count values, SKU/location/unit/date scope,
declared conflict-to-withhold behavior, and explicit packet supersession.
It does not infer whether an operational source is authoritative, perform
unit conversion, normalize timestamps, detect natural-language
contradictions, or validate live inventory. Those remain unsupported or
manual. All fixtures are synthetic and static.

Recorded offline validation results, the default-CLI comparison, and known
limitations are in `inventory_logistics/VALIDATION.md`.

## Maintenance telemetry example

The telemetry profile adds seven paired scenarios for measurement values,
asset scope, units, exact time windows, conflicting records, supersession,
and prose consistency. Its threshold relation is a fixture assertion only;
it is not an operational alarm or safety policy.

Generate and replay it with:

```powershell
py -3.13 examples\k_baseline_profiles\maintenance_telemetry\build_fixtures.py
py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\maintenance_telemetry\profile.json `
  --out .tmp\maintenance-profile-review
```

See `maintenance_telemetry/VALIDATION.md` for the offline run and explicit
coverage limits.

## Public procurement example

The procurement profile declares procurement ID, issuer, source role,
document type, version, effective date, and explicit amendment supersession
metadata. It pairs synthetic cases for identity, document classification,
effective dates, deadlines, amendments, award status, conflicting
tabulations, and legal eligibility. Legal eligibility remains `MANUAL`.

Generate and replay it with:

```powershell
py -3.13 examples\k_baseline_profiles\public_procurement\build_fixtures.py
py -3.13 -m examples.k_baseline_profiles.run_profile `
  --profile examples\k_baseline_profiles\public_procurement\profile.json `
  --out .tmp\procurement-profile-review
```

Issuer and source-role fields are declarations inside synthetic fixtures, not
authenticated authority. See `public_procurement/VALIDATION.md` for results
and scope limits.

## Cross-profile coverage audit

The audit consolidates the 48-case domain matrix and the inventory, telemetry,
and procurement profiles. It reports `SUPPORTED`, `MANUAL`, and
`NOT COVERED` separately, including generic check usage and repeated gaps. It
reads registered manifests only; it does not run Agent_K:

```powershell
py -3.13 -m examples.k_baseline_profiles.audit_coverage `
  --out .tmp\k-baseline-coverage-audit
```

`observations_disagree` was added because all three domain profiles previously
checked conflicting-evidence decisions using only a declared
`evidence_state`. It now also validates that structured records differ on a
declared value within the same scope before the response decision is checked.
It still does not authenticate or rank sources. The current coverage snapshot
is in `COVERAGE_AUDIT.md`.
