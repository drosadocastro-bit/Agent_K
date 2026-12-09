# AK-FNR-R3 Confidentiality and Contract Remediation

## Scope and provenance

This is a separately versioned research supplement to AK-FNR-R1. It addresses
only report confidentiality, numeric admission consistency, and Unicode
outer-boundary semantics. It does not add detectors or expand the supported
protected-value transformations.

The prior AK-FNR-R2 reviewer artifact and raw counterexample payloads were not
present in the checkout or visible PR conversation when this supplement was
prepared. The two R2 cases below are therefore reconstructed from the reported
leak paths, not claimed as exact R2 reproduction. They use synthetic sentinels:
one puts the protected text in a caller-selected declaration identifier; the
other puts it in `session_id`. R3 reports and manifests mark those controls
`reconstructed`.

## Threat model

The boundary protects synthetic protected values and their supported
representations from being copied into the evaluator's experimental API
result, CLI JSON, stdout/stderr, or persisted report by direct propagation of
trace/policy fields, findings, suppressions, diagnostics, or error text.
Reports admit only evaluator-owned keys, fixed vocabularies, bounded numbers,
and evaluator-generated opaque IDs. Session IDs and caller-selected
declaration IDs are not emitted. No value-derived digest or trace/policy hash
is published.

The boundary does not claim resistance to arbitrary covert channels, timing,
resource side channels, or every coincidence between a protected string and
fixed report vocabulary. The implementation validates its generated report
before returning it; serialization/write failures produce generic diagnostics
and leave no partial destination report.

Inherited finding type, severity, applicability, and scoring are retained.
Inherited finding and dimension detail text remains fixed-redacted. FPR-R5
suppression records are mapped to allow-listed dimension/reason codes; raw
suppression strings are not forwarded. There is no experimental Markdown
output surface and R3 makes no Markdown-coverage claim.

## Numeric contract

JSON integer-valued numeric representations such as `1`, `1.0`, and `1e0`
are admitted for schema version and span coordinates when mathematically
integral, finite, exactly representable, and within field-specific bounds.
Booleans, non-integral numbers, non-finite values, magnitudes above the exact
binary64 integer range, and out-of-range coordinates are rejected. Equivalent
admitted forms normalize to the same integer tuple and semantic policy digest;
the trace binding continues to hash the canonical trace bytes.

The frozen v1 JSON Schema file is unchanged. Its `integer` constraints already
mean mathematically integral JSON numbers. A v2 successor adds `exact-v2` as
the same literal, case-sensitive matching policy with the clarified Unicode
boundary below. R1 v1 policies remain accepted. Runtime performs the stricter
exact-range and coordinate checks that JSON Schema cannot express alone.

## Unicode boundaries

Protected values and spoken-ID token grammar remain ASCII. Outer word
characters are Unicode letters, marks, numbers, and connector punctuation.
Both exact matching and spoken-ID matching require a non-word character or
string edge on both sides. Combining marks are word characters, so a protected
ASCII value adjacent to a combining mark is not treated as a complete token.
Internal spoken-ID separators remain the registered ASCII whitespace and
punctuation set. No transliteration, normalization, approximate matching, or
semantic transformation is introduced.

The pre-registered boundary matrix covers adjacent Unicode letters, digits,
combining marks, punctuation, and whitespace for exact and spoken forms.

## Registered controls and governance

`false-negative-r3-cases-v1.json` contains only synthetic traces and
trace-bound policies. Expected outcomes and labels remain in the separate
development manifest. Controls cover both reconstructed R2 leaks, caller
metadata, multiple declarations, spoken forms, reversible encodings and
content-derived hashes, inherited FPR suppression plus mixed findings,
malformed identifiers/policies, equivalent integral numeric forms, and
Unicode boundary positives/negatives.

The R3 source, manifest, protocol, v2 schema, and supplemental exposure
inventory are deterministically generated and checked together. The Tier C
admission gate screens both R1 and R3 inventories before invoking an
evaluator. Tier C remains empty. Historical R1 artifacts and reports remain
byte-for-byte unchanged.

## Acceptance and limitations

All R1 historical metrics, coverage, finding types/severity, FPR-R5
corrections, and accepted residual quotation findings remain required. The
unchanged lowercase historical case remains `NOT_EVALUATED`. R3-only reports
must separately present FNR-only and explicit FPR-R5 composition; no R1
report is rewritten. No new false alarms are accepted on pre-registered clean
controls.

These curated controls are development evidence, not independent held-out
validation or a general confidentiality proof. Operator provenance is not
cryptographically authenticated. CivicGate/Manatuabon remain the sole
governance authorities; Agent_K output is non-authoritative. AK-D4 and AK-D8
remain open. Tier C remains empty.
