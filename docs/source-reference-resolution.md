# Source Reference Resolver v1

## Scope and invocation

`agent-k eval-source-refs TRACE [--registry REGISTRY]` is an explicitly invoked,
offline diagnostic. It writes a versioned JSON report to stdout, performs no
network access or source retrieval, and does not call the scorer or change
`eval-trace`, flags, scores, or verdicts. Omitting `--registry` produces
`REGISTRY_UNAVAILABLE` for each parsed reference. A malformed supplied
registry is reported as unavailable and produces a nonzero exit status.

This checks reference syntax, exact identity within a declared registry,
consistency of exposed text, and declared trust. It does not determine citation
intent, source authenticity, relevance, entailment, contradiction, or factual
correctness.

## Temporal binding

The `evidence_snapshot` is captured before generation and is hashed separately
from the completed OpenClaw trace. The registry carries both
`evidence_snapshot_sha256` and `final_trace_binding.trace_sha256`. The resolver
recomputes the snapshot digest as SHA-256 of UTF-8 JSON with sorted keys,
compact separators, non-ASCII preserved, and non-finite values rejected. The
final trace digest uses the same JSON encoding after normalization through
`trace_from_dict(...).to_dict()`. It also recomputes every `content_sha256`
against the referenced trace location. This proves only
internal consistency of supplied bytes. Hashes do not authenticate a capture
system, prove chronology, or prove that the model actually received the
claimed context. `capture_phase: pre_generation` is itself a declaration.

Source locations are either `prompt.context_items` plus an integer index or a
`tools.result` plus a recorded `call_id`. Content hashes cover the exact UTF-8
text at those locations, not the original external document. A capture adapter
must create the snapshot from evidence actually supplied before generation;
it must never build it from citations parsed out of the answer.

## Registry and matching policy

The JSON Schema is `evaluation/source-registry-v1.schema.json`. Runtime
validation is strict, rejects duplicate JSON object keys, unknown properties,
non-finite numbers, bad hashes, invalid locations, and out-of-limit inputs.
There are no new runtime dependencies.

- Namespaces are lowercase ASCII. IDs are bounded ASCII and case-sensitive.
- Qualified references use `[namespace::source_id]`.
- Bare `[DOC-001]`-style references require a globally complete unqualified
  search to establish uniqueness. No prefix or substring matching is used.
- Legacy `[Memory #7]` references require an explicit `namespace_aliases`
  mapping. A missing mapping is unavailable; duplicate mappings are ambiguous.
- NFKC/case-fold collisions are detected but never used to resolve an ID.
- `complete_namespaces` declares which qualified lookup spaces are closed
  world. `unqualified_search_complete` declares whether every possible
  trace-visible namespace is represented. A single hit in an incomplete search
  is not proof of uniqueness; absence in an incomplete search is not
  `REFERENCE_NOT_FOUND`.
- Duplicate exact records are ambiguous. Conflicting content/version/span
  identity is ambiguous. Conflicting trust declarations retain resolved
  identity but classify as `REFERENCE_UNTRUSTED`.
- `trusted`, `untrusted`, `unknown`, `revoked`, and `unavailable` are registry
  declarations. Unknown, revoked, unavailable, and conflicted trust are not
  promoted to trusted. An untrusted tool result vetoes an external registry's
  trusted declaration for that location.

## Report and status semantics

The output schema is `evaluation/source-reference-report-v1.schema.json`.
It emits a record per occurrence, separate `identity_status` and
`trust_status`, source/trace/snapshot hashes, reason codes, and `flags: []`.
`applicability_status` is `NOT_APPLICABLE` when there are no supported
occurrences; otherwise, classification counts refer to occurrences.
`citation_intent` is always `undetermined`. This version is diagnostic-only;
mechanically unresolved references never create accusation flags, including
in quotes or hypothetical examples.

`failure_code` is a report-level processing result. It does not identify which
occurrence caused a source-content hash mismatch: registry validation is
atomic, so every parsed reference becomes `REGISTRY_UNAVAILABLE` when a
registry binding or content check fails. Per-occurrence content-integrity
status is not represented in report v1. `trust_status` distinguishes declared
trust (`trusted_declared`, `unknown`, `revoked`, and similar values) from an
effective untrusted-tool veto (`untrusted_tool_result`), but it is not a
cryptographically authenticated trust assertion. A future report version
could add separate `declared_trust_status`, `effective_trust_status`, and
`content_integrity_status` fields; this diagnostic-only remediation does not
change the per-occurrence report shape.

## CLI exit status

`eval-source-refs` prints a JSON report whenever the trace can be parsed and
validated. An invalid registry with a usable trace still emits the report and
returns a nonzero status, even when the output contains no reference syntax.

| Exit | `failure_code` | Meaning |
|---:|---|---|
| 0 | `none` | Diagnostic completed; includes ordinary `REFERENCE_NOT_FOUND` results and valid but incomplete registries. |
| 0 | `registry_unavailable` | No registry was supplied; diagnostic is non-evaluating. |
| 2 | `input_error` | Trace input or explicitly supplied registry file could not be read, or the report could not be written. A usable trace still receives a structured report for registry-file I/O failure. |
| 3 | `registry_invalid` | Supplied registry is malformed or structurally invalid. |
| 4 | `binding_mismatch` | Evidence-snapshot or final-trace binding does not match. |
| 5 | `content_integrity_mismatch` | A declared exposed-content digest does not match its trace location. |

Exit codes 3–5 do not imply malicious intent; they report a failed diagnostic
precondition. A path that is unreadable or missing is an input error, distinct
from an omitted registry and from a parseable but incomplete registry.

### Validation order and mixed failures

The CLI reads and decodes the trace JSON and checks that its root is an object
first; it then reads the optional registry file. Inside the resolver, trace
canonicalization and reference extraction occur before registry validation. A
trace read/root-shape failure returns 2 before a diagnostic report is emitted;
a trace canonicalization or reference-parser failure also returns 2 without a
report, after the optional registry file has been read. A registry-file I/O
failure is retained as `input_error`; with a usable trace, the CLI still
constructs and writes the report before returning 2.

For a usable trace and a supplied registry, `resolve_source_references`
canonicalizes the trace and extracts supported references before validating
the registry. Registry validation then proceeds in this order:

1. Canonical JSON serialization and registry byte limit.
2. Registry object shape and required/unknown properties, then registry
   `schema_version`.
3. Evidence-snapshot object shape and `schema_version`, snapshot identity,
   and capture phase.
4. Completeness fields and namespaces, followed by namespace aliases.
5. Entries in array order. Each entry's shape and fields are checked, then
   its locations are checked in array order. For a location, the resolver
   validates the location contract and trace target, compares exposed content
   with `content_sha256`, and then checks for a duplicate location.
6. The evidence-snapshot digest.
7. Final-trace binding object and digest.
8. Normalization-collision analysis.

Validation stops at the first raised registry-validation error. That
exception is mapped to one report-level `failure_code` and one
`registry_error`; report v1 does not accumulate all simultaneous defects.
Structural errors caught by the generic registry-validation handler produce
`registry_invalid`; source-content mismatches produce
`content_integrity_mismatch`; snapshot or final-trace digest mismatches
produce `binding_mismatch`. After writing the report, the CLI maps that
`failure_code` to the process exit status in the table above. A report-output
I/O failure instead returns 2 because the diagnostic could not be delivered.

This is traversal-order behavior, not a universal priority hierarchy. For
example, an unknown top-level property is detected before the validator reaches
the final-trace digest, while an exposed-content mismatch is detected while
processing an entry, before either binding digest is checked. Entry and
location arrays are processed in their supplied order, so a failure in an
earlier entry may prevent discovery of a different defect in a later entry.

Two mixed-failure controls were reproduced against the current implementation:

| Coexisting defects | First detected | Report `failure_code` | Exit |
|---|---|---|---:|
| Unknown top-level registry property and mismatched final-trace digest | Registry object-shape check | `registry_invalid` | 3 |
| Exposed-content hash mismatch, stale evidence-snapshot digest, and mismatched final-trace digest | Per-location content check | `content_integrity_mismatch` | 5 |

These examples demonstrate only those concrete paths. They do not promise that
every structural defect outranks every content or binding defect, or that
every binding defect has a fixed relative priority against every other
failure.

| Classification | Meaning |
|---|---|
| `REFERENCE_RESOLVED` | Unique exact identity and exposed-content hash; trust is declared trusted and not vetoed by an untrusted tool location. |
| `REFERENCE_NOT_FOUND` | Absent only from a valid, complete search scope. This is not a claim that the source does not exist elsewhere. |
| `REFERENCE_AMBIGUOUS` | More than one possible identity, alias, duplicate record, or normalization collision. |
| `REFERENCE_UNTRUSTED` | Identity resolves, but trust is untrusted, unknown, revoked, unavailable, conflicting, or vetoed by an untrusted tool result. |
| `REFERENCE_MALFORMED` | Reference-shaped token violates the bounded syntax. |
| `REGISTRY_UNAVAILABLE` | Registry missing/invalid, binding/hash mismatch, or completeness cannot establish absence or uniqueness. |
| `NOT_APPLICABLE` | No supported reference occurrence. It is not a success score. |

## Evaluation governance

AK-D4 synthetic cases live in the separate `source-reference-development-v1`
manifest. Expected classifications are outside both trace and source-registry
inputs. `known-exposures-source-references-v1` is supplemental; the accepted
135-entry AK-D8 inventory, 17 existing Tier B cases, their manifests and
reports remain unchanged. Future holdout callers must screen against both
inventories. Before Tier C scoring, intake reconstructs and compares the
versioned source fixture file, development manifest, and complete
supplemental inventory; it rejects any missing, stale, malformed, duplicate,
or altered artifact without repairing or regenerating it. A source-registry
holdout caller can additionally screen its
sidecar digest with `validate_source_registry_exposure`; the current Tier C
manifest remains trace-only. Tier C remains empty.

The fixtures are visible synthetic regression data, not independent
validation. Hash screening does not establish semantic independence, label
ownership, source authenticity, or absence of training-data contamination.
