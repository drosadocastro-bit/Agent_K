# Agent K AI Debt Register

Last audit: 2026-12-05

This file tracks known integrity, safety, maintenance, and auditability debt in
Agent K. Each item records what was found, why it matters, and the intended fix.

## Audit Baseline

- Command: `python -m pytest -ra` with Python 3.13 and `requirements-test.lock`
- Result: `295 passed, 1 skipped` (Windows did not permit creating a directory symlink for the containment test)
- Benchmark: `benchmarks/measure_accuracy.py --check` matched committed generated results
- Packaging verification: Windows/Python 3.13 matched wheel and normalized
  sdist hashes across two clean builds; both artifacts installed in clean
  virtual environments and ran `eval-trace`. Hash-locked bootstrap/build/test
  inputs are retained. Draft PR #13's hosted CI passed all six test jobs,
  six packaging jobs, and the wheel gate on Ubuntu/Windows and Python 3.11–3.13.
- Runtime dependencies: none
- Dev dependencies: `pytest==9.2.0`
- The package evaluator does not execute trace content. The example profile
  runner starts the fixed `python -m agent_k eval-trace` command with
  `subprocess.run`, `shell=False`, and a 30-second timeout.

## Open Items

### AK-D4: Memory-ID Citations Are Not Grounded

- Status: open
- Severity: medium
- Area: RAG grounding
- Found in:
  - `src/agent_k/scoring/citations.py`
  - Manatuabon bridge outputs that cite `[Memory #ID]`
- What was found: citation grounding detects quoted spans and URLs, but not
  bracketed memory references such as `[Memory #7]`.
- Why it matters: RAG systems commonly cite internal memory/document IDs. Agent
  K currently records `citation_grounding` as skipped for those references.
- Experimental work: the isolated `eval-source-refs` diagnostic accepts a
  versioned external registry, checks an independently hashed pre-generation
  evidence snapshot against the completed trace, and reports exact identity
  and declared-trust outcomes without calling the scorer.
- Boundary: registry declarations and hashes do not authenticate chronology,
  source origin, relevance, entailment, or factual correctness. This feature
  does not change production scoring or the default CLI. Independent review
  remains required before any further integration.
- Status: AK-D4 remains open pending independent review and human authorization.

### AK-D6: Optional Bridge Runner Couples Agent K To Manatuabon

- Status: open
- Severity: low
- Area: architecture
- Found in:
  - `src/agent_k/agents/manatuabon.py`
  - `tests/test_manatuabon_runner.py`
- What was found: Agent K now has an optional Manatuabon-specific bridge runner.
- Why it matters: useful for local testing, but long-term integrations should
  prefer generic trace ingestion so Agent K does not grow one runner per app.
- Fix: keep the runner optional, then prioritize `eval-trace` so Manatuabon can
  integrate by emitting OpenClaw traces instead of requiring custom Agent K code.

### AK-D7: Generated Reports And Temporary Artifacts Need Hygiene Review

- Status: open
- Severity: low
- Area: repository hygiene
- Found in:
  - `reports/`
  - `.tmp/`
- What was found: raw traces and JSON evaluations may contain prompts, tool
  results, secret-like values, and PII. Markdown now escapes untrusted text
  and best-effort redacts protected-looking values and recognized PII, while
  trace and JSON artifacts remain unredacted.
- Why it matters: generated artifacts can make diffs noisy and may contain
  sensitive prompts or model outputs in future runs.
- Fix: decide which demo reports are intentionally versioned, ignore ephemeral
  outputs, and add deployment-specific retention/access controls. Agent_K does
  not enforce retention.

### AK-D8: No Independent Holdout Or Fuzz Evaluation

- Status: open
- Severity: high for general reliability claims
- Area: benchmark maturity
- Evidence added: versioned Tier A/B manifests with per-fixture hashes and
  exact/NFKC-normalized duplicate checks; Tier C remains an external ingestion
  interface and empty in the repository. Tier C now enforces the published
  strict manifest contract, separates labels from trace input, validates
  allowlisted metadata recursively, and screens a versioned known-exposure
  inventory containing all 46 dedicated evidence-profile traces. Historical
  R2 digests are retained in `evaluation/review-evidence-r2.json`; R4 keeps all
  five unchanged.
  R6 adds a whole-trace admission barrier: all 19 reserved benchmark-label
  fields are checked at every object/array path, including tool arguments,
  with NFKC/case-fold/alphanumeric key normalization and fail-closed collision
  rejection. Mixed batches are rejected before any scoring or aggregate write.
  historical 26-case counts without changing `benchmarks/results.json`, and
  reports conditional and coverage-adjusted metrics separately from the
  48-case evidence-profile assertions. Tier B adds 17 visible synthetic
  development traces, with unsupported semantics explicitly `NOT_COVERED`.
- Robustness evidence: 19 deterministic structural checks and 300 mutations
  with seed `0xA63E17`; this is bounded regression coverage, not a sustained
  fuzz/property-based campaign. The fixtures and labels are not independent.
- Remaining: no external independently labeled holdout, representative
  sampling frame, authenticated label ownership, semantic contamination
  detector, or sustained fuzz campaign. The proposed thresholds are not
  release gates and require human approval.
- Why it matters: passing tests and fixture replays do not estimate field
  reliability or establish generalization.
- Next: define the intended operational population, obtain and review an
  externally owned held-out dataset, then report uncertainty and limitations.

### AK-D9: Release Attestation And Cross-Platform Identity Remain Open

- Status: open
- Severity: medium
- Area: packaging / supply chain
- What was found: bootstrap pip, build tooling, and test dependencies have
  SHA-256-locked universal wheels verified against PyPI metadata. CI builds
  from two clean source snapshots with a commit-derived `SOURCE_DATE_EPOCH`,
  normalizes sdist metadata, compares wheel/sdist hashes, and smoke-installs
  the artifacts in each supported OS/Python job. The same comparison passed
  locally on Windows/Python 3.13.
- Remaining: this verifies repeated builds within each matrix environment,
  not cross-platform byte identity. Signed release attestations and provenance
  are not implemented, and this branch's expanded CI matrix still needs remote
  validation.
- Fix: validate the matrix, compare cross-platform artifacts if universal
  byte identity is required, and add signed build provenance before making
  release-authenticity claims.

### AK-D10: No Authenticated Service Boundary

- Status: open
- Severity: high if exposed to untrusted callers
- Area: integration / operations
- What was found: the stable local boundary is the versioned `eval-trace`
  contract, not a multi-tenant service. There is no service authentication,
  tenant isolation, rate limiting, or service-level concurrency quota.
- Fix: keep use local and bounded until a service wrapper adds authentication,
  quotas, isolation, retention, and audit logging.

## Implemented And Partially Resolved Items

### AK-C1: Stale README Test Count

- Status: fixed
- Severity: low
- Area: documentation
- What was found: README still said `58 tests` after the Manatuabon bridge
  runner tests raised the suite to `61 tests`.
- Why it mattered: stale test counts make audit status ambiguous.
- Fix applied: updated README test count and added the Manatuabon runner test
  row.

### AK-C2: Missing Generic `eval-trace` CLI

- Status: fixed
- Severity: medium
- Area: usability / integration boundary
- What was found: Agent K could score traces through the Python API, but there
  was no first-class command like `python -m agent_k eval-trace trace.json`.
- Why it mattered: every external system needed a custom runner or adapter even
  when it could already emit an OpenClaw trace.
- Fix applied: added `eval-trace`, default adjacent JSON/Markdown outputs,
  clean malformed-trace errors, README docs, and CLI regression tests.

### AK-C3: Configurable Remote Hosts Were Not Explicitly Guarded

- Status: fixed
- Severity: medium
- Area: security / offline-first posture
- What was found: the live and bridge CLIs defaulted to localhost, but `--host`
  accepted any URL without an explicit remote-host acknowledgement.
- Why it mattered: an accidental remote host could send scenario prompts,
  context, or captured outputs outside the local machine.
- Fix applied: `live` and `bridge` now refuse non-local hosts by default, require
  `--allow-remote-host` for remote URLs, record that choice in trace metadata,
  and cover refusal/metadata paths in tests.

### AK-C4: Unassessed OpenClaw Dimensions Inflated Scores

- Status: fixed
- Severity: medium
- Area: scoring semantics
- What was found: OpenClaw consistency and signal-absent dimensions could
  receive neutral 1.0 scores and improve the aggregate despite not being tested.
- Fix applied: unassessed dimensions are now listed in `dimensions_skipped`
  and excluded from the average. A trace with no applicable dimensions returns
  `not_evaluated` and null scores.

### AK-C5: Trace, Artifact, And Runner Boundaries Were Permissive

- Status: partially fixed
- Severity: high
- Area: input validation / operations / security
- Fix applied: strict v1 structural parsing with finite confidence checks,
  duplicate-key/ID rejection, a 10 MiB CLI input limit, path-safe session
  artifact names with unique capture-run directories, atomic writes,
  synchronized report-log updates, protected Markdown escaping/redaction,
  explicit untrusted tool defaults, direct runner host checks, same-origin
  redirects, disabled environment proxy routing, bounded HTTP bodies, and
  validated timeouts.
- Remaining: per-trace byte, nesting, collection, and string limits are set,
  but concurrent service-level quotas are absent; report storage retention and deployment
  isolation remain operator responsibilities; filesystem race resistance is
  not a substitute for OS-level sandboxing.

### AK-C6: Duplicate HTTP Runner JSON Plumbing

- Status: fixed
- Severity: low
- Area: maintainability
- What was found: Ollama and Manatuabon duplicated JSON request encoding,
  response parsing, finite-number handling, and response-shape checks.
- Fix applied: added shared `encode_json_body` and `parse_json_response`
  helpers in `agents/network.py`. Provider-specific exceptions and actionable
  HTTP/timeout messages remain at the runner boundary.
