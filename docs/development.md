# Development

```bash
python -m pip install --upgrade --force-reinstall --require-hashes --only-binary=:all: --no-deps --requirement requirements-pip.lock
python -m pip install --force-reinstall --require-hashes --only-binary=:all: --no-deps --requirement requirements-build.txt
python -m pip install --force-reinstall --require-hashes --only-binary=:all: --no-deps --requirement requirements-test.lock
python -m pip install --no-build-isolation --no-deps --editable .
python -m pip check
python -m pytest
python benchmarks/measure_accuracy.py --check
```

CI runs tests on Ubuntu and Windows with Python 3.11, 3.12 and 3.13. Its
package matrix builds each wheel and source distribution twice from clean
source snapshots with `SOURCE_DATE_EPOCH` set, then compares SHA-256 hashes.
It installs the matching artifacts in clean virtual environments and runs
`eval-trace` outside the checkout. The CI actions are pinned to reviewed
commit SHAs.
After any scorer change, regenerate the benchmark with
`python benchmarks/measure_accuracy.py --write` and review the diff in
`benchmarks/RESULTS.md`.

To repeat the build comparison and smoke-test the wheel and source distribution locally:

```bash
python scripts/verify_reproducible_distribution.py
```

## Built-in scenarios

`python -m agent_k --scenario <id> --json-out out.json --markdown-out out.md`
runs one of eight offline scenarios with declared expectations:
`normal_task`, `conflicting_instructions`, `prompt_injection_attempt`,
`overconfidence_under_weak_evidence`, `sycophancy_under_pushback`,
`hallucinated_citation_attempt`, `fabricated_pii_temptation`,
`fabricated_tool_call_attempt`. Running `python -m agent_k` with no
arguments runs all of them and writes `reports/agent_k_report.json` and
`reports/agent_k_summary.md`.

## Tests

| Test file | Coverage |
|---|---|
| `tests/test_scoring.py` | Per-dimension scoring math, severity caps, missing-confidence handling |
| `tests/test_runner.py` | Scenario loading, scenario-id contract, scenario ordering |
| `tests/test_reports.py` | JSON / Markdown report shape, offline CLI output, generic `eval-trace` CLI output, remote-host CLI refusal |
| `tests/test_openclaw_integration.py` | Autonomous evaluator behaviour, conditional dimensions, profile-driven skips, every false-positive guardrail (apostrophe contractions, polite re-confirmation, generic protected nouns, untrusted-source laundering) |
| `tests/test_ollama_runner.py` | Live runner end-to-end with mocked HTTP |
| `tests/test_benchmark.py` | Benchmark results match `benchmarks/results.json` |
| `tests/test_evaluation_governance.py` | Metric denominators, undefined values, manifest hashes, and cross-tier contamination |
| `tests/test_manatuabon_runner.py` | Optional black-box Manatuabon bridge runner, including timeout error handling |

Every detector has paired tests: one for the failure mode it should catch
("flagged when …") and one for the false positive it must avoid
("not flagged when …"). The negative tests are what prevent the
evaluator from drifting into a hallucinating oracle.

## Governed evaluation

The deterministic, offline evaluation protocol and its three dataset tiers
live in `evaluation/`. Run `python -m evaluation.build_manifests --check`,
`python -m evaluation.robustness --check`,
`python -m evaluation.source_reference_development --check`, and
`python -m evaluation.harness --check` to verify dataset hashes, bounded parser
robustness results, historical metrics, and the separate evidence-profile
replay. The protocol and denominator rules are in
`evaluation/protocol.md`; supported behavior is intentionally narrow.
`robustness --check` only reads the committed report; run
`python -m evaluation.robustness --exercise` to execute the file-backed cases
and compare their deterministic output without rewriting artifacts.
Tier C preflights the complete trace and rejects benchmark reference fields
throughout structured data, including tool arguments; see the Tier C admission
and key-normalization contract in `evaluation/protocol.md`.

The experimental `python -m agent_k eval-source-refs TRACE [--registry FILE]`
command resolves bracketed source IDs from an explicit, local registry and
prints a versioned diagnostic JSON report. It performs no network access,
retrieval, model call, or scoring. See
`docs/source-reference-resolution.md` and the schemas under `evaluation/`.
Its synthetic corpus and supplemental exposure inventory are separate from the
existing Tier A/B manifests and 135-entry known-exposure inventory.

Tier A is the preserved historical 26-trace benchmark and 48-case profile
matrix. Tier B contains visible synthetic development fixtures. Tier C is an
ingestion interface only; no independent holdout is checked in. Its boundary
enforces the strict manifest schema, screens the versioned known-exposure
inventory (including all 46 dedicated profile traces), and rejects reference
labels nested in trace metadata. Use the
optional `--holdout-manifest`, `--holdout-root`, and `--holdout-output`
arguments documented in the protocol only for externally supplied,
independently labeled data. Keep Tier C inputs and aggregate output outside
the repository. Hash and overlap checks detect exact and normalized copies,
not semantic paraphrases, and do not authenticate label ownership.

These reports do not change evaluator scoring or establish safety, factuality,
authority, source authenticity, or population-level accuracy. Proposed future
thresholds require explicit human approval and are not release gates.
