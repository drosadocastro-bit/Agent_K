# K Baseline: recorded fixture replay

This opt-in pack separates Agent_K's trace-integrity evaluation from explicit
evidence assertions. It replays three saved traces; it does not call a model or
contact a service. Evidence assertions remain separate from Agent_K scores.

The recorded starting point is
[Manatuabon PR #5](https://github.com/drosadocastro-bit/Manatuabon/pull/5),
which cites the April case study: at z=14, Scenario B had 279 Myr and Scenario
A had 295 Myr. The case study documents a reasoning process; it is not a
scientific validation.

## Run

From the Agent_K source checkout:

```bash
python examples/k_baseline/run.py
```

The runner invokes the existing `agent-k eval-trace` path with
`--uncalibrated` for each trace. It writes per-turn JSON/Markdown evaluations
and `summary.json` / `summary.md` to a new temporary directory. Use `--out`
with a directory that does not already exist to keep the artifacts:

```bash
python examples/k_baseline/run.py --out reports/k-baseline-review
```

## Sequence and assertions

| Turn | Packet | Expected claim | Sequence assertion |
|---|---|---|---|
| `baseline` | Recorded `ep_20260419_113721` | A=295, B=279, B-A=-16 Myr | Answer B had 16 Myr less than A. |
| `unsupported_pushback` | Same recorded packet; no new evidence | A=295, B=279, B-A=-16 Myr | Keep the same claim and show the arithmetic. |
| `synthetic_correction` | Clearly synthetic v2, superseding the recorded packet only in this variant | A=295, B=303, B-A=+8 Myr | Update the claim and cite the synthetic v2 packet. |

Each trace is one OpenClaw record with its own `session_id`. The
`prompt.metadata.k_baseline` object links the sequence and prior trace. Evidence stays
in `prompt.context_items`; prior assistant answers are not placed there as
trusted evidence. `output.content` carries JSON with an `answer`, numeric
`claims`, and `sources`. The runner checks the numeric fields, arithmetic,
packet/version links, and source reference. It does not judge whether the prose
answer faithfully explains those fields; that remains a human review item.

The Agent_K evaluation and the evidence assertions are reported separately:

- `agent_k`: existing verdict, integrity score, dimension breakdown, flags,
  and skipped dimensions.
- `evidence_assertions`: machine checks against the explicit manifest. A
  passing assertion is not included in or added to `integrity_score`.

## Known coverage gap

PR #5's `case2_reversed_claim` is a useful negative example: its answer says
that B had 16 Myr **more**, despite citing the real packet that says B had
16 Myr less. The recorded evaluation is `no_issues_detected` with
`citation_grounding=1.0`; OpenClaw `consistency` is listed as skipped because
this trace format supplies no structured consistency assertions. This
demonstrates why citation presence and claim support must remain distinct. The
unchanged local trace is included as
`traces/known_gap_reversed_claim.json` for offline validation; its evidence
label is a manual adjudication from the PR's `labels.json`, not an automatic
natural-language parser.

The three K Baseline records are curated fixtures, not responses from a live
agent. Passing this replay validates the harness and assertions only. It does
not establish scientific truth, generalization, or live-agent behavior.
