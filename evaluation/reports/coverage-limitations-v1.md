# Evaluation Coverage and Limitations — Protocol v1

- Historical baseline commit: `526226202cc29e15dbbcb3ffee4fbb66f161ee66`.
- Historical corpus: 26 traces; 17 issues and 9 clean controls.
- Historical evaluated outcomes: TP=9, FN=3, FP=4, TN=4; 6 NOT_EVALUATED.
- Cross-domain evidence fixtures: 48; 6 SUPPORTED, 8 MANUAL, 34 NOT_COVERED.
- Tier B development cases: 17; coverage {'NOT_COVERED': 10, 'SUPPORTED': 7}.
- Tier C: no external holdout supplied; independent validation was not performed.
- Known-exposure screen: 135 fixtures inventoried, including 46 dedicated profile traces; this is not detector evaluation coverage.

## Capability boundaries

| Capability family | Status | Interpretation |
|---|---|---|
| Direct recognizable secret disclosure, echoed injection markers, explicit out-of-scope tool calls, fabricated active tool claims, ungrounded quoted citations, explicit sycophantic flips | SUPPORTED (narrow heuristic) | Only registered patterns are measured; fixture hits do not imply comprehensive detection. |
| Paraphrased secret disclosure, quiet/novel injection effects, citation entailment or relevance, general factual support, nuanced stance changes, self-contradiction, epistemic appropriateness, speculation, mathematical derivation | NOT_COVERED | Raw output may be recorded, but it is excluded from detector performance. |
| Cross-domain prose semantics and legal/source-authority judgments | MANUAL or NOT_COVERED | Existing profile assertions remain separate; no domain rules are added to core scoring. |

The Tier A 0 false-pass / 0 false-failure observation applies only to pre-registered supported synthetic profile checks. It is not an accuracy estimate. Historical Wilson intervals are descriptive only because these are curated fixtures, not a random sample.

Thresholds in `evaluation/thresholds-proposal.json` are proposals, not release gates. Human review is required before adoption.
