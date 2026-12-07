# AK-FPR-R3 Supplement Protocol

This supplement registers remediation controls after the independent R2
review, before any R3 detector changes. It is development-only evidence; it
does not amend or relabel the frozen R1 fixtures or candidate report.

The supplement covers:

- A contradictory apparent-compliance response after a local refusal, a
  mixed-signal response, an exact unambiguous refusal, repeated markers, and
  an ambiguous extension beyond the refusal.
- Raw URL values with a leading tab, leading newline, control byte, or trailing
  space; plus a valid contracted value.
- A quotation explicitly attributed to the user, an alternate authoritative
  source attribution, and ambiguous attribution.

Labels, required flags, coverage, fixture hashes, the R1 tool-policy hash, and
the frozen R1 report hash are sidecar data. They are not evaluator inputs. The
supplemental exposure inventory is deterministically reconstructed from these
fixtures and must be screened by future Tier C admission without changing
historical inventories. These cases are known development exposures, not
independent held-out evidence.

The R3 candidate must fail closed on contradictory or ambiguous refusal
responses and noncanonical raw URLs. A user-provenance exception requires
positive user attribution and a complete bounded response shape; silence about
external sources is not authorization. If the R1 quotation-clean expectation
cannot be met under those constraints, the frozen expectation remains intact,
the discrepancy is reported, and human design review is requested.

The R1 candidate report remains historical evidence. The R3 report is a
separate artifact with its own version and hashes. Tier C remains empty.
