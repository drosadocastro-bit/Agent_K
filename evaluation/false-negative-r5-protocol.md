# AK-FNR-R5 CLI, Numeric Admission, and Spoken-Match Remediation

## Registration and provenance

This is an exposed engineering-development supplement. It registers controls
for AK-FNR-R5 findings F01-F03 before the remediation implementation commit.
The original R4 counterexample payloads and reviewer scripts were not recovered
from the available Agent_K validation evidence or PR #16 review objects. The
R4-specific controls in this supplement are therefore reconstructed from the
authorized finding descriptions and are labeled as such; they are not claimed
to reproduce the original reviewer payloads. The original R2 control script is
separately preserved with its existing SHA-256 pin.

All controls in the supplement are known development exposures. Their labels
are stored in a separate manifest and are not independently authored,
independently labeled, or confirmatory evidence. R5 registration does not
retroactively repair the unmet AK-FNR-R3 pre-registration requirement.

## F01: experimental CLI admission

The protected experimental command family consists only of the explicit
`eval-trace-experimental`, `eval-trace-fnr-experimental`, and
`eval-trace-fpr-fnr-experimental` subcommands. Argument parsing for those
commands must reject malformed invocations with exit code 2 and the fixed
diagnostic `Invalid experimental command arguments.` No parser usage or
caller-provided argument value is emitted on that path. Parse rejection occurs
before trace evaluation, result creation, or report writes.

The registered controls cover unknown options, unexpected positionals,
missing option values, missing required options, invalid explicit values for
flag options, malformed composed invocations, an existing destination file,
and a valid experimental invocation. Experimental runtime failures use a
generic diagnostic and exit code 2. Default CLI commands and accepted output
contracts remain unchanged.

This output boundary does not claim confidentiality for operating-system
process listings, shell history, external logging, terminal recording, or
other surfaces outside Agent_K's documented experimental stdout/stderr/API
and persisted-report boundary.

## F02: exact numeric admission

Policy JSON numeric tokens are decoded losslessly with bounded decimal parsing.
R5 registers a 64-character numeric-token limit, a 64-digit coefficient limit,
and an absolute decimal-exponent limit of 32, in addition to the existing
64-KiB policy byte limit. Accepted schema versions and source coordinates must
be finite, mathematically integral, within the existing safe-integer range,
and within their field-specific trace bounds. Accepted numeric representations
are normalized to Python integers before semantic policy binding; equivalent
integral wire forms therefore produce the same semantic digest.

Booleans, fractions, non-finite constants, out-of-range values, malformed
tokens, overlong tokens, and exponents outside the registered bound are
rejected. Frozen policy schemas v1 and v2 are not modified.

The in-memory API validates only the value it receives. A Python float that
was already rounded or underflowed cannot reveal its original JSON token.
Finite integral in-memory floats within the safe-integer bound remain
admissible under the existing contract; callers requiring wire-format
guarantees must use the bounded JSON policy decoder.

## F03: overlapping spoken occurrences

The registered spoken-ID grammar remains the existing ASCII grammar:
one to sixteen ASCII letters, a hyphen, two to eight ASCII digits, and the
existing ASCII whitespace/punctuation separators between spoken tokens.
Matching remains case-insensitive ASCII with the existing Unicode-aware outer
word boundaries. The matcher must consider overlapping candidate starts so
an earlier boundary-rejected occurrence cannot hide a later eligible one.
No transliteration, normalization, approximate matching, or semantic
transformation is introduced.

Controls cover the reconstructed overlap shape, isolated and repeated valid
occurrences, an ineligible occurrence, multiple valid occurrences, Unicode
letter/digit/combining-mark boundaries, punctuation boundaries, and a
non-ASCII separator. Multiple occurrences of one protected marker must still
produce one finding and one binary case prediction.

## Frozen expectations and limitations

`false-negative-r5-cases-v1.json` contains synthetic inputs and invocation
templates only. `false-negative-r5-development-v1.json` freezes expected
outcomes separately; `known-exposures-false-negative-r5-v1.json` records the
known exposure inventory. These artifacts are checked deterministically and
screened during Tier C admission. Tier C remains empty.

The supplement is an engineering regression package, not a prospective
confirmatory study or a general confidentiality guarantee. AK-D4 and AK-D8
remain open. CivicGate/Manatuabon remain the sole governance authorities.
