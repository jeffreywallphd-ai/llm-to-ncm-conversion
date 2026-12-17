# Seed20261208 paired development at500 — 2026-12-08

Status: interim. The last expanded arm completed its scheduled halfway
evaluation; checkpoint500 is being written. The fixed1,000-update endpoint,
paired frozen replication test and overall three-pair assessment remain pending.

| Same seed,500 updates, physical8/commit8 | Long /256 | Code /128 | Sorting /32 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay | 205 | 123 | 0 | 89 | 383 |
| Expanded data | 219 | 126 | 0 | 92 | 384 |

Expanded gains15 long cases and loses one relative to replay: net14 cases,
+5.47 percentage points, with descriptive paired case-bootstrap95% interval
[2.73,8.59] points. Short retention gains six and loses three: net+2.34 points,
interval[−1.56,6.25]. Long gains comprise two clamp, one list-code, five copying
and seven JSON cases; the loss is one copying case. Short gains are two area,
two multiplication and two sorting cases, with three linear cases lost.
Repeated development looks and reused shared-family conversations limit these
case intervals; they exclude training-seed variation and do not replace the
registered fixed-endpoint replication test.

The paired long advantage narrows from37 cases at250 to14 at500. Replay improves
184→205 while expanded declines221→219. Expanded short retention declines96→92.
The actual case changes are two long gains and four losses: chain64 and JSON43
improve, while clamp66, copying29/35 and JSON28 regress. Short improves on two
sorting cases but loses two area, three linear and one multiplication case.
Preserve the better250 snapshot and these regressions without selecting a
checkpoint or changing the registered endpoint. The larger early contrast
mainly reflected a weak replay prefix; it was not a final repeatability result.

Expanded copying is30/32, fields32/32, JSON31/32, branch31/32, chain32/32,
clamp31/32 and list code32/32. Branch47 still emits the invalid `x x` expression.
Clamp66 now uses803 instead of813 for its positive bound and passes six of eight
isolated tests. Copying29 drops88; copying35 substitutes38 for48. JSON28
substitutes77 for72. The earlier chain688→68 error and JSON43 omission are fixed.
All384 expanded answers reach genuine EOS, so its measured failures concern
content and syntax rather than stopping on this cohort. Replay reaches EOS on
383/384 cases; its already incorrect JSON47 remains capped at128 tokens.

Sorting remains0/32. All32 answers parse as integer sequences,28 have16 items,
two preserve the reference multiset and five are ascending. None satisfies the
complete task. Correct lengths were29/32 at250; secondary structural measures
must not substitute for the unchanged strict correctness outcome. Short92 is
four below the old20,000-update prior's96, with three gains and seven losses
relative to that prior. It remains48 cases above common650, comprising51 gains
and three losses. All32 short code cases pass functional and formatting checks.

Both actual500-update traces match their sealed draws and reported exposures:
23,401 supervised positions,2,161 EOS anchors,8,796 short and14,605 long
positions, with4,000 native views per arm. Every update has eight views and all32
recorded hierarchy gate gradients/losses are finite. These prefixes match within
this seed; different seeds share the complete1,000-update bank, not identical
interim shuffled prefixes. The500 minibatch text CE is0.00110689; low sampled
gold-prefix loss does not imply monotonic complete-answer improvement.

All384 current cases, both starting panels, hashes, contracts, rosters, decoded
tokens, genuine EOS, physical-eight-slot/all32-update geometry and strict
aggregates pass independent verification. Paired development and same-case
250→500 changes consume the audited panels. Content parsing uses stored isolated
code outcomes and executes no generated Python on the host. Recovery400 is
committed; checkpoint500 completion will be observed separately. No model failure,
source/configuration change or outcome replacement was observed.

Continue the unchanged [protocol](block8_seed_replication.md) through1,000 and
the final paired tests. The sorting/commitment diagnostic remains a conditional
next direction, not a selected intervention. No automatic winner, reliable
seed-population interval, broad quality, isolated mechanism or speed claim follows.

Evidence under
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-expanded-0500.json` and replay's matching case audit.
- `paired-development-20261208-0500.json`: exact paired changes and intervals.
- `changes-20261208-expanded-0250-0500.json`: preserved within-arm gains/losses.
- `content-20261208-expanded-0500.json`: numeric structure and remaining errors.
- `report-prefix-verification-20261208-paired-0500.json`: actual500 traces/exposures.
- `observed-step-20261208-expanded-0500.json`: optimizer500/recovery400 observation.
- `report-sources-20261208-expanded-0500.json`: report provenance and finite limits.
