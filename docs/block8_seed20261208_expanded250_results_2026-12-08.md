# Seed20261208 paired development at250 — 2026-12-08

Status: interim. The final expanded-data arm completed its scheduled250-update
evaluation and resumed training. Its fixed1,000-update endpoint, paired frozen
replication test and the enclosing three-pair assessment remain pending.

| Same seed,250 updates, physical8/commit8 | Long /256 | Code /128 | Sorting /32 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay | 184 | 107 | 0 | 88 | 384 |
| Expanded data | 221 | 126 | 0 | 96 | 384 |

Expanded gains39 long cases and loses two, net37 cases or+14.45 percentage points.
The descriptive paired conversation-bootstrap95% interval is[10.55,18.75] points.
Short retention gains nine and loses one, net+6.25 points, interval[2.34,10.94].
These are repeated development looks on reused shared-family conversations;
case intervals exclude training-seed variation and do not replace the registered
fixed-endpoint replication test.

The earlier additional seed's250 comparison was219 versus207, net12 long cases.
The current net37 effect is25 cases larger: expanded is two cases higher while
replay is23 lower. Thus the larger early contrast mainly reflects the weaker
control prefix, rather than an equally large change in expanded capability.
The current replay already recovered to208 at its fixed1,000 endpoint. Keep
those results and compare the two current arms at the same registered endpoint;
do not project the250 effect into a final seed-repeatability result.

Long gains comprise21 code cases,11 copying cases and seven JSON cases. The two
losses are one branch and one chain-code case, leaving net19 code gains. Expanded
scores32/32 copying,32/32 fields,31/32 JSON,31/32 branch,31/32 chain,32/32 clamp
and32/32 list code. Short96 matches the original20,000-update prior's aggregate
on this panel, but comprises four gains and four losses relative to that prior.
Relative to common650, short retention gains53 and loses one. All32 short
functions satisfy both isolated functional and strict formatting checks.

Sorting remains the main unresolved content failure. All32 answers parse as
integer sequences and29 have exactly16 items, compared with17 for replay.
However, only one preserves the reference multiset, none is ascending, and none
is correct. Improved length alone does not establish successful sorting.
Copying is now fully correct. JSON43 merges/drops values: the final reference
values30,17 become37. Chain64 uses68 instead of688 and fails all eight isolated
functional tests. Branch47 still emits the invalid `x x` expression. Every answer
reaches genuine EOS, so these failures are not attributed to truncation/stopping.

The two actual250-update traces match their sealed draw prefixes and reported
exposures:11,690 supervised positions,1,075 EOS anchors,4,422 short and7,268 long
positions, with2,000 native views per arm. Each update has eight views; eight is
not the cumulative prefix count. All32 hierarchy gate gradients and recorded
losses are finite at every update in both prefixes. Prefix budgets are equal
within this seed; different shuffled seeds do not share identical interim
prefixes. Full-bank matching is registered at1,000 updates.

Independent checks verify all384 expanded cases, both starting panels, hashes,
rosters, decoded tokens, genuine EOS, physical eight-slot/all32-update geometry
and strict aggregates. The paired comparison uses both audited250 panels.
Secondary parsing consumes stored isolated code-test outcomes and executes no
generated Python on the host. Recovery200 is committed. No model failure or
training/source/configuration change was observed; only bounded CPU analysis and
report artifacts were added.

Continue the unchanged [protocol](block8_seed_replication.md). Sorting and the
previously measured commitment-width gap support the tentative diagnostic
direction already discussed, but the next intervention is not selected before
the complete three-pair assessment. No seed selection, automatic winner, broad
quality, isolated architectural mechanism or quality-matched speed claim follows.

Evidence under
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-expanded-0250.json` and replay's matching case audit.
- `paired-development-20261208-0250.json`: exact changes and descriptive intervals.
- `content-20261208-expanded-0250.json`: numeric structure and remaining errors.
- `report-prefix-verification-20261208-paired-0250.json`: both actual draw traces and exposures.
- `observed-step-20261208-expanded-0250.json`: update250/recovery200 observation.
- `report-sources-20261208-expanded-0250.json`: report provenance and finite analysis limits.
