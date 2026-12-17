# Seed replication: replay500 — 2026-12-06

Status: descriptive halfway evaluation. Fixed1,000-update endpoints and both new expanded-data contrasts remain pending.

| Model / snapshot | Long dev /256 | Code /128 | Sorting /32 | Short retention /128 |
| --- | ---: | ---: | ---: | ---: |
| Common650 start | 191 | 100 | 0 | 44 |
| New seed20261207, replay250 | 207 | 121 | 0 | 90 |
| New seed20261207, replay500 | 208 | 125 | 0 | 91 |
| Reference seed20261206, replay500 | 207 | 124 | 0 | 87 |

All384 current cases stop at genuine EOS. At500 the new arm is17 long cases (+6.64 percentage points) and47 short cases (+36.72 points) above common650. Descriptive paired case intervals are[3.12,10.16] and[31.25,42.19] points. These repeated-look intervals exclude training-seed variation and do not select a checkpoint. Short retention remains five below the original step20,000 native prior's96.

## What the additional250 updates changed

Long accuracy rises only207 to208. Exact paired case comparison finds four gains, all code: one branch and three clamp functions. Three prior successes become incorrect: two copy cases and one JSON case. Short retention rises90 to91 through three gains and two losses. This mixture is concealed by the near-zero last-minibatch text CE0.0000331. The current sample of gold-prefix views is not a complete-answer quality measure.

Long family scores at500 are: branch31/32, chain32/32, clamp31/32, list31/32, copying28/32, fields32/32, JSON23/32 and sorting0/32.

## Persistent errors

- Sorting: all32 outputs parse, but none preserves the reference multiset. One is ascending; only11 contain the required16 values, down from16 cases at250. Correct values, cardinality and ordering remain unresolved.
- Copying: four incorrect outputs contain the required32 items but wrong values.
- JSON: all32 parse, five still contain15 rather than16 values, and another four have wrong content.
- Code: two syntax failures persist (the branch's `x x` and the list's extra comma). The remaining semantic failure uses803 where813 was requested. All three exact cases were also wrong at250.

The same output categories recur while some code examples improve and some formatting/content examples regress. The observations do not establish whether a particular mechanism or an architectural limit causes the failures. They provide no reason to extend the run beyond its registered endpoint or select500 as a winner.

## Validation and next action

All384 current cases plus both starting-model evaluations were independently checked for hashes, contracts, roster/group identity, token decoding, EOS, physical eight-slot geometry and32 hierarchy updates per block. Strict aggregates were recomputed from stored isolated functional outcomes. Secondary parsing and paired case comparison preserve every primary score; no generated Python executes in these analyses.

Continue the four registered1,000-update arms unchanged. The next scheduled development look is750, followed by fixed endpoints and per-seed expanded-minus-replay tests. Same-update reference-seed counts are descriptive: shuffled prefixes differ and exact draw-bank exposure equality applies at1,000. Do not pool repeated conversations, infer a reliable seed confidence interval from these interim looks or substitute them for the primary paired comparisons.

## Evidence

- `runs/block8_seed_replication/20261206-fixed-bank-r1/validation/evaluation-20261207-replay-0500.json`
- `runs/block8_seed_replication/20261206-fixed-bank-r1/validation/content-20261207-replay-0500.json`
- `runs/block8_seed_replication/20261206-fixed-bank-r1/validation/changes-20261207-replay-0250-0500.json`
- `docs/block8_coverage_replay_eval500_2026-12-05.json`
