# Seed20261207 paired development at500 — 2026-12-07

Status: halfway development observation. Fixed1,000-update endpoints and all
new frozen replication-test contrasts remain pending. The hierarchy, draw bank,
learning schedule, scoring and endpoint policy remain unchanged.

| Commit8 development snapshot | Long /256 | Code /128 | Sorting /32 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay250 | 207 | 121 | 0 | 90 | 384 |
| Expanded250 | 219 | 126 | 0 | 92 | 384 |
| Replay500 | 208 | 125 | 0 | 91 | 384 |
| Expanded500 | 223 | 126 | 1 | 96 | 384 |

Expanded500 has15 long gains and no losses relative to replay500: net+5.86
percentage points, descriptive paired case-bootstrap95% interval[3.52,8.59].
Gains are one list-code case, four copying, nine JSON and one sorting case.
Short retention has eight gains and three losses: net+3.91 points,
interval[−0.78,8.59]. These repeated-look development intervals exclude
training-seed uncertainty and do not apply the registered final test early.

Within expanded training, the250→500 change is four long gains and no losses:
copy16, JSON21, JSON22 and sorting41. Copying, JSON, fields, chain code and list
code now each score32/32. Short retention gains seven and loses three. The
score96/128 equals the original20,000-update prior's count, but five different
cases improve and five regress relative to that prior; equal totals do not mean
identical behavior.

Sorting improves structurally while remaining poor:28/32 outputs have16 items,
up from17 at250; two preserve the reference multiset, up from zero; eight are
ascending, up from zero. Only one is completely correct. Missing, duplicated,
substituted and misordered values persist. The same two long code errors remain:
branch47's `x x` syntax and clamp66's803-versus813 threshold, passing six of eight
isolated tests. All384 outputs reach genuine EOS, so stopping failure does not
explain these remaining errors at this snapshot.

The final minibatch text CE is0.00002967; label-weighted CE across451–500 is
0.01694. Distinguish that variable sampled gold-prefix fit from full-answer task
success. The measurements support continuing the registered experiment; they do
not establish an architecture floor, an optimal checkpoint, or the benefit of
training beyond the fixed endpoint.

Both actual500-update traces match their sealed draws, have32 finite gate
gradients per update and match paired exposure exactly:23,413 labels,2,144 EOS
anchors,8,834 short positions,14,579 long positions and4,000 native views per arm.
All384 expanded cases, both starting evaluations, contracts, hashes, rosters,
tokens, genuine EOS, physical-eight-slot/all32-update geometry and strict
aggregates pass independent auditing. The paired comparison and secondary
parsing pass; generated Python is never executed by these read-only analyses.
At the optimizer500 observation, recovery400 was committed; the controller subsequently started
writing recovery500 after the completed evaluation. No model failure or source
change was observed.

Evidence under
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261207-expanded-0500.json` and replay's matching audit.
- `paired-development-20261207-0500.json`: arm comparison and exact case changes.
- `content-20261207-expanded-0500.json`: sorting structure and persistent code errors.
- `changes-20261207-expanded-0250-0500.json`: within-arm trajectory.
- `report-prefix-verification-20261207-paired-0500.json`: actual draws/exposure/gradients and training window.
- `report-sources-20261207-expanded-0500.json`: report provenance.

Continue all registered arms under the [unchanged protocol](block8_seed_replication.md).
The first coverage-study result and these reused development cases do not yet
establish repeated-seed benefit, broad language quality or quality-matched speed.
