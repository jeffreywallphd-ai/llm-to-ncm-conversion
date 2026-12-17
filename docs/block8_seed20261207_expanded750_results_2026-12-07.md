# Seed20261207 paired development at750 — 2026-12-07

Status: interim; expanded training has resumed. The fixed1,000-update endpoints,
new frozen replication-test contrasts and second seed pair remain pending.

| Commit8 snapshot | Long /256 | Code /128 | Sorting /32 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay500 | 208 | 125 | 0 | 91 | 384 |
| Expanded500 | 223 | 126 | 1 | 96 | 384 |
| Replay750 | 209 | 125 | 0 | 92 | 383 |
| Expanded750 | 224 | 126 | 2 | 96 | 384 |

Expanded750 has15 long gains and no losses relative to replay750: net+5.86
percentage points, descriptive paired case-bootstrap95% interval[3.52,8.59].
Gains comprise one list-code case, three copying, nine JSON and two sorting cases.
Short retention has six gains and two losses, net+3.13 points,
interval[−0.78,7.81]. These intervals describe repeated development cases and
exclude training-seed uncertainty; they do not apply the registered final test.

Since expanded500, sorting37 and42 improve while previously correct sorting41
regresses. The net long gain is one; other long success/failure identities remain
unchanged. Short retention gains area37 and sort33 and loses divide39 and sort39,
leaving the total96 unchanged. Aggregate gains therefore coexist with individual
regressions. The original20,000-update prior also scores96 short, with five
case gains and five losses relative to this snapshot.

Copying, fields, JSON, chain code and list code remain32/32. Sorting improves to
29 correct16-item lengths, three preserved multisets and nine ascending outputs,
but only two complete successes. Content duplication/substitution and ordering
errors remain. Branch47 still contains `x x`; clamp66 still uses803 instead of813
and passes six of eight isolated tests. Every expanded answer reaches genuine EOS,
including the JSON case that loops under replay750. These results preserve both
successes and failures; they do not establish an architecture floor or justify
choosing a checkpoint or extending the training horizon.

The label-weighted701–750 text CE is0.00609, versus0.01694 at451–500; the final
minibatch CE is0.00002917. Sampled gold-prefix fit is distinct from full-answer
correctness. Both actual750-update traces match their sealed draws and have32
finite gate gradients per update. Paired exposures match:35,165 labels,3,232 EOS
anchors,13,221 short positions,21,944 long positions and6,000 native views per arm.

All384 current cases, both starting evaluations, hashes/contracts/rosters/tokens,
genuine EOS, physical-eight-slot/all32-update geometry and recomputed strict
aggregates pass independent auditing. Paired and secondary parsing audits pass;
they execute no generated Python. Recovery700 is committed. Keep the registered
endpoints and complete both seed pairs before selecting the next intervention.

Evidence under `runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261207-expanded-0750.json` and replay's matching audit.
- `paired-development-20261207-0750.json`: exact arm changes and descriptive intervals.
- `content-20261207-expanded-0750.json`: secondary structure and code errors.
- `changes-20261207-expanded-0500-0750.json`: individual gains and regressions.
- `report-prefix-verification-20261207-paired-0750.json`: draws, exposure, gradients and loss window.
- `report-sources-20261207-expanded-0750.json`: report provenance.

The [protocol](block8_seed_replication.md) remains unchanged. These shared-family
cases do not establish broad language quality, seed robustness or a speed advantage.
