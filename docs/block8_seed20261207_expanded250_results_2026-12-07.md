# Seed20261207 paired development at250 — 2026-12-07

Status: interim. Both arms have completed their scheduled250-update evaluation;
expanded training has resumed. Fixed1,000-update endpoints, frozen replication
tests and the second seed pair remain pending.

| Same seed,250 updates, commit8 | Long /256 | Code /128 | Sorting /32 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay | 207 | 121 | 0 | 90 | 384 |
| Expanded data | 219 | 126 | 0 | 92 | 384 |

Expanded has15 long gains and three losses relative to replay: a net12 cases,
+4.69 percentage points. Its descriptive paired case-bootstrap95% interval is
[1.56,7.81] points. Short retention has four gains and two losses, net+1.56 points,
interval[−1.56,5.47]. Repeated development looks and reused shared-family cases
limit these intervals; they do not measure training-seed uncertainty or replace
the registered fixed-endpoint test. The two arms have identical paired
label/EOS/view prefixes within this seed, not just equal optimizer-update counts.

Long gains comprise five code cases, two copying cases and eight JSON cases;
losses are one copying and two JSON cases. The expanded arm scores31/32 copying,
32/32 fields,30/32 JSON,31/32 branch,32/32 chain,31/32 clamp and32/32 list code.
Every generated answer reaches genuine EOS. Its short score remains four below
the original20,000-update prior's96 on the same retention panel, while improving
from the common650 initialization's44.

Sorting remains the clearest unresolved content failure:0/32 correct, zero
ascending outputs and zero preserved reference multisets. All32 parse as integer
sequences, but only17 contain exactly16 items. Wider coverage has not yet solved
this task. The one copying error substitutes67 for97; both JSON failures also
substitute values despite valid16-item structure. Persistent code failures are
branch47's `x x` syntax and clamp66's803-versus813 threshold, which passes six
of eight isolated functional tests. These failures remain recorded as failures.

The expanded250 minibatch text CE is0.000075216. Small gold-prefix loss and
successful EOS coexist with incorrect complete content; these observations do
not establish an architecture floor or justify extending or selecting a run.
Continue the frozen1,000-update arms and both seed pairs before choosing the
next intervention. Frequent-feedback inference is measured only at the registered
final endpoint, with the full physical eight-slot hierarchy preserved.

All384 expanded cases, both starting evaluations, hashes, contracts, rosters,
decoded tokens, genuine EOS, physical-eight-slot/all32-update geometry and strict
aggregates pass independent verification. The paired comparison consumes both
audited panels. Secondary parsing uses stored isolated code-test outcomes and
executes no generated Python. Recovery200 is committed; no training exception or
source/configuration change was observed.

Evidence under
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261207-expanded-0250.json` and replay's matching evaluation audit.
- `paired-development-20261207-0250.json`: exact gains/losses and descriptive intervals.
- `content-20261207-expanded-0250.json`: numeric structure and remaining code errors.
- `observed-step-20261207-expanded-0250.json`: optimizer250 and recovery200 observation.
- `report-sources-20261207-expanded-0250.json`: report provenance and actual exposure check.

The [registered protocol](block8_seed_replication.md) is unchanged. No automatic
winner, seed-repeatability, broad instruction quality or speed conclusion is made.
