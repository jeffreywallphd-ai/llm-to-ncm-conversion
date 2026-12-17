# Seed20261208 replay endpoint — 2026-12-08

Status: the third of four new training arms is complete and independently audited.
The final expanded-data arm has started automatically from the same common650
initialization with a fresh optimizer and rounding seed1731. Its paired frozen
test and the registered three-pair assessment remain pending.

All rows below use the same development/retention cases and fixed1,000-update
endpoints. These are not the frozen replication-test scores.

| Replay seed | Commit width | Long /256 | Code /128 | Sorting /32 | Short /128 | Long EOS /256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference20261206 | 8 | 207 | 125 | 0 | 90 | 255 |
| Seed20261207 | 8 | 210 | 125 | 0 | 94 | 255 |
| Seed20261208 | 8 | 208 | 124 | 0 | 91 | 255 |
| Reference20261206 | 1 | 233 | 128 | 9 | 109 | 256 |
| Seed20261207 | 1 | 230 | 128 | 6 | 108 | 256 |
| Seed20261208 | 1 | 231 | 128 | 7 | 110 | 256 |

The current seed's commit8 trajectory is184→205→205→208 long at250/500/750/1,000;
short88→89→90→91. Its weaker250 result is retained, and its final long score falls
between the other two endpoints. The across-seed long range narrows from25 cases
at250 to three at1,000 on this development panel. Intermediate draw prefixes
differed; full-bank exposures now match exactly. This is descriptive evidence
about these runs, not a prediction that every weaker run will recover or a
measurement of final frozen-test stability.

The final quarter gains copying41, JSON28 and clamp48 with no long losses, plus
short sort34. Clamp48 improved at500, regressed at750 and improved again at1,000;
those individual changes remain recorded. Commit8 copying27/32, JSON25/32 and
code124/128 still leave substantial failures. Sorting stays0/32:20 outputs have16
items and four are ascending, but none preserves the reference multiset.
JSON47 remains incorrect and censored at128 tokens; all other383 current commit8
answers reach genuine EOS. Short91 remains five below the original20,000-step
prior's96 on the same retention panel.

Commit1 gains23 long cases with no losses: seven sorting, five copying, seven
JSON and four code cases. All seven non-sorting long families then score32/32.
Short retention gains21 cases and loses two JSON cases, net+19. This mode still
computes the physical eight-slot canvas and all32 hierarchy updates, with more
frequent prefix refresh and more proposal work. It does not isolate a causal
mechanism or establish a quality-matched speed advantage. It remains a diagnostic;
the registered primary policy commits eight tokens.

## Integrity and resource checks

All1,000 actual draws match the sealed bank with32 finite gate gradients per
update:46,843 labels,4,313 EOS anchors,17,654 short positions,29,189 long positions
and8,000 native views. Frozen data, common initialization, teacher/codec,
hierarchy, objective, schedule and complete position-visit counts are unchanged.
The last50 label-weighted text CE is0.0001214; the final minibatch CE is0.00005873.
These gold-prefix losses are distinct from rollout correctness.

All768 final cases and both starting evaluations pass independent hash,
contract, roster, decoding, EOS, physical geometry and strict aggregate checks.
Secondary parsing and exact trajectory/policy comparisons pass without executing
generated Python. The earlier extra250-trace investigation found no inspected
invariant failure and changed neither training nor scoring.

The final recovery was inspected live before retirement:1,388 payloads,
82,508,452,341 bytes, all shard lengths, parameter/moment descriptors, scheduler
and global/private RNG metadata verified with rounding seed1731. No independent
hash reread of all recovery payloads or new real8B restore was performed.
The export audit verifies all329 weight-shard hashes and tokenizer hashes and
reconstructs the live final fingerprint:
`5902395c94e07d72b557b0885f8c858d43ed1b0e6cbf403e2078a9afcb54ead2`.

All136 frozen package files match source88232899. The arm has one successful
attempt and no failed model attempts; work/write/storage caps and closed ledgers
pass. Logical writes are924,226,172,753 bytes; retained attempt files are
16,542,713,409 bytes. Prescribed optimizer retirement follows successful export.
Parameter warm-start is available; exact optimizer continuation after retirement
is not. Configurations, source and earlier outcomes remain preserved.

## Decision and evidence

Complete the final expanded arm and its frozen paired comparison before choosing
the next experiment. The repeated commitment gap and sorting failures support
the previously discussed diagnostic as a candidate, but the full three-pair
assessment remains outstanding. No best seed/checkpoint, architectural novelty,
semantic latent interpretation, broad quality or speed claim is selected here.

Evidence under `runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-replay-1000.json`: final both-policy cases and strict aggregates.
- `content-20261208-replay-1000.json`: secondary structure and errors.
- `changes-20261208-replay-0750-1000.json`: exact trajectory/policy gains and losses.
- `final-recovery-20261208-replay.json`: live recovery metadata/length observation.
- `final-export-20261208-replay.json`: independent streamed export integrity.
- `completed-20261208-replay.json`: source, receipt, caps and successful retirement closure.
- `report-sources-20261208-replay-1000.json`: report provenance and all three replay endpoint comparisons.

The [registered protocol](block8_seed_replication.md) remains unchanged.
