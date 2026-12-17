# Seed20261208 replay250 — 2026-12-07

Status: a weaker interim result, preserved without changing the registered run.
Training has resumed; the fixed1,000 endpoint and this seed's expanded arm remain
pending.

| Replay250, same dev/retention cases | Long /256 | Code /128 | Short /128 |
| --- | ---: | ---: | ---: |
| Reference20261206 | 209 | 124 | 91 |
| Seed20261207 | 207 | 121 | 90 |
| Seed20261208 | 184 | 107 | 88 |

The current seed is seven long successes below the common650 initialization's191.
Against seed20261207, the23-case net deficit is concentrated in family totals:
clamp code17 versus28, chain code29 versus32, and copying21 versus30. Other long
family totals match that seed. JSON remains24/32, fields32/32 and sorting0/32.
All384 current answers reach genuine EOS; the lower score cannot be explained by
capped answers at this snapshot.

There are also three strict code-format failures on short retention. All32 short
functions pass the stored eight-test functional checks, but only29 meet the full
format criterion: `code_add-40`, `code_modulo-38` and `code_modulo-41` end with six
backticks instead of the required closing fence. Keep those failures and the
registered scoring rule. Sorting preserves no reference multiset; only17/32
outputs have16 items. Copying has one31-item answer and ten further content
failures; JSON includes five15-item outputs.

## Investigation

Because of the lower score, an additional bounded CPU-only invariant audit checked
the training records. All250 actual draws match the sealed bank; cumulative labels/EOS counts,
scheduler update numbers and32 finite gate gradients per update agree. Live
recovery200 has the common650 initialization and frozen corpus/target references,
8,250,600,480 BF16 parameters, matching FP32-moment names/shapes/step counts,
private stochastic-rounding seed1731, scheduler/global/private RNG presence, and
all1,388 shard lengths verified. This did not read/hash every recovery payload
or perform a new real8B restore.

All40,333 target positions and768 starting evaluation outputs match the parent
exactly. All384 current cases, both starting evaluations, hashes/contracts/rosters,
tokens, EOS, physical-eight-slot/all32-update geometry and strict aggregates pass
independent auditing. Generated Python is not executed by these analyses.

No inspected invariant failed. Clamp supervision is present: this prefix has141
clamp draws/896 valid label visits, versus139/887 in seed20261207 and125/798 in
the reference. All three prefixes visit115 distinct clamp training positions.
Those counts do not identify why optimization differs or rule out every possible
defect. Order/global RNG and private rounding change together; intermediate
training prefixes differ. Current250 exposure is11,690 labels/1,075 EOS, versus
11,703/1,073 and11,752/1,071 in the other two seeds. Exact complete-bank equality
applies at1,000 updates, not these intermediate looks.

Continue the original fixed endpoints and scoring rule, retain this seed, and
report its outcome alongside the others. The lower score is a measured outcome;
later recovery is unproven. The expanded-versus-replay primary effect for this
pair is still unmeasured.

Evidence under `runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-replay-0250.json`: complete raw-case audit.
- `content-20261208-replay-0250.json`: secondary parsing and code failures.
- `second-replay250-invariants.json`: actual trace/recovery/family-prefix investigation.
- `diagnose_second_replay250.py`: preserved bounded analysis source.
- `real-target-identity-20261208.json` and `starting-evaluation-identity-20261208.json`: unchanged targets and starting outputs.
- `report-sources-20261208-replay-0250.json`: report provenance and strict-format case references.

The [protocol](block8_seed_replication.md) remains unchanged. Interim development
differences are not a final seed-repeatability result or an architecture limit.
