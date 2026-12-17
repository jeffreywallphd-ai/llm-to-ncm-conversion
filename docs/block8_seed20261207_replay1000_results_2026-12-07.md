# Seed20261207 replay endpoint — 2026-12-07

Status: this replay arm is complete; the paired expanded-data arm has started.
The overall two-pair replication study and its registered coverage-effect test
remain incomplete. These are development and short-retention panels, not the
frozen replication-test contrast.

| Fixed1,000-update endpoint | Commit width | Long /256 | Code /128 | Sorting /32 | Short /128 | Long EOS /256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference seed20261206, replay | 8 | 207 | 125 | 0 | 90 | 255 |
| New seed20261207, replay | 8 | 210 | 125 | 0 | 94 | 255 |
| Reference seed20261206, replay | 1 | 233 | 128 | 9 | 109 | 256 |
| New seed20261207, replay | 1 | 230 | 128 | 6 | 108 | 256 |

Both policies compute the full physical eight-slot canvas and all32 hierarchy
updates. Commit1 refreshes the prefix more often and uses more proposal work;
this comparison does not isolate either mechanism or establish a quality-matched
speed advantage. Every short case reaches genuine EOS under both policies.

## Results and interpretation

The new commit8 trajectory is207→208→209→210 long successes at250/500/750/1,000,
with short retention90→91→92→94. Its final short score remains two below the
original20,000-update prior's96 on this same retention panel. From the reference
seed's final commit8 endpoint, two copying cases and one JSON case improve, with
no long losses. Short comparison has seven gains and three losses. These are
descriptive comparisons on reused cases, not independent samples or a reliable
estimate of training-seed uncertainty.

The main failure pattern repeats. Commit8 gets0/32 long sorting cases correct:
all32 parse, only13 have16 items, and none preserves the reference multiset.
Three outputs are ascending but have incorrect content. Copying scores30/32;
JSON scores23/32. JSON has31 parseable outputs, including five with only15 items.
The already incorrect `coverage-json16-47` repeats subsequences to the128-token
cap without EOS; its censoring and failure are preserved. Three long code errors
persist: branch47 contains `x x`, list27 has an extra comma, and clamp66 uses803
instead of813 and passes only six of eight functional tests.

Commit1 gains20 long cases with no losses: six sorting, two copying, nine JSON,
and the three failing code cases. All seven non-sorting long families then
score32/32; sorting remains6/32. Short retention gains16 cases and loses two,
both JSON, for a net14. Relative to the reference seed's commit1, long sorting
has two gains and five losses, explaining the three-case net decline. There is
no uniformly better seed across the two inference policies.

The final50-update label-weighted text CE is0.000038735 despite these rollout
failures. This supports the recurring distinction between fitting sampled
gold-prefix labels and producing complete correct answers. It does not establish
an architecture limit, an isolated cause, or a benefit from extending training.
Complete the registered arms before selecting the next intervention.

## Integrity, recovery and resource checks

All1,000 sealed draws match:46,843 labels,4,313 EOS anchors,8,000 native views,
17,654 short positions and29,189 long positions. Every update has32 finite gate
gradients. The complete bank matches the reference exposure; interim shuffled
prefixes did not have identical exposure. Frozen source88232899, the common650
initialization, teacher and codec remain unchanged; private rounding seed is1730.

All768 final cases, both starting evaluations, hashes, contracts, rosters,
decoded tokens, genuine EOS, physical geometry and recomputed strict aggregates
pass independent auditing. Content analysis uses stored isolated functional-test
outcomes and never executes generated Python on the host.

The final full recovery was inspected before prescribed retirement:1,388 live
payloads,82,508,452,341 bytes, all byte lengths, model/moment names, scheduler and
global/private RNG descriptors verified. This metadata/length audit did not
independently hash every recovery payload or perform a new real8B restore.
The streamed export audit verifies all329 weight-shard hashes and tokenizer
hashes and reconstructs the live final fingerprint:
`35db5556ee13adaee2393898456d88d469d7fd829ab3303df1fd93ef0a52f534`.

The arm closes with one successful attempt and no failed model attempts. All
work/write/storage caps pass. It records924,226,167,199 logical bytes written,
16,542,714,016 retained attempt bytes, and38,059 seconds including evaluations,
checkpointing and export. Optimizer payloads were retired after the verified
fixed endpoint as registered. Parameter warm-start remains available; exact
optimizer resume after this retirement is unavailable.

## Evidence

Immutable audits under
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261207-replay-1000.json`: raw-case and aggregate verification.
- `content-20261207-replay-1000.json`: secondary parsing/error audit.
- `endpoint-policies-20261207-replay.json`: same-case policy/seed changes.
- `final-recovery-20261207-replay.json`: live final-recovery observation.
- `final-export-20261207-replay.json`: streamed export integrity.
- `completed-20261207-replay.json`: closed source/receipt/budget/retirement audit.
- `report-sources-20261207-replay-1000.json`: this report's provenance.

The [registered protocol](block8_seed_replication.md) remains unchanged. Expanded
seed20261207 and both seed20261208 arms, their locked comparisons and final
three-pair analysis remain outstanding. No broad language-quality, novelty,
semantic-latent or speed claim follows from this narrow shared-family cohort.
