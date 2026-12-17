# Overfit-gated Block8 continuation results — 2026-12-02

Both arms completed 500 full-backbone optimizer updates from the original
step-20,000 generator, preserving the native eight-token hierarchy and all 32
refinements. All 123 planned jobs, final evaluations, fixed-step exports and
comparison completed. The first overfit attempt was interrupted for a reviewed
checkpoint-memory correction; its state and failed receipt remain preserved.
Neither 500-update arm had a failed training attempt.

The held-in gate passed its unchanged criteria at updates 100 and 125. At 125,
all 185 genuine token positions and all 32 blocks were exact, with mean CE
0.003251 and correct EOS positions on all sixteen terminal views. This establishes
small-set learnability. Both arms still started from original step 20,000,
independently of those memorized weights.

## Fixed-budget development results

The three columns use the same 64 conversation groups and 1,024-token generation
cap. This repeatedly inspected development panel is a regression screen; the
locked test was unused. Scalar references are not independently verified math
gold, and Python parsing does not establish functional correctness.

| Measurement | Original step 20,000 | Offline +500 | On-policy +500 |
|---|---:|---:|---:|
| Mean fixed-reference-view CE | 2.3172 | 2.3456 | 2.3537 |
| Scalar reference agreement | 0/15 | 0/15 | 0/15 |
| Python syntax passes | 0/8 | 0/8 | 0/8 |
| Identical-token runs of at least 32 | 30/64 | 35/64 | 42/64 |
| Genuine EOS stops | 25/64 | 26/64 | 12/64 |
| Censored at output cap | 39/64 | 38/64 | 52/64 |
| Median longest identical-token run | 9 | 859 | 959 |

Offline introduced nine long-run cases and removed four. On-policy introduced
seventeen and removed five. For EOS, offline gained five cases and lost four;
on-policy gained two and lost fifteen. EOS itself is not answer correctness.
The on-policy recipe shows a substantial observed stopping/repetition regression
on this panel. Neither recipe solves the measured generation failure. Preserve
both final exports and every milestone rather than substituting a better-looking
earlier checkpoint.

## Training exposure and losses

Each arm made 8,000 visits with identical draw IDs, parent IDs and roles, reaching
1,021 of the 1,024 available parents. All reference-anchor offsets and true valid
lengths matched. Each arm received 2,000 genuine terminal anchors and 25,037 hard
anchor token-position visits. Soft positions totaled 32,000 offline and 30,949
on-policy because genuine termination changes valid trajectory lengths. Equal
updates and anchor exposure do not imply identical total tokens or compute.

| Training-window mean | Offline first 50 | Offline last 50 | On-policy first 50 | On-policy last 50 |
|---|---:|---:|---:|---:|
| Native teacher KL | 2.0624 | 1.3061 | 1.6398 | 0.9579 |
| Hard-anchor text CE | 1.0018 | 0.9953 | 1.0004 | 1.0723 |
| Total objective | 1.6765 | 1.2709 | 1.4690 | 1.1287 |

The main distillation signal decreased, while hard-anchor CE was roughly flat
offline and worsened on-policy. These are different, partly changing training
distributions; their loss values cannot independently rank generation quality.
All recorded losses were finite and every optimizer step observed 32 refinements.
Successful loss optimization and held-in memorization did not translate into
better complete-answer behavior in this pilot.

The on-policy adaptation uses clean anchors, a one/two/four-block rollout
curriculum and refreshes every 25 updates. It is a lagged, process-separated
adaptation of on-policy ideas, not exact per-update or full-answer on-policy
distillation and not a reproduction of a diffusion architecture.

## Interpretation and scope

Matched terminal anchors remove one exposure difference from the preceding
pilot, but do not guarantee stopping on generated histories. The existing
teacher probe shows high conditional probability for some repeated tokens; it
does not establish a reinforcing gradient. Our forward-KL logit gradient is
`p-q`, so the student's corresponding probability matters. The teacher's
within-block conditioning also differs from the prompt-only native API. These
are diagnostic hypotheses, not established causes.

On the common sixteen-parent hierarchy intervention probe, the exploratory
intervals for both late bridge and late compact suppression span zero in both
final models. This does not establish semantic concepts, prove components are
unnecessary for learning, or measure what retraining a control could achieve.
The current experiment holds the architecture fixed and compares recipes.

The worker elapsed observations sum to about 24 hours 50 minutes, including
the interrupted overfit attempt. Offline's jobs took about 10 hours 46 minutes;
on-policy's took about 12 hours 26 minutes. These include collection, teacher
labeling, loading, training, recovery writes and evaluation. Update-only ETA
does not include all of those stages. They are local observations, not an AR
speed comparison. The 115,767 charged calls and 33,688,893 source positions are
broader work counters, not optimizer updates or independent training examples.

The separate 768-conversation, three-export evaluation was frozen before its
outputs and authorized after this pilot. It subsequently completed with unchanged
weights and scoring rules. Its larger, differently balanced panel shows an
offline operational improvement, while on-policy continues to regress; preserve
this report's original 64-case observations. See the
[expanded results and recommendations](block8_expanded_eval_results_2026-12-03.md).
The expanded comparison cannot supply missing independent correctness gold.
No further training has been launched.

## Evidence and recovery

The final audit verified 124 receipts covering 123 completed jobs and one
preserved interrupted attempt, phase/receipt work totals, final export metadata,
all three 64-case report/raw-case hashes and identical paired rosters. It did not
independently reread every tensor payload. Full sharded recovery was exercised
between actual training chunks; the separate evaluator verifies model shards
when loading each final export.

- [Workflow and sealed recipe](block8_opd.md)
- Final run audit (`docs/block8_opd_final_run_audit_2026-12-02.json`, local artifact)
- Training-record and matched-draw observations (`docs/block8_opd_training_observations_2026-12-02.json`, local artifact)
- All milestone observations (`docs/block8_opd_milestone_observations_2026-12-01.json`, local artifact)
- [Expanded evaluation protocol](block8_expanded_eval_protocol_2026-12-02.md)
- [Provisional research follow-up](block8_opd_research_followup_2026-12-02.md)

The active pilot model source was the registered immutable `35aac7` snapshot.
The later separate evaluator and compatibility changes passed the complete
offline CPU suite: **660 passed, three skipped**, with Ruff clean on source
`01975219a5db6d91fde8cead4bca4779fe065b2fc877833b02251fec6f99eae6`.
Those software tests do not establish research quality. The evaluation launch
and complete software validation receipts are under
`runs/block8_expanded_eval/20261202-fixed500/launch.json` and
`runs/block8_eval_preparation/20261202/protocol/root_validation.json`.
