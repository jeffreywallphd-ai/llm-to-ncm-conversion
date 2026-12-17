# Completed hierarchical Block8 coverage replications — 2026-12-08

Expanded long-task coverage passes the registered three-pair repeatability gate.
The two additional pairs/four1,000-update arms and all20 child jobs completed;
independent program closure passes. The original controller/monitor exited0.
The evidence supports retaining expanded coverage for the next experiment.
Reliable full-eight-token generation remains an unmet goal.

## Primary results

All rows reuse the same256 previously observed frozen-test conversations, fixed
corpus, common650 initialization and complete draw bank. Only coupled training
order/global and private rounding seeds vary. Each arm receives46,843 labels,
4,313 EOS anchors and8,000 native views over1,000 optimizer updates. Replay
revisits851 unique long positions; expanded visits6,808 under matched budgets.

| Order / rounding seed | Replay /256 | Expanded /256 | Gains / losses | Difference, pp | 95% paired case interval, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20261206 /1729, reference | 210 | 224 | 14 /0 | +5.47 | [3.13,8.20] |
| 20261207 /1730 | 203 | 223 | 20 /0 | +7.81 | [5.08,10.94] |
| 20261208 /1731 | 208 | 223 | 15 /0 | +5.86 | [3.13,8.59] |

Mean paired effect is**+6.38 percentage points**; range**+5.47 to+7.81**.
Both additional effects are positive, the mean exceeds the registered+5-point
threshold and all three expanded common650 retention guards pass. Expanded
short scores95/97/94 versus common650's44. No automatic winner is selected.

Case intervals exclude seed-population uncertainty. Repeated conversations are
dependent across seeds and must not be pooled into an apparently independent
768-case sample. Three coupled seeds do not provide a reliable seed-population
confidence interval or separate order effects from rounding effects. The former
confirmation panel is now an observed replication test. These are shared-family
synthetic tasks, not broad instruction or unseen-task-family evidence.

![Frozen replication scores and paired effects](figures/block8_seed_replication_primary_2026-12-08_v2.png)

Expanded absolute scores vary by only one case. The larger first added paired
effect accompanies a weaker replay model, rather than higher expanded absolute
quality. A posthoc overlap check finds that both added expanded models make the
same256 binary correctness decisions. Across all three expanded models,31 cases
fail consistently:29 sorting cases and two clamp functions. The reference
differs from either added model on three sorting decisions. Preserve these
recurring failures; additional random seeds alone are not the leading remedy.

The original Qwen AR control scores254/256,128/128 code and30/32 sorting in every
pair. Expanded reaches126/128 code and2/1/1 sorting on the frozen test. Its30/31/31
additional failures versus AR concern sorting and two clamp functions. The AR
control uses different weights and generation, so it establishes pinned-model
capability without isolating an architectural cause or quality-matched speed.

## The unresolved commitment gap

The separately registered final development measurements are:

| Expanded endpoint seed | Long commit8 /256 | Long commit1 /256 | Sorting8 /32 | Sorting1 /32 | Short8 /128 | Short1 /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261206 | 221 | 247 | 1 | 25 | 95 | 110 |
| 20261207 | 225 | 251 | 3 | 27 | 97 | 112 |
| 20261208 | 222 | 248 | 3 | 26 | 94 | 106 |

All three expanded endpoints gain a net26 long cases at commit1, or10.16 points.
Both modes compute the physical eight-slot hierarchy and all32 updates per
proposal. Commit1 changes prefix refresh and proposal work together. The result
is a reproducible diagnostic gap, not an isolated explanation or evidence of
full-eight-token success.

The last seed's commit1 gains27 long cases and loses one; chain38 drops711→71.
Chain64 drops688→68 at both widths. Its five short JSON losses have correct
values but extra spaces despite explicit no-space instructions; strict failures
are retained. More frequent commitment is therefore not uniformly beneficial.
Separate value accuracy, syntax, required format and genuine EOS in subsequent
diagnostics while retaining the primary score.

![Native8 development trajectories](figures/block8_seed_replication_trajectories_2026-12-08.png)

Interim trajectories are not monotonic. The last replay recovers184→205→205→208
long cases, while expanded records221→219→219→222. Expanded short is96→92→94→94.
The large37-case early paired advantage shrinks to14 at the endpoint. Early
looks guide hypotheses but do not justify selecting a better checkpoint or
replacing the registered endpoint. Low sampled training-view CE coexists with
complete-answer errors. The [last-pair report](block8_seed20261208_results_2026-12-08.md)
preserves every measured gain and regression.

## Validation and execution evidence

The new program uses sealed source88232899, unchanged teacher/codec, all36
backbone layers, all32 hierarchy updates and all16 latent losses. Actual traces
for all four new arms match the sealed draws and per-update exposure counters,
with finite losses/32 gate gradients. Frozen target-cache identity and starting
outputs were independently checked against the parent. No failed model attempt,
dynamic seed search, endpoint extension or score-based checkpoint selection
occurred. Training and inference ran on the actual Spark CUDA environment;
fixtures remain separate software evidence.

Prelaunch full regression passed828 tests,3 optional CUDA skips and Ruff.
Six additional synthetic bookkeeping tests cover the enclosing gate calculation;
the actual final program is independently recomputed from closed pair audits.
Every final native export's weight/tokenizer hashes and live fingerprint pass
streamed checks. All four final recoveries were inspected live for model,
FP32 moments, scheduler and global/private RNG descriptors plus shard lengths.
The program did not perform a new real8B restore or independently hash every
recovery payload. Successful optimizer retirement is verified; exported
parameters support warm-start, with fresh optimizer state when training resumes.

All20 receipts and work/write ledgers close. New-program charges are385,758
work units,32,800,958 source positions,1,410,038 answer positions and1,185,306
canvas positions. Logical writes total3,697,051,022,302 bytes; retained child
storage is66,355,422,000 bytes. These satisfy2M work,800M source,12M answer/canvas,
5TB writes and560GB child-storage limits. Two child-controller invocations used
one process, below the eight-invocation cap. Controller metadata/log writes are
33,598,001/5,906,857 bytes, below256/64MiB. Four-hour inactivity guards remained
enabled without absolute training-hour limits. Failed draft/plot preparation
artifacts are preserved separately; no research outcome was edited.

## Selected next experiment

Run a frozen-checkpoint commitment diagnostic before another long training run.
Use the reference20261206 expanded endpoint by fixed rule, not development-score
selection. Preserve the hierarchy. Compare native commit8, native physical8/
commit1 and ordinary causal AR generation using the**same adapted backbone**,
with the pinned original Qwen AR as a fourth control.
Evaluate complete held-in answers and fresh instances, including new prompt
templates; probe native positions1–8 under correct and generated prefixes.

This distinguishes incomplete training fit, generalization, within-block errors,
generated-history effects and causal-backbone capability. Cache/mask/position
checks precede interpretation. Strict format and content diagnostics remain
separate, with genuine EOS and isolated code scoring. No native output is
repaired by the AR control. Expanded coverage is retained for later training;
no new training objective or hierarchy change is selected yet.

The [next diagnostic protocol](block8_commitment_diagnostic.md) specifies768
conversations in512 logical groups, four modes, frozen source/weights/data and finite work/storage/
retry budgets. Its implementation, full regression and model launch are the
next authorized work. The ongoing model-development goal remains active.

Primary evidence in
`runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `completed-program.json`: independent gate, source and enclosing resource closure.
- `completed-pair-reference-equivalence.json`, `completed-pair-20261207.json`, `completed-pair-20261208.json`.
- `program-report-data.json`: hash-linked tables, trajectories and posthoc overlap.
- `program-figures.json`, `primary-figure-v2.json`, `program-figures-visual-inspection.json`.
- All scheduled/content/paired/prefix/changes, live recovery, final export and arm audits.
- `report-sources-completed-program.json`: final report/figure provenance.
