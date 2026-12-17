# Complete-answer gate and native block curriculum

This experiment follows the intermediate-commitment measurements. Smaller commits
reduced repetition, but two/four-token answers still contained incorrect arithmetic,
invalid code and incomplete responses. This protocol tests complete-answer
learnability before spending compute on a block-size curriculum. It does not assume
that a curriculum proven useful in another architecture transfers to this hierarchy.

The implementation is shared in `src/ncm_lab/block8/curriculum*.py`; the launcher
composes it. Original exports, previous experiment configurations and failed
attempts are preserved. There are no downloads, external judges or locked-test
examples in this experiment.

## Frozen experiment

| Stage | Initialization | Training | Measurement |
| --- | --- | --- | --- |
| Targets | Original frozen Qwen teacher and original frozen codec | None | Causal teacher prediction states, pointwise fine-code targets |
| Gate | Original generator at step 20,000, fresh optimizer | At most 400 updates, two-token commitment, 16 held-in tasks | Full answers at update 0 and every 25 updates |
| Baseline, conditional | Original generator at step 20,000 | None | 128 dev instances, commit widths 1/2/4/8 |
| Direct, conditional | Original generator at step 20,000, fresh optimizer | 500 updates, eight-token commitment | 32 dev instances initially/every 125 updates; all 128 at 500 |
| Curriculum, conditional | Original generator at step 20,000, fresh optimizer | 200 updates at width 2, 150 at width 4, 150 at width 8 | Same paired evaluation cases and commit widths |

The gate passes only with at least **15/16 complete correct answers with genuine
EOS**, and **all four code tasks passing eight isolated tests**, at two consecutive
scheduled measurements. A failed gate is a valid outcome and leaves the baseline
and both comparison arms unlaunched. Arm workers enforce this prerequisite even
when invoked directly. Neither comparison arm inherits the gate weights.

Every native proposal retains eight physical slots, the original backbone and all
32 hierarchy updates. The active commit width changes the supervised valid prefix
and inference feedback frequency. Reference answers, masks, teacher states and
codes stay outside the prompt-only native forward API. Teacher-forced training
uses gold preceding context. Evaluation generates the whole answer from its prompt,
with a 128-token limit, genuine EOS handling and no autoregressive correction.

## Data and pairing

The corpus has **512 train and 128 dev** independently parameterized synthetic
tasks: eight arithmetic families, four small Python function families and four
format/sequence families. The 16 gate tasks are one train instance per family.
Gold arithmetic, strings and eight function-test outputs are computed by trusted
task constructors. No teacher-generated answer is treated as independent gold.
All references include genuine EOS and are complete; oversized examples cause
preparation failure instead of truncation (prompt limit 256, answer limit 96).

Semantic instances and whole conversation groups stay within one split. Dev uses
different instances and suffix wording, but the same task families. These tasks
measure controlled learning and narrow generalization, not broad instruction
following, code generation or language-model quality. One training seed per arm
also limits conclusions. Software fixture results never count as model evidence.

Each optimizer update draws the same four eight-position reference blocks in both
arms, including a terminal EOS anchor. The curriculum partitions each block into
two/four-token views; direct training uses one eight-token view. Thus absolute gold
token positions and EOS anchors match exactly, with per-position normalization.
Compute differs and is logged as native views/work counters. Position matching is
not a claim of matched GPU time or an isolated effect of inference width.

The objective is committed-prefix hard text CE plus 0.1 latent supervision and 0.1
original causal CE. All sixteen cumulative latent losses are retained on valid
positions. Frozen target codes use original causal state `P-1+j` and a pointwise
codec encoder; their reuse is valid only for the exact gold prefixes. The codec is
not retrained. Gate peak learning rates are 1e-5/1e-4 (backbone/new parameters), with
20 warmup updates; comparison arms use 2e-6/2e-5 and 50 warmup updates. Existing
AdamW, clipping, schedule and sharded full optimizer recovery are reused.

Primary comparisons are curriculum minus direct complete-answer correctness at
commit widths 2/4/8. The report retains paired outcomes, 10,000 family-stratified
bootstrap resamples, 98.333% intervals and exact McNemar tests with Holm adjustment
over the three widths. Width 1 is a diagnostic anchor. Exact answer agreement,
functional code results, EOS, long identical runs and periodic repeats are also
reported; no automatic quality winner is declared.

Generated Python is parsed and admitted by the existing narrow AST policy, then
run only in a pinned, resource-limited Bubblewrap namespace without host home or
network access. Unsupported code is surfaced as unadmitted and fails this
operational gate; it is not claimed to have been executed or proven incorrect.
An evaluator infrastructure failure aborts the measurement.

## Progress, recovery and bounds

Every optimizer update prints losses, gradient norm, learning rates, commit width
and a step-based ETA recalculated every ten updates. Preparation and evaluation
publish durable parent/case counts. The controller uses four-hour inactivity checks
and elapsed observations; it has no absolute training-hour cutoff.

The immutable plan imposes finite per-attempt, per-stage and global work, storage
and write allowances, two attempts per job, 32 MiB worker logs and a 50 GB free-space
reserve. The experiment has a 380 GB aggregate storage cap and 4 TB aggregate
cumulative-write cap. Recovery is written at update 10, every 50 gate updates or
100 comparison updates, and the terminal/passing update. After a verified newer
recovery, obsolete successful recoveries from this experiment may retire their
tensor shards while retaining manifests and retirement records. After successful
final export, that stage's optimizer recovery is retired. Failed/interrupted
attempt recoveries and all earlier experiments remain intact. Partial work beyond
the last full recovery is replayed, and completed final exports remain usable.

Plan without model inference/training:

```bash
NCM_REPO_ROOT=. \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
./.venv/bin/python -u \
  ./scripts/run_block8_curriculum.py \
  --parent ./runs/block8_opd/20261201-from-step20000 \
  --output ./runs/block8_curriculum/20261203-complete-answer
```

Execute or resume (waits for the kernel writer lock; never deletes an active lock):

```bash
./.venv/bin/python -u \
  ./scripts/run_block8_curriculum.py \
  --output ./runs/block8_curriculum/20261203-complete-answer \
  --execute
```

Monitor from another terminal:

```bash
./.venv/bin/python -u \
  ./scripts/run_block8_curriculum.py \
  --output ./runs/block8_curriculum/20261203-complete-answer \
  --monitor
```

Completed results are `results-{targets,gate,baseline,direct,curriculum,compare}.json`;
all evaluation cases retain raw output, exact parameter fingerprints, generation
geometry, stop reasons and scoring records. `status.json`, stage logs, recovery
sidecars and attempt receipts describe execution rather than inferred success.

## Operational recovery after an implementation correction

The December 4 recovery corrects a live storage scan race. An atomic ledger update
renamed `all-writes.json.pending` after the scanner's `is_file()` check but before
its separate `stat()`. The scanner now uses one stat per entry and skips names
that disappear from the live tree. Permission and other I/O errors still propagate;
write reservations, free-space admission and finite storage caps remain enforced.
This is a live-tree observation, not a transactional filesystem snapshot.

The original plan, resolved configuration, source snapshot, failed attempt and
measurements remain intact. A reviewed source revision records the before/after
digests and reason in `executor-revisions/`, with `executor-current.json` selecting
the corrected frozen worker. Registration rejects changed model, optimizer,
teacher, codec, data or scorer modules. Within the two operational modules it
requires unchanged syntax outside storage accounting and recovery dispatch helpers;
policy, dataset construction and the scientific configuration remain unchanged.

Register the correction without starting any model work:

```bash
./.venv/bin/python -u \
  ./scripts/run_block8_curriculum.py \
  --output ./runs/block8_curriculum/20261203-complete-answer \
  --update-executor "Fix atomic ledger rename race in retained-storage scans; preserve the step-50 scientific recovery contract"
```

The usual `--execute` command above then selects that sealed revision and resumes
the last complete checkpoint, reusing completed target records. No active lock is
deleted, no completed outcome is rewritten, and attempt/work/write caps are not
reset by a revision. The initial failure left one gate attempt within the existing
two-attempt allowance. The saved step-50 checkpoint includes full optimizer, scheduler
and RNG state; updates 51–99 must be replayed before the previously interrupted
step-100 measurement can occur.
