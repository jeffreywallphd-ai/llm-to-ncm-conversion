# Hierarchical Block8: controlled seed replication

Status: validated after the completed coverage study passed its registered
single-seed confirmation gate. Full pytest passes828 tests with3 optional CUDA
skips and3 existing fork warnings; Ruff, focused recovery/dispatch tests, an actual
frozen-worker subprocess fixture and the real sealed-data audit pass. Actual
Spark CUDA/meta admission and conservative disk forecasts for all four arms pass.
The real program launched at15:37 UTC on December6, first validating frozen
references for seed20261207. Both pairs/four1,000-update arms run sequentially.
No new training-quality or repeatability result is available yet.
Validation receipt (`docs/block8_seed_replication_validation_2026-12-06.json`, local artifact),
launch observation (`docs/block8_seed_replication_launch_2026-12-06.json`, local artifact).

Parent evidence: [coverage results](block8_coverage_results_2026-12-06.md),
completed-study audit (`docs/block8_coverage_study_final_audit_2026-12-06.json`, local artifact).

## Question and controlled changes

Does expanded long-task coverage retain its advantage when training order and
private stochastic rounding vary? Run two additional paired replications, for
three total seed pairs including the completed reference. This is conditional
training-randomness evidence, not independent pretraining-initialization or
dataset-generation variability.

| Pair | Global/order seed | Private rounding seed | Data/draw-bank origin |
| --- | ---: | ---: | --- |
| Completed reference | 20261206 | 1729 | Completed coverage study |
| Replication 1 | 20261207 | 1730 | Same immutable corpus and draw bank |
| Replication 2 | 20261208 | 1731 | Same immutable corpus and draw bank |

For each replication, shuffle the indices of the same 1,000 paired update units
with a private `random.Random(order_seed)`. Apply the identical permutation to
both arms, preserving within-update draw order and all position visit totals.
Every arm retains46,843 labels,4,313 EOS anchors and8,000 native views. Data
generation/validation remains pinned to20261206. Do not regenerate examples
using a training-order seed.

Start every arm from common650 parameter weights, with fresh optimizer,
scheduler and RNG states; this preserves the original controlled comparison.
Keep replay16 versus expanded128 long examples, the same512 short training
examples, original teacher/codec, all36 backbone layers, all32 hierarchy updates,
all16 latent losses, objective, learning rates, warmup, clipping and fixed1,000
updates. Keep physical8/commit8 training and scheduled250/500/750/1000 full-answer
measurements, plus commit1 at the endpoint. Export the fixed endpoint regardless
of interim quality. Never select a seed or checkpoint for its highest test score.

## Evaluation and decision

Use the frozen shared development/retention/replication-test conversations and
the same isolated scorer. The former confirmation panel has been observed;
describe it as a frozen replication test, not untouched confirmation. Keep
whole conversation groups and all training/evaluation roles fixed.

Report each pair's expanded-minus-replay effect and case interval, short
retention, code, sorting and commit-policy gaps. Report the mean/range of the
three seed-pair effects separately. Repeated cases across seeds are dependent;
do not pool them into an apparent larger independent conversation sample or
claim a reliable training-seed confidence interval from three seeds.

The pilot supports repeatability if both new paired effects are positive, the
three-pair mean is at least+5 percentage points, and each expanded endpoint
passes the original common650 retention guard. Report every seed even if this
rule fails. Mixed signs trigger investigation of training-order/rounding
sensitivity. Consistent benefits support keeping expanded coverage for later
coordination interventions. Persistent sorting/commit8 failures still require
targeted work; no broad quality or architecture claim follows from this study.

## Finite execution and recovery

Execute the two child studies sequentially on the Spark. Each child retains the
reviewed coverage limits:200,000 attempt work units,400,000/job,1,000,000/phase;
80M/160M/400M source positions;1M/2M/6M answer and canvas positions;
200GB/280GB/280GB retained bytes;1.2TB/2.4TB/2.5TB cumulative logical writes.
At most two attempts per job are permitted. Four-hour durable-inactivity guards
remain active, with elapsed observations and no absolute-hour cutoff.

The enclosing study permits exactly two child plans, at most eight controller
invocations in total, and finite aggregate bounds of2M work units,800M source
positions,12M answer/canvas positions,560GB retained child storage and5TB child
logical writes, plus at most64MiB controller logs and256MiB controller metadata
writes, with those allowances recorded separately.
Record the bounds and actual per-child totals. No dynamic seed search, training
extension, budget increase or replacement of a failed outcome is authorized by
these plans. Preserve failed states and immutable source/configuration snapshots.

Use full sharded model/FP32-moment/scheduler/global/private-RNG recovery at the
existing cadence, save-before-retire replacement and verified final exports.
Successful optimizer payload retirement follows the declared retention policy.
Admit real unified-memory and two-recovery/one-export disk staging before each
training job. Do not add Spark host/device memory pools together.

Test data-seed/order-seed separation, exact paired permutation/exposure, unchanged
hierarchy and frozen targets, full-backbone gradients, seed/RNG persistence and
sharded interrupted recovery, fixed endpoint selection, source/plan tampering and
finite outer retries/budgets. Run the full pytest suite and Ruff before launch.
Fixtures are software evidence only. Training progress reports remain every50
optimizer steps; evaluation/failed-stage changes are reported when meaningful.

## Commands and artifacts

The shared implementation is `src/ncm_lab/block8/coverage_seed_study.py`.
The launcher and read-only monitor compose it. Run from the repository root;
replace the absolute paths below with the intended completed parent and new root.
Planning verifies local receipts and writes immutable source/configuration plans;
it starts no model work or downloads:

```bash
python -u scripts/run_block8_seed_replication.py \
  --parent /ABS/COMPLETED-COVERAGE \
  --output /ABS/NEW-SEED-PROGRAM
```

After software validation and resource admission, execute both pairs sequentially:

```bash
python -u scripts/run_block8_seed_replication.py \
  --output /ABS/NEW-SEED-PROGRAM --execute
```

Resume using the same directory or its `plan.json`. It waits for the existing
writer lock and dispatches to verified frozen source before loading the plan;
it does not clear a live lock or regenerate the data. Completed jobs are reused:

```bash
python -u scripts/run_block8_seed_replication.py \
  --resume /ABS/NEW-SEED-PROGRAM/plan.json --execute
python -u scripts/monitor_block8_seed_replication.py \
  --output /ABS/NEW-SEED-PROGRAM --report-every 50
```

The root contains `replication_spec.json`, `plan.json`, `resolved_config.json`,
verified source under `executors/`, capped `controller.log`, persistent
`controller-invocations.json`, root `status.json` and the final three-pair
`results.json`. Each `seed-*` child retains the ordinary ten-job coverage outputs,
raw full-answer cases, metric JSONL, full-state recovery sidecars, fixed exports,
attempt receipts and work/write ledgers. An observation stopping on its own finite
read/poll allowance does not stop the separately running experiment.

The prepared real program is
`runs/block8_seed_replication/20261206-fixed-bank-r1`. Its source is
`88232899a97cbf385fd3fdcf0ec1a25afff1d7e8ee8f5bbf26a3eb3f6e231d43`.
The sealed-data audit and software logs are under its `validation/` directory.
Do not infer real-model outcomes from the software subprocess fixture.
