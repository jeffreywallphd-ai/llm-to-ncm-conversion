# Overfit-gated offline versus on-policy Block8 pilot

This separate workflow keeps the native eight-token hierarchy, all 32 physical
refinements, one original-backbone traversal per predicted block and full-backbone
training. It uses the original selected step-20,000 export independently for the
overfit check and both pilot arms. Neither arm inherits overfit weights or the
previous pilot's step-20,500 weights. No drafter, autoregressive correction,
model download or codec retraining is involved.

Cached rollouts also prefill the prompt and compute causal states for each chosen
block's committed text. Backbone-call and processed-position counters include
this additional work alongside each native prediction's single hierarchy
traversal.

The completed [overfit and 500-update results](block8_opd_results_2026-12-02.md)
include the preserved negative generation observations and verified execution
audit. A [separate expanded evaluation](block8_expanded_eval_protocol_2026-12-02.md)
compares the same fixed exports on 768 new development conversations.

## Execution

Run from this checkout using the existing CUDA-enabled virtual environment:

```bash
./.venv/bin/python -u \
  scripts/run_block8_opd.py \
  --pool-plan runs/block8_two_arm_pilot/20261130-from-step20000/plan.json \
  --output runs/block8_opd/20261201-from-step20000 \
  --execute
```

The launcher checks and reuses the sealed 1,024-parent original-answer pool and
frozen codec/target coordinates. Planning reads existing artifacts and seals a
source snapshot; only `--execute` starts model work. After a successful overfit
gate it runs both 500-update arms sequentially, their milestone/final evaluations
and a paired comparison. Reuse `--output DIRECTORY --execute` to resume. It waits
behind kernel-owned writer/worker locks rather than deleting a live lock.

A separate read-only viewer is available:

```bash
./.venv/bin/python -u \
  scripts/monitor_block8_opd.py --output runs/block8_opd/20261201-from-step20000
```

Each optimizer step is printed. Average-step time and remaining-time estimates
refresh every ten updates and repeat between those steps. The overfit target is
an upper bound because its declared gate can finish early. Rollout collection,
teacher scoring and development cases emit work-count milestones. Polling clocks
do not generate timer-only status messages.

The first Spark recovery contained about 82.5 GB across 1,388 tensor shards.
Writing a full recovery can therefore pause optimizer-step output for several
minutes; `checkpoint_writing` identifies that work. The detached observer also
saves the step/event stream to the experiment's `monitor.log`.

## Held-in overfit check

Select 32 fixed views from distinct training conversations: sixteen full first
blocks and sixteen true terminal blocks, including genuine EOS at its original
position. Labels and masks use actual tensor lengths; the canvas stays eight
positions. These are held-in block-memorization diagnostics, not held-out evidence
or a test of complete-answer generation.

Use the original native objective (text CE + 0.1 cumulative-code loss + 0.1 causal
AR CE), fresh AdamW state, accumulation four, backbone/new learning rates
0.00001/0.0001, twenty warmup updates and a finite 400-update maximum. Measure
initially and every 25 updates. Observe refinement calls and position geometry
separately from the 36-layer backbone trace.

Pass only after two consecutive scheduled measurements achieve all of:

- Token accuracy at least 95%.
- Exact block accuracy at least 80%.
- Accuracy at every output slot at least 90%.
- Correct first-EOS position on at least 90% of terminal views.
- Mean reference-token CE at most 0.20.

The gate and sampled views are sealed before model execution. A failed gate
produces `gate_failed` and leaves both arms unlaunched. It does not automatically
relax thresholds, change labels or extend the training allowance. Preserve the
measured failure and investigate its cause in a separate declared experiment.

## Paired training protocol

Both arms use 500 optimizer updates, accumulation sixteen, backbone/new peak
learning rates 0.000002/0.00002, fifty warmup updates and the existing cosine
schedule/AdamW numerical policy. The plan seals all 8,000 parent/view draws before
execution. Each update contains:

- Four identical genuine terminal reference anchors in each arm.
- Four identical nonterminal reference anchors in each arm.
- Eight teacher-distribution training views.

Reference anchors retain the original native objective and frozen target values.
Thus each arm receives exactly 2,000 explicitly matched terminal anchors. EOS
probabilities in soft teacher targets, early student EOS and the actual number of
valid rollout positions are measured outcomes; they are not forced to agree.

For the distribution views, offline uses original reference contexts and blocks.
On-policy generates a bounded native continuation from the paired clean-prefix
anchor and trains on the final generated block and its preceding committed text.
The rollout curriculum uses one block through update 100, two through 250 and
four through 500. Early EOS ends a rollout genuinely; no tokens are fabricated
or scored after EOS. All raw generated blocks and the source student checkpoint
are preserved in query records.

The original frozen Qwen supplies full-vocabulary FP32 log probabilities at state
`P - 1 + j`, conditioned on that query's causal prefix and earlier sampled block
tokens. The same states pass through the original frozen FP32 codec to produce
raw code targets. Changed contexts always receive context-bound targets; old
reference code tensors are never silently attached to student-generated contexts.

The distribution objective is exact forward KL from teacher to native output,
plus 0.1 cumulative-code loss and 0.1 forward KL on the student's separate causal
text path. Targets are temperature one and include the full vocabulary, without
top-k approximation. Query tokens, valid lengths, teacher probabilities and code
targets remain outside the native generator's prompt-only forward API. Generated
Python is never executed.

Metrics distinguish mean anchor CE, mean native/causal KL on distribution views,
mean cumulative-code loss across all views and the overall mixed objective. They
also record teacher/student entropy, confidence, teacher probability of the
student's top token, EOS probabilities, all gate values/gradients, exact draw IDs,
coverage and hard/soft supervised-position counts. These different loss fields
are not interchangeable output-quality scores.

## Explicit adaptation and policy lag

This is a controlled adaptation inspired by
[OPDLM](https://arxiv.org/abs/2606.06712), not its masked-diffusion architecture or
an exact reproduction. Native predictions do not reveal token samples between
internal hierarchy updates. The anchored rollout curriculum is shorter than full
prompt-only on-policy response generation; final evaluation remains independent
prompt-only generation.

To avoid keeping an additional frozen 8B teacher beside full student optimizer
state on the Spark, the controller separates student rollout, teacher/codec
scoring and student training into independent processes. Rollouts refresh every
25 completed updates. The first use is one update after collection, and maximum
update lag is 25. This is refreshed/lagged on-policy training rather than exact
per-update on-policy sampling. Both arms use the same process/chunk boundaries,
schedule and recovery numerical policy. No claim is made that this adaptation
will inherit published diffusion-model results.

Recent [Un-OPD](https://arxiv.org/abs/2610.05373) work motivates auditing context
alignment and excessive confidence. This pilot records those diagnostics; it
does not claim to implement that paper's calibration or filtering algorithm.

## Evaluation, recovery and finite budgets

Reuse the exact sealed initial 64-prompt evaluation only after checking its
checkpoint, case order and generation cap. At updates 100, 200, 300 and 400 use
a 256-token cap, and at 500 use the full 1,024-token cap. Score the same fixed
reference-prefix views, save every generated answer, and repeat the common
sixteen-parent hierarchy probes. Always retain both fixed-update-500 exports;
there is no automatic winner. Scalar reference agreement, Python syntax, EOS and
repetition remain diagnostics with the same limits as the preceding pilot.
Locked test data remain unused.

Before serializing recovery state, synchronize CUDA and release unused allocator
cache to give the Spark shared-RAM headroom. Record allocated/reserved bytes
before and after at the checkpoint-writing event. Live parameters and moments
remain allocated.

Every 25-update arm chunk saves full model, FP32 optimizer moments, private BF16
rounding RNG, global/sampler RNG, analytic schedule and completed work state.
Overfit saves before scheduled measurements, and all development evaluations use
an exact recovery reference. Learning rates are restored to their saved analytic
values before strict optimizer-state validation. Targets and trajectory records
are hash-bound to the plan and their actual context/token sequences. Atomic
publication, failed-attempt receipts and prior source snapshots are preserved.
Retain the latest two full recovery checkpoints; prune only superseded committed
checkpoints according to this declared policy, preserving failed-attempt files.

Each job has at most three reviewed attempts and stops on failure. Work is bounded
per job and per whole arm: 30,000/300,000 charged calls, 100 million/one billion
visible source positions and two million/twenty million answer/canvas positions.
Training-phase retained storage is capped at 400 GB per attempt and 800 GB across
the phase. Per-job cumulative writes are capped at 500 GB (2 TB for the single
overfit job), with 6 TB aggregate writes per phase. The real run reserves 50 GB of
free disk. These generous finite caps include repeated work and do not reset at
chunk boundaries. Clock enforcement is disabled for this full Block8 launcher,
with elapsed observations and a four-hour durable-progress inactivity guard.

Source edits cannot change active workers. An implementation-only correction
requires a recorded `--output DIRECTORY --update-executor 'specific reason'`
transition before resuming. Scientific policy changes require a new experiment;
never rewrite old measurements or sealed configurations to pass the gate.

## Research scope and pilot size

These two 500-update arms screen continuation-training recipes with the hierarchy
held fixed. Architectural advantage requires an additional trained, comparable
control. Inference interventions measure dependence of the current trained model;
they do not replace that architectural comparison.

The completed offline arm contains 8,000 block-example visits and 57,037 actual
supervised token-position visits, including repeated examples. This excludes
additional context processing, teacher work and causal-path passes from the
supervision count. A larger step count on the same 1,024 conversations also repeats
existing data, so future studies should report distinct-data coverage and tokens
alongside update count and compute.

Illustrative planning bands below are recommendations, not measured industry
frequencies or guarantees of sufficient training:

| Purpose | Illustrative optimizer updates |
|---|---:|
| Operational smoke test | 1–50 |
| Small fixed-set overfit check | 50–500 |
| Early continuation-recipe screen | 500–2,000 |
| Comparative research pilot, often on a smaller faithful proxy | 5,000–50,000 or more |
| Target-scale confirmation | Set by data exposure, compute and learning curves |

For public examples, [Tensor Programs V](https://arxiv.org/html/2203.03466v1)
reports 10,000-update Transformer hyperparameter experiments and 100,000-update
BERT proxy trials. [Llama 3](https://arxiv.org/html/2407.21783v3) evaluates new data
sources with 40 billion-token annealing experiments. These are different settings
and do not prescribe a budget for this architecture.

A stronger follow-up program would define separate architecture and objective
hypotheses, validate software and fixed-set learnability, compare candidates over
several matched data/compute budgets, replicate promising comparisons, and confirm
them at the intended 8B scale. Smaller proxies must preserve the relevant hierarchy
and attention geometry, use compatible teacher/codec coordinates, and have their
rankings checked at target scale. Hyperparameter transfer cannot be assumed.

Future quality evaluation should expand beyond the current 64 development cases,
preserve conversation-group separation and a final locked test set, and measure
complete answers alongside reference loss. Syntax is only a limited coding proxy;
functional evaluation would need a separately isolated evaluator consistent with
the repository's prohibition on executing generated Python on the host. Measure
actual end-to-end inference work and quality together. Strong held-in memorization
or reduced training KL alone cannot establish generalization, hierarchy utility or
an inference-speed advantage.

The 64-case panel is a development regression screen. Its scalar-answer and
Python-syntax subsets contain only fifteen and eight cases. Repeated token
positions and multiple views of one conversation are not independent cases, and
repeated inspection of checkpoints does not create an untouched test set.

For scale, a single binary rate near 50% has approximate 95% margins of about
12 percentage points at 64 independent cases, 5 at 400, 3 at 1,000 and 2 at 2,500.
These illustrative single-rate margins are not power calculations for paired
model differences; paired uncertainty depends on discordant cases. See
[NIST proportion intervals](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm)
and [the paired McNemar test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html).
Current comparisons remain descriptive single-seed pilot observations.

A follow-up can evaluate the same saved exports on a separately frozen, balanced
500–1,000-case development panel without retraining. Final evaluation size should
follow the desired detectable effect and a power analysis, with conversation-level
uncertainty, adequate per-capability counts, training-seed variation where
affordable, and a separate held-out test after method selection. A larger sample
alone does not repair an uninformative correctness metric or biased sampling.
