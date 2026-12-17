# Full-eight-token long-answer learnability gate

The [transfer diagnostic](block8_transfer_results_2026-12-05.md) found strong
one/eight-token gaps on longer tasks despite correct-prefix and cache checks.
The previous complete-answer gate used two-token commitment and shorter answers.
This study tests whether the unchanged hierarchy can learn complete longer
answers at full eight-token commitment before allocating broader training.

## Frozen scientific design

- Initialize from the direct +500 **parameter export**, with a fresh optimizer.
  This is not continuation of its retired AdamW state. Gate weights do not
  automatically initialize a subsequent broader experiment.
- Preserve the full pinned Qwen3-8B backbone, four initial queries, width384,
  all36 layers, all32 hierarchy updates and all16 cumulative latent losses.
  One native traversal predicts eight slots; no drafter, AR correction or repair.
- Use independently authored answers for sixteen new training tasks and sixteen
  separate dev tasks, two per split from each of the eight longer/compositional
  families. Exclude all1280 prior algorithmic groups/parameter keys and keep
  complete function tests with their conversation group. No locked test is used.
  Actual new references span37–96 tokens; prompts are at most123 tokens.
- Frozen original-Qwen causal states at `P-1+j` pass pointwise through the original
  frozen codec. Use its existing loss scales; dev data never fit normalization.
  Native forward receives only prompt and earlier committed/reference text.
  Future labels, lengths/masks and fine codes score outputs outside that API.
- Train on four reference blocks per update, including one terminal-block anchor.
  All remaining draws are from training rows only. Compute all eight physical
  slots while supervising each block's true length, including genuine EOS and
  excluding padding/post-EOS labels. Use hard CE +0.1 latent loss +0.1 causal CE,
  normalized by actual supervised positions. The causal auxiliary head is not an
  inference correction model.
- Use at most800 completed optimizer updates, backbone/new-module learning rates
  `1e-5/1e-4`,20 warmup updates, cosine decay to0.1 of peak, gradient clipping1.0,
  weight decay0.01 and the existing tiled FP32-moment optimizer.

Evaluate complete eight-token greedy answers with a fixed128-token cap at update0,
every50 updates and the terminal update. **Pass only after two consecutive
scheduled held-in checks reach at least15/16 complete-correct answers and all
eight code cases are complete/functional, including genuine EOS.** A function
passing tests without genuine EOS cannot satisfy the code gate. All generated
Python runs solely in the pinned resource-limited Bubblewrap namespace.

Dev outcomes are reported separately at the same checks. They never select a
checkpoint or declare the gate passed. A pass establishes only held-in complete
long-answer learnability, not broad quality, an optimal recipe, novelty or speed.
A negative result at800 remains a scientific negative: preserve it and investigate
supervision/per-block behavior before scaling; do not silently extend the horizon.

## Recovery, budgets and output

Save full model/optimizer/scheduler/RNG, cumulative exposure, gate history and
sampler identity at the first10 updates, every100, on a gate pass and at the final
endpoint. Resume only the same immutable plan/source with verified sharded state.
Retain the latest active full recovery; retire older successful new recoveries
after replacement. Preserve failed attempts and every earlier experiment. After
success, verify every final-export weight shard and tokenizer file before retiring
that successful stage's optimizer recovery. Negative gates retain their full state.

The phase has two attempts per job,300000 aggregate work units,200million source
positions,3million answer/canvas positions,280GB retained storage and2.5TB
cumulative writes. Per-attempt caps are120000 work units,80million source
positions,1million answer/canvas positions,200GB storage and1.2TB writes;
per-job aggregates are240000/160million/2million/280GB/2.4TB respectively.
Worker logs are limited to16MiB. Maintain a50GB free-disk reserve. About332GB was
available at design time; retained/staging caps account for full sharded recovery
and preserve earlier failed states. Retries also consume remaining phase caps.

Full8B training reuses the existing meta parameter inventory/capacity assessment
and measures the actual optimizer/recovery implementation. Workflow-specific
training admission includes weights, gradients, FP32 moments and the original
activation reserve. Storage admission covers two simultaneous full recoveries,
one export and64MiB metadata headroom (181580319424 bytes for the real model).
Existing failed states separately count against phase storage and current free
space; the50GB free reserve and finite caps remain enforced. The generic shared
training estimate reserves three recoveries and three exports and does not model
this retention policy. Retain four-hour durable-progress inactivity
checks and elapsed observations, with no absolute-hour training cutoff. Each
completed step prints losses, gradient norm, learning rates, progress and the
shared estimator, recalculated every10 completed updates and otherwise reused.
Monitoring reports actual stage/step changes, not timed heartbeat messages.

Run full pytest/Ruff and target/gradient/geometry/recovery tests before sealing
and launching. Fixtures validate software only. The report always records the
gate outcome; a failed learnability threshold is not treated as a software bug.

## Operator commands

From this worktree, plan without starting model work:

```bash
NCM_REPO_ROOT=. \
PYTHONPATH=./src \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
./.venv/bin/python -u \
  scripts/run_block8_long_gate.py \
  --parent runs/block8_transfer/20261204-prefix-transfer \
  --output runs/block8_long_gate/20261205-full8-long-r2
```

After validation, append `--execute` to prepare frozen targets, train/evaluate the
gate and report its result. Resume after interruption with the same interpreter,
environment, `--output` and `--execute`; verified committed targets/evaluations and
the latest full recovery are reused. Use `--output ... --monitor` to observe it.

If the gate passes, the next study should broaden coherent full-block coverage
with a proper continuation control, disjoint confirmation data and explicit token,
EOS and compute accounting. If it fails, examine cached oracle versus training
predictions, hard CE and all-level target behavior before another allocation.
