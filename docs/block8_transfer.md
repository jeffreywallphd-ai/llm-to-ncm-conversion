# Frozen complete-answer transfer and prefix experiment

The completed [curriculum comparison](block8_curriculum_results_2026-12-04.md)
improved narrow eight-token task performance but did not show a curriculum
advantage. Both arms still performed better when committing one token, while
some families remained weak at either width. Before another training allocation,
this experiment tests the remaining mechanisms and transfer using frozen exports.
There are **zero optimizer updates** and no change to the hierarchy or codec.

## Models and data

Use the original step-20,000 native export and the fixed direct/curriculum +500
exports. Check loaded parameter fingerprints against their completed parent
evaluations. Native conditions commit eight tokens for all three exports and one
token for the two adapted exports. Every proposal still computes all eight slots,
all 36 layers and all 32 hierarchy updates. One-token emission is diagnostic and
does not add an AR correction model.

A separate worker loads original pinned Qwen3-8B in BF16 as a frozen greedy AR
capability control. It uses the same non-thinking prompt template, EOS policy,
special-token suppression and 128-token generation cap. It never supplies tokens,
states or targets to native generation. This is not an external semi-AR baseline
or a quality-matched throughput comparison.

Freeze 512 new instances, 32 for each original synthetic family, plus 128 tasks,
16 from each longer/compositional family: sorting 16 integers, copying 32 integers,
JSON with 16 integers, copying eight fields, and four standalone function tasks
(operation chain, conditional branches, six-element return list, affine clamp).
Gold functions have eight explicit input/output tests. New longer references span
37–96 tokens with the pinned tokenizer, versus at most 22 in the training study.
Observed prompts are at most 123 tokens; admission bounds remain 256 prompt and
128 complete-answer tokens, including genuine EOS.

Exclude every prior algorithmic group and parameter-instance key. Normalize
commuted arithmetic parameters and sorting input order for stronger exclusion.
Instances are unique across the new cohorts; no new data enter training. This
does not establish absence from Qwen pretraining or the earlier natural-language
training corpus. New shared-family instances and longer/compositional transfer
are reported separately, with no pooling or broad-language accuracy claim.

## Prefix measurements and safeguards

For every genuine reference block, propose eight slots with a causal cache
containing only the prompt and earlier reference blocks. The future reference,
true length/mask and task tests never enter native forward. Score detached output
logits afterward: raw full-vocabulary NLL, masked greedy predictions, slot accuracy
and all-block exactness. Use actual final partial-block lengths, not padding labels.

For factual eight-token generation, a read-only vocabulary-head observer records
the logits already used for each actual proposal. It returns `None`, never changes
logits, and never supplies stopping information. A preflight on one short and one
long task per export compares observed versus unobserved generation, and repeats
with different reference IDs and a different true length. All generated outputs
must match. Tests also exercise observer removal after a budget failure.

Compare generated-prefix and oracle-prefix NLL at the same absolute reference
positions that were actually committed before EOS. Record survival/position
denominators and prefix divergence; do not invent post-EOS observations. This is a
reference-continuation counterfactual, not semantic correctness. Alternative
correct code and allowed edge whitespace can have different tokenizations;
report non-code exact-format tasks separately and retain that limitation. If all
oracle blocks are exact, identically cached greedy
generation must reproduce the complete reference; preserve and flag discrepancies.

The AR control additionally scores pointwise causal reference states at `P-1+j`.
No teacher/codec target is consumed by a native forward. Frozen-parameter stamps,
gradient absence, all-update observers, actual slot/layer dimensions and finite
logits are checked. Gold-prefix and free-running caches use the same block geometry.

## Fixed analysis

The primary cohort is the 512 new shared-family instances. Three paired contrasts
are declared before model outputs: curriculum8 minus direct8, direct8 minus direct1,
and curriculum8 minus curriculum1 complete correctness. Use 10,000 family-stratified
bootstrap draws per contrast, 98.333% intervals, exact McNemar tests and Holm across
three contrasts. Tied conditions retain nonzero uncertainty bounds. Do not select
a winner automatically. Case intervals do not measure training-seed variation.

Secondary reports include the separate 128-task transfer cohort, original Qwen AR,
all families and domains, genuine stopping, functional code admission/pass counts,
gold-prefix slot NLL/accuracy and matched generated-prefix NLL. Task correctness
and genuine EOS are both required for complete correctness. Function answers must
have the requested closed-code-block format and pass all eight isolated tests.
Namespace failures are infrastructure failures, never fabricated model failures.

The decision after completion is conditional: weak oracle-prefix predictions
favor data/target/slot-learning work; strong oracle predictions with degraded
generated-prefix behavior favor a targeted history-robustness test; substantial
AR-control failures require fixing task/data assumptions before blaming the
hierarchy. Poor longer/compositional transfer motivates broader training coverage.
Any recipe comparison still needs training-seed replication before scaling.

These are hypotheses motivated by local outcomes and primary research, not
imported guarantees. [Blockwise SFT](https://arxiv.org/abs/2508.19529) motivates
checking supervision/decoding alignment; [prefix intervention work](https://aclanthology.org/2021.emnlp-main.415/)
supports measuring exposure effects instead of assuming they dominate; and
[benchmark variance research](https://arxiv.org/abs/2406.10229) motivates paired
uncertainty and distinguishing task variation from seed variation. Their settings
and architectures differ from this native model.

## Finite execution and recovery

Each job has two attempts, 250,000 work units, 120 million source positions,
1.5 million answer/canvas positions, 2 GiB retained storage and 4 GiB cumulative
writes. Per-job aggregate limits are twice these; the whole plan has 1.2 million
work units, 650 million source positions, eight million answer/canvas positions,
8 GiB storage and 16 GiB writes. Worker logs are capped at 16 MiB. Native model
parameters are capped at 20 GB and observed CUDA allocation at 32 GB; admission
requires parameter headroom plus 2 GiB. Only one model worker runs at once.
Keep a 50 GB free-disk reserve and the four-hour durable-progress inactivity guard,
with elapsed observations and no absolute-hour training cutoff.

Save each completed case immutably with plan/source/model identity and a content
hash. A retry reuses only verified complete cases and retains failed attempts,
raw outputs and cumulative ledgers. It may redo a partly computed case. All code
execution, including generated functions, uses the pinned resource-limited
Bubblewrap namespace; never execute model-generated Python on the host.
Fixtures validate software only. Run the required full pytest and Ruff checks
before sealing and launching the real plan.

From this worktree, plan without model execution:

```bash
NCM_REPO_ROOT=. \
PYTHONPATH=./src \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
./.venv/bin/python -u \
  scripts/run_block8_transfer.py \
  --parent runs/block8_curriculum/20261203-complete-answer \
  --output runs/block8_transfer/20261204-prefix-transfer
```

Append `--execute` to launch after validation. Resume with the same `--output` and
`--execute` after interruption; the sealed executor and verified cases are reused.
For step-based monitoring, use the same interpreter/environment with
`scripts/run_block8_transfer.py --output runs/block8_transfer/20261204-prefix-transfer --monitor`.
It reports stage changes, completed-case milestones every 50 cases and failures;
polling does not trigger periodic time-based reports or stop the model job.
