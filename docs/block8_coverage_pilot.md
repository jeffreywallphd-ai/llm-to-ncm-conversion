# Full8 long-task coverage pilot

Status: launched after821 passing CPU tests,3 optional CUDA skips and clean Ruff.
Frozen targets and baseline evaluation are complete after successful authored-reference QA;
Replay completed 1,000 updates, final evaluation and verified export. Commit1/
commit8 score 233/207 long and 109/90 short; prescribed optimizer retirement is
complete. Expanded training launched December 6 at 01:05:51 UTC from the same
common650 parameters with a fresh optimizer. Expanded completed its fixed
1,000-update endpoint: commit1/commit8 score 247/221 long and 110/95 short.
Its full recovery 1,000 was audited while present, export independently verified
and successful optimizer retired as prescribed. The full study is complete:
confirmation replay210/256, expanded224/256 and original Qwen AR254/256. The
registered +5.47pp effect/case interval[3.12,8.20] and retention guard pass,
supporting seed replication; no automatic winner is selected.
This document fixes the comparison before
looking at its model outcomes. The offline real-tokenizer preparation audit found
all128 matched expanded references and disjoint256/256 dev/confirmation groups.
The paired1000-update schedule has46843 valid labels and4313 EOS anchors per arm,
8000 native views,6808 unique expanded positions and at least two visits to each.
Freeze the final executable plan and pass full validation before model work starts.

The preceding model fits16/16 training examples and14/16 separate dev examples,
including all8 functions in both splits. Separate sorting remains0/2. The next
question is whether broader parameter coverage improves full8 generalization,
with short-task rehearsal protecting earlier capabilities. This is a data-coverage
comparison within the unchanged hierarchy, not an external architecture baseline.

## Common model and controlled difference

Both arms warm-start the same verified650 **parameter export** with fresh,
identically initialized optimizer/scheduler/RNG state. Retired AdamW moments are
not resumed. Keep the pinned Qwen3-8B family, all36 layers, four initial queries,
width384, all32 physical hierarchy updates,8 physical/committed slots and all16
cumulative losses. Preserve hard text CE +0.1 frozen-codec latent loss +0.1 causal
CE, normalized by actual valid positions. Future labels, answer masks and frozen
targets remain outside native forward. There is no drafter or AR repair.

| Arm | Long training examples | Common short training replay |
| --- | ---: | ---: |
| Replay control | Original16 learnability examples | Original512 short TRAIN examples |
| Expanded coverage | 128 new examples,16 per8 families | Same512 short TRAIN examples |

The data factor is new parameter diversity. Initial weights, optimizer policy,
short draws, native-view counts, valid-label counts, terminal anchors and physical
geometry are paired. Source-token work may differ because prompts differ; record
it separately. Both arms use the same new mixed-training recipe, so comparison
with the preceding gate alone cannot isolate every recipe change.

Use1000 completed optimizer updates per arm,8 block views/update (four short,
four long), backbone/new-module peak rates2e-6/2e-5,20 warmup updates, cosine
minimum ratio0.1, gradient clipping1 and weight decay0.01. This lower-rate warm
start is intended to preserve the learned readout while permitting adaptation.
It is a proposed setting awaiting validation, not an optimality claim. Seed20261206 is fixed.
There is one training seed per arm; promising results require replication.

## Data and paired schedule

Retain the original eight long families and independently authored complete
references/functions. All references include genuine EOS, at most128 positions;
prompts remain bounded by256 positions. Keep whole conversation/parameter groups
together. New long train/dev/confirmation exclude all1280 prior algorithmic
groups plus all32 learnability-gate groups. Reuse of old512 short training rows
is intentional rehearsal. Old128 short dev rows stay a retention panel.

Prepare128 new long TRAIN,256 new DEV and256 untouched CONFIRMATION examples,
balanced by family. Train length strata match the old two training references
per family: sort48/48,copy96/96,JSON52/52,fields37/37,chain46/44,branch42/42,
list48/48,clamp57/58. Preserve labels and EOS; choose genuinely matching records
rather than editing answers to force a match. New dev/confirmation can retain the
generator's ordinary bounded lengths; document their measured distributions.

For each paired long view, choose the same family, true-answer length and block
index; choose different parameter groups from each arm's eligible pool. One long
terminal anchor and three nonterminal8-position blocks per update retain exact
valid-label/EOS pairing. Cycle shuffled record/block pools to avoid long gaps for
rare blocks. Audit that the expanded schedule visits every training position at
least twice within the fixed horizon, or revise the design before sealing.

The four short views are identical across arms, including one terminal anchor
and three reference-block draws. Mixing is by view count; actual label counts
determine loss weights. Do not call it equal token weighting without measuring
those counts. The original teacher/codec and normalization remain frozen. Validate
all authored functions in the pinned resource-limited namespace before launch;
fixtures remain software evidence only.

## Measurement and selection

- Measure the common initialization on new dev256 and short retention128. A
  frozen direct+500 reference on the same panels can quantify the warm-start
  context without adding another training arm.
- At250/500/750/1000, evaluate complete greedy8 answers on the same dev and
  retention panels. Record genuine EOS, complete task correctness, isolated
  functional code, admission failures and per-family counts. At the fixed end,
  commit1 diagnostics retain all8 physical slots and32 updates.
- Select **the fixed1000-update endpoint** in both arms. Dev does not choose a
  checkpoint or alter training. Score untouched confirmation only after both
  fixed exports are complete. A separate original-Qwen AR capability control is
  informative but does not form a matched architectural intervention.
- Primary contrast: expanded-minus-replay complete-correct rate at full8 on the
  same256 confirmation groups, with a family-stratified paired bootstrap
  (5000 resamples, fixed seed). A promising pilot requires a positive95% interval
  and at least5 percentage points in the point estimate. Report family results
  and the code/EOS breakdown; do not count eight function tests as eight cases.
- Retention guard: report paired changes on the128 short cases from the common
  initialization. A loss exceeding5 percentage points or an inconclusive
  non-inferiority interval calls for more evidence or recipe revision before
  scaling. Secondary diagnostics do not acquire primary-test status afterward.
  Case intervals do not measure training-seed variance.

Export metadata should use `selection_loss=null` for a fixed endpoint, with an
explicit selection rule, unless it records a clearly named actual measurement.
Do not repeat the completed gate's legacy0.0 placeholder as a validation result.

## Recovery and finite budgets

Serialize GPU jobs. Save full model/optimizer/scheduler/RNG, sampler identity and
exposure state at the first10 updates and every100 updates, including the final
endpoint. Retain one active successful recovery until its replacement commits.
At the fixed endpoint, export parameters and independently verify all weight
shards/tokenizer files before retiring that successful stage's optimizer state,
regardless of which scientific arm wins. Preserve failed/interrupted attempts
and every prior experiment. Warm starts from exports use a fresh optimizer.

Keep four-hour durable-progress inactivity checks and elapsed observations,
without absolute-hour training limits. Print every optimizer step with losses,
gradient norm, learning rates and the ten-step average/ETA; human reports remain
every50 steps or on failures. Preparation monitoring reports major stages.

Intended ceilings, to be checked against the exact compiled schedule:

| Allowance | Attempt | Job aggregate | Whole phase |
| --- | ---: | ---: | ---: |
| Charged work units | 200000 | 400000 | 1000000 |
| Source positions | 80000000 | 160000000 | 400000000 |
| Answer/canvas positions | 1000000 | 2000000 | 6000000 |
| Retained bytes | 200000000000 | 280000000000 | 280000000000 |
| Cumulative writes | 1200000000000 | 2400000000000 | 2500000000000 |

Use at most two attempts/job,16MiB worker logs and50GB free-disk reserve. Admit
the actual two-recovery/one-export staging policy (181.58GB for this8B model),
including existing retained states and the shared phase cap. Never infer free
memory by adding Spark host/device pools; use one effective unified-memory
capacity for model admission. Planned full recoveries and both
exports fit the write/storage ceilings; preparation and endpoint measurements
must also be charged. Native rollout work includes causal prefill and committed
cache updates as well as hierarchy proposals. Final commit1 evaluation can use
128 proposals and128 commits per case; the pre-launch ceiling was increased from
120000 to200000 attempt work units to cover this bounded diagnostic. Training
steps, labels and scientific settings are unchanged. Document these work units
separately from GPU FLOPs.

Keep shared code in `src/ncm_lab`; compose existing target, loss, hierarchy,
optimizer, export, scoring and sharded-recovery primitives. Freeze source, data,
draws, settings and all dependency hashes. Register new modules explicitly in
legacy inventory compatibility and pin the full source hash. Test actual lengths,
paired labels/EOS, all32 updates/16 losses, full-backbone gradients, target
freezing, split isolation, data/scorer integrity and exact sharded recovery.
Run full pytest and Ruff before any real launch. A scientific negative remains
an outcome; only actual software faults justify a reviewed repair/retry.

The choice is an inference from [the measured gate](block8_long8_results_2026-12-05.md)
and [the cumulative record](experiment_summary.md). [Blockwise SFT](https://arxiv.org/abs/2508.19529)
and [NAR data-complexity work](https://arxiv.org/abs/1911.02727) motivate coherent,
aligned data and controlled comparisons, but study different architectures and
do not validate this native model or the proposed hyperparameters.

## Decisions after the fixed comparison

| Observed pattern | Next discriminating experiment |
| --- | --- |
| Expanded full8 gains meet the primary margin/interval and retention guard | Replicate the coverage comparison across training seeds before broader task/template transfer. |
| Expanded gains but short retention declines or remains uncertain | Test a controlled rehearsal-ratio or learning-rate change; preserve the current fixed outcomes. |
| Arms improve similarly | Examine intervals for practical equivalence versus insufficient evidence; the common recipe may explain improvement. Do not attribute it uniquely to diversity. |
| Commit1 remains strong while full8 is weak | Measure correct-prefix per-slot/block errors and generated-history drift on the final exports; isolate coordination before changing hierarchy or scaling training. |
| Both native widths are weak while original AR succeeds | Audit native fit, preservation and supervision, and test a narrowly controlled recipe change. Longer continuation requires a declared follow-up supported by the learning trajectory. |
| Original AR also fails particular families | Independently audit prompt/gold/scoring/censoring before calling native failures architectural. Preserve strict outcomes unless an actual software/data fault is established. |

These are follow-up choices, not rules for changing the present horizon, scoring,
confirmation set or primary contrast after observing results. Report all families
and discordant cases, along with uncertainty and the single-seed limitation.

## Operator entry point

The corrected sealed preparation is under
`runs/block8_coverage/20261205-long-data-r2/plan.json`. It launched at14:06 UTC on
December5 after full validation. The earlier `20261205-long-data` plan/source
is retained and marked superseded; a CPU integration test caught its AR-control
construction bug before any real model attempt. Data/draws/scientific settings
are unchanged in the corrected preparation.

The phase is already running. If interrupted, resume the serialized phase with:

```bash
NCM_REPO_ROOT=. \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=./runs/block8_coverage/20261205-long-data-r2/executors/371f4f7512cc18cf8d43a79a07fc8dbb0808af57a0a3b0a70614657f71d2c1e0 \
./.venv/bin/python -u \
  ./scripts/run_block8_coverage.py \
  --output ./runs/block8_coverage/20261205-long-data-r2 \
  --execute
```

Use the same entry point with `--monitor` instead of `--execute` for stage/step
output. Worker source is the immutable executor bound to the plan. Active full
recovery includes optimizer/RNG/scheduler; completed exports are parameter-only
warm starts. Data/work audit (`docs/block8_coverage_data_audit_2026-12-05.json`, local artifact) and
source audit (`docs/block8_coverage_source_audit_2026-12-05.json`, local artifact).
