# Same-checkpoint cache numerical calibration

Status: completed on the actual Spark GPU. The composing workflow passed nine
software tests and Ruff, then completed all 24 selected comparisons in one model
load and 71 backbone calls. There were no optimizer updates or complete-answer
rollouts. The unchanged core's separate full regression passed 882 tests with
three optional CUDA skips; the nine workflow tests are a separate validation.

## Measured outcome

All nine native BF16 comparisons failed the original raw-logit tolerance across
the three selected prefixes and three BF16 policies. FP32 math SDPA with TF32
disabled passed all three native and all three causal comparisons. Maximum
native FP32 absolute errors were 0.0000401, 0.0000156 and 0.0000264, versus
0.3125, 0.160156 and 0.1875 under default BF16. All 24 comparisons preserved
cached/full argmax predictions. Repeating the first BF16 cached and full paths
separately produced exactly identical logits within each path. Original BF16
parameters and all captured buffers were verified exactly after the FP32 round
trip.

These observations support numerical precision/path effects on these prefixes;
they do not prove that every cache path is correct, explain the sorting errors,
or establish complete-answer quality. The original failed study stays failed.
The next full diagnostic needs a separately sealed FP32 policy applied equally
to all four modes, explicit memory admission and the full 96-comparison cache
preflight before any quality rollouts. No tolerance relaxation is selected.

Authoritative result:
`runs/block8_cache_numerics/20261208-prefix-calibration-r1/results-numerics.json`.
Actual comparison table (`runs/block8_cache_numerics/20261208-prefix-calibration-r1/attempts/numerics/20261208T153703Z-5fcc0649/report.md`, local artifact).

## Original registered design

The [preflight report](block8_gpu_preflight_2026-12-08.md) records BF16 cached/full
raw-logit errors beyond the original0.08/0.02 tolerance, without an argmax change
on the first eight slots. Keep this failed observation and the original strict
gate. Do not retry the failed main contract unchanged: it preserves the failed
parity result and only one main model attempt remains.

The immutable selection is
`runs/block8_cache_numerics/20261208-prefix-calibration-r1/selection.json`.
Use the same fixed expanded checkpoint, verified data and tested frozen core.
There are no optimizer updates, codec/target regeneration, free rollouts or
generated Python execution. Future reference tokens stay outside native forward;
only prompt plus declared earlier tokens enter each probe.

Run the three selected prefixes across four fixed numerical policies:

| Prefix | Offset |
| --- | ---: |
| held-coverage-code_branch-10 | 0 |
| diagnostic-sort16-0-canonical | 0 |
| diagnostic-code_clamp-0-canonical | 8 |

Policies: default BF16; BF16 math SDPA; BF16 math SDPA with reduced GEMM
accumulation disabled; FP32 math SDPA with TF32 disabled. Repeat the first
default native comparison to measure same-path repeatability. Include causal
cache controls for the same prefixes. Restore backend flags between policies.
Load one model, cast it only for the explicit precision control, and verify
its original BF16 fingerprint after round-tripping. Require frozen parameters,
finite outputs, exact positions/masks/cache lengths, all36 layers and all32
updates for every native proposal.

Preserve each policy's original raw tolerance result even when it fails. Record
maximum/RMS/relative errors, outside fractions, predictions/top margins, probability
KL/total variation, reference NLL and layer-wise prefix/answer differences. Store
bounded detached logits for independent inspection. These controls test numerical
behavior; they do not establish complete-answer correctness or a training remedy.

Before execution, seal the selected inputs, script/core hashes, library versions,
backend settings and finite resource contract. Use the existing bounded run,
writer, loader, frozen-model and parity components. Test the observer on actual
tiny tensors, including capture ordering, true reference tails, policy restoration,
failure preservation and actual call accounting. Software fixtures support only
implementation claims. Keep the original full-study code and outcomes unchanged.

Limits are in the selection: two attempts, one model load each,128/256 backbone
calls,20k/40k work,1M/2M source positions,4,096/8,192 answer/canvas positions,
512MiB/1GiB storage,1GiB/2GiB writes and48GiB/96GiB model-asset reads. Admit
at most40GB parameters and48GB CUDA allocations for the FP32 control, with a
50GB free-disk reserve and four-hour durable-progress inactivity checks. No
absolute training-hour cutoff is introduced. Expected controls fit below128
calls; fail closed if real work or memory exceeds the resolved caps.

If FP32 agrees and BF16 errors vary with backend/reduction policy, choose an
explicit numerical policy for a subsequent, separately sealed full diagnostic.
If FP32 still fails, investigate cache/mask/position logic before model-quality
interpretation. No tolerance is changed to make the current failed run pass.
