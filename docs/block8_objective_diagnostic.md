# Fixed-weight objective and position diagnostic

Selected after the completed [fourfold coverage study](block8_coverage_scaling_results_2026-12-10.md):
broader native8 reaches232/256 fresh long versus256/256 with the same backbone
using causal decoding. Native training CE becomes small while latent loss stays
larger, but those scalar magnitudes do not establish gradient dominance.

Status: completed/audited2026-12-10 on frozen source7f35c7ad. Actual8B
controller2203 exits0 after18 batches/144 views from80 groups; final full parameter
fingerprint is unchanged, no optimizer update occurs and peak allocated CUDA
memory is68.66GB. Independent closure passes first attempt. Full software
validation passed945 tests/3 optional skips/3 existing fork warnings and Ruff.
See the [completed report](block8_objective_diagnostic_results_2026-12-10.md) for
measured gradients, sampling limitations and preserved prelaunch failures.
The original prospective design below remains unchanged. The next latent-weight
quality pilot is selected but not yet implemented or launched.

## Fixed design

Use the verified broader1,000-update parameter export, original frozen fine
targets/scales, physical eight-token canvas, all32 updates and all16 latent losses.
Select four long conversations per family from fitting and development pools,
and one per short rehearsal family, deterministically before execution. Probe
first and true terminal blocks for each long conversation and first blocks for
short rehearsal:144 dependent views from80 conversations in18 balanced batches.
No confirmation conversation enters selection or any forward/backward.

For each batch separately accumulate full-parameter gradients of native text CE,
latent loss, causal auxiliary CE and the current combined objective. Each pass
uses the same RNG state and true-label-weighted mean, fixed parameters and the
unchanged default training attention backend. Record raw component norms, their
current weighted norm ratios, cosines to native CE, missing-gradient counts and
all32 gate gradients. Missing gradients represent zeros in full-space norms and
dot products; a zero norm makes its cosine undefined, not evidence of agreement.
Use tiled FP32 products/FP64 reductions on the actual parameter-gradient dtype;
do not flatten/copy full8B vectors to FP32 or construct optimizer states.

Record actual per-slot CE/argmax accuracy from prompt-only native forwards.
Gold labels, masks, true lengths and fine targets are consumed outside that API.
Separately measure the same gold-prefix views in eval-mode uncached MathSDPA,
the completed study's inference policy. Report token disagreements and CE changes
between these two execution conditions without assuming parity or changing any
existing numerical gate/tolerance. Zero attention dropout is required. Isolate
full non-EOS eight-token views from terminal/partial observations when comparing
position profiles. These measurements concern selected existing probes and
dependent views; no quality interval, causal mechanism or seed-variance claim.

No optimizer update, teacher/codec update, candidate-code execution, download or
parameter export occurs. Clear every gradient, compare parameter version stamps
and stream the full parameter fingerprint again after the final batch. Preserve
all failed attempts and immutable source/runtime/input/probe configurations.

## Resources and recovery

Each attempt has10,000 work units,5M source positions,100k answer/canvas positions,
32GB retained storage and128MiB conservative writes. Two attempts share20,000
work units/10M source/200k answer/canvas,64GB retained and256MiB writes. Asset
reads reserve128GiB/attempt,256GiB aggregate. Bounded planning/read invocations
use the shared finite metadata ledger; planning has two32MiB reservations.
Training storage admission is not used: no optimizer/recovery payload is created.
The conservative inference inventory also checks external-weight staging, then
adds current/reference gradient buffers and bounded tile scratch to the declared
activation reserve. Require known capacity and an actual112GB CUDA allocation
cap, with a30GB free-disk reserve. Four-hour durable-progress inactivity replaces
an absolute-hour cutoff; elapsed remains observed.

Each completed batch is a small immutable artifact under its owning attempt;
the final result is usable only with a completed matching receipt. A failed
attempt is retained and a new attempt recomputes the fixed probes. There is no
optimizer state to resume or retire. The previous study's exported parameters
and all failed/retired-state manifests are untouched.

## Decision after measurement

Inspect per-batch fitting/development agreement, not just averaged scalar losses.
If weighted auxiliary gradients consistently overwhelm or oppose native CE,
test one lower positive auxiliary weight against the unchanged objective. If
that explanation is unsupported and later-slot errors remain pronounced, test
uniform versus modest later-slot token weighting while preserving EOS weight
and total label mass. If execution conditions disagree substantially, investigate
numerical alignment first. These are exploratory decisions, not automatic
winner selection or established fixes. Any quality pilot needs matched work,
fixed endpoints, retention checks and newly sealed confirmation groups.

Gradient scale/interference has precedents in
[GradNorm](https://arxiv.org/abs/1711.02257) and
[PCGrad](https://arxiv.org/abs/2001.06782). Their results motivate measurement;
neither establishes efficacy for this hierarchy.

## Commands

Plan only, without model execution:

```bash
python scripts/run_block8_objective_diagnostic.py \
  --parent runs/block8_coverage_scaling/20261209-coverage512-r1 \
  --output runs/block8_objective_diagnostic/20261210-broader-r4
```

After validation, add `--execute`. Reuse the same output to retry within the
two-attempt cap; completed receipt ownership makes repetition idempotent.
Use `--monitor --output <same directory>` for current durable batch/stage status.
