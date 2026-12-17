# Completed fixed-weight objective diagnostic

The current latent objective is large relative to native text gradients,
especially within the added hierarchy. Its hierarchy gradient is weakly opposed
to the native text gradient on the selected fitting/development probes. This
supports a controlled lower-latent-weight training experiment; it does not prove
that lowering the weight will improve generation.

## Measured gradients

Each value below is the median of **batch-level** measurements. Latent norms
already include its current0.1 objective weight. The hierarchy projection is
`dot(combined_gradient, native_text_gradient) / norm(native_text_gradient)^2`
over hierarchy parameters only:1 corresponds to the native-only gradient,
zero is orthogonal and a negative value indicates opposition. It is computed
per batch before taking the median, not by multiplying cohort medians.

| Existing probe pool | Groups / batches | Latent/native norm, all parameters | Latent/native norm, hierarchy | Latent/native cosine, hierarchy | Combined hierarchy projection |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long fitting | 32 / 8 | 5.19 | 49.78 | −0.0963 | −2.62 |
| Long development | 32 / 8 | 1.14 | 5.59 | −0.0863 | 0.64 |
| Short rehearsal | 16 / 2 | 122.94 | 728.16 | −0.0096 | −10.76 |

The current combined hierarchy gradient points against native text CE on some
already-fitted probes, while its development projection is positive but reduced.
These are **raw gradients**, before AdamW preconditioning, clipping and stochastic
rounding. They do not measure the actual optimizer update's effect or prove a
cause of the observed generation errors. Very small native CE makes some norm
ratios large, particularly on the two rehearsal batches. The causal auxiliary
has no hierarchy gradient and much smaller full-space weighted ratios:
0.0093 fitting,0.00134 development and0.1234 rehearsal.

Mean per-batch text CE is0.0001205 fitting,0.004273 development and0.00000406
rehearsal; corresponding latent losses are0.4477,0.4664 and0.4879. Loss units
are different; the gradient measurements, not these scalar magnitudes alone,
motivate the next comparison.

## Position and execution observations

| Probe pool | Correct gold-prefix positions | Default-training / eval-Math argmax disagreements |
| --- | ---: | ---: |
| Long fitting | 422 / 422 | 0 / 422 |
| Long development | 421 / 422 | 0 / 422 |
| Short rehearsal | 86 / 86 | 0 / 86 |

The144 dependent views come from80 existing conversation groups. Long probes
cover first and true terminal blocks only; **middle blocks are absent**. Thus
929/930 correct positions neither establishes complete-answer success nor
contradicts the broader checkpoint's232/256 native8 confirmation score.
Gold-prefix position accuracy is not free generation, and these selected probes
do not establish a systematic later-slot accuracy decline. They do not currently
justify choosing later-slot weighting ahead of a direct latent-weight ablation.
The new quality pilot should include all-block oracle diagnostics on a fixed
development subset so this sampling limitation is addressed.

No top1 disagreements are observed between default-training and eval-mode
uncached MathSDPA on these930 positions. The conditions differ in backend/mode;
this is not a cached/full-context parity result, and it does not reverse the
earlier failed BF16 cache gate or establish parity on all prompts.

## Execution and verification

Actual8B controller2203 exits0 after all18 batches. The full8,250,600,480
parameter fingerprint remains exactly
`a7cb142a4d3b483a95dca60599760acab0bc35557ba719a7bdea9a58610c999f`.
Every gradient is cleared, no optimizer update occurs and no confirmation group,
teacher/codec update or generated-code execution enters the diagnostic. Native
and combined gradients are present for all8.25B parameters; all32 hierarchy
gate entries are finite. Presence does not mean every scalar gradient is nonzero.

Peak allocated CUDA memory is68,663,846,912 bytes, below the112GB cap. This
measures fixed-weight forward/backward/reference-gradient feasibility, **not**
full optimizer-state or recovery feasibility. Actual8B optimizer restore remains
untested. Exact charged work is2,251 units,132,357 forward source positions,
8,370 answer positions and5,760 canvas positions, matching prelaunch arithmetic.
Four-hour durable-progress inactivity remains enabled without an absolute-hour
training cutoff; elapsed is observed.

Source `7f35c7ad122ef840f48eda3ee0f59d27a46b7a62cc2d5df82c5b14a09c88aa81`
passed945 full software tests,3 optional skips/3 existing fork warnings and final
Ruff before execution. Earlier interrupted/failed software validations remain
preserved and their consumption is carried into the enclosing validation budget.
The r3 launcher was rejected before any worker/model started because the planning
sandbox hid CUDA runtime configuration details. R4 seals the same inputs,
probes, policy, design and caps on the launch host; strict source/runtime guards
remain enabled. All prior planning writes are conservatively carried into its
unchanged aggregate write caps. No scientific source changes after validation.

Run: `runs/block8_objective_diagnostic/20261210-broader-r4`.
Independent proof: `validation/completed-audit.json`. It verifies frozen source,
the actual terminal/owning closed receipt, all18 raw batch artifacts,80 groups,
labels/EOS/position geometry, full gradient metadata, independently recomputed
summaries/projections, exact work, write/read caps and prior-planning carry.
The CPU audit has no model or candidate-code execution. Its first attempt passes.

## Selected next experiment

Run two matched1,000-update arms from this same broader parameter export, with
fresh optimizers and identical draws: current latent weight0.1 versus0.01.
Keep causal auxiliary0.1, full-backbone optimization, physical8/commit8, all32
hierarchy updates and all16 positive latent losses. Preserve the current frozen
teacher/codec, scaling and short/long mixture. A new complete1,000-draw bank should
visit every canonical position of the512 long fitting problems; the step count
is chosen for that coverage rather than an arbitrary pilot duration.

Prepare new sealed long confirmation and short-retention groups, excluding all
prior inventories. Reused development is explicitly reused. Include all-block
oracle probes on a fixed development subset and final same-backbone causal
controls, without correction of native answers. Fixed endpoints and paired
case intervals remain separate from training-seed uncertainty. This is one
objective-weight change, not an architectural intervention or a demonstrated fix.

Before a long launch, establish an actual8B optimizer checkpoint/restore gate
with exact resident-state hashes and a continued update, and admit checkpoint
storage prospectively. The current178.62GB free is below the approximately
211.59GB needed to retain the first arm's export while staging two atomic full
recoveries plus the30GB reserve. At least32.97GB more space is needed under that
forecast; runtime admission must repeat. Preserve real failed/scientific outcomes;
investigate verified lossless archival of completed software fixtures or other
available storage rather than reducing the model, hierarchy or recovery contract.
See the [next protocol](block8_latent_weight_pilot.md). Implementation/testing and
launch of that quality experiment remain pending; the ongoing goal stays active.
