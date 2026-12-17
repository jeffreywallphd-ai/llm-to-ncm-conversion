# Hierarchical Block8 GPU preflight — 2026-12-08

The four-mode study stopped at its first strict BF16 CUDA cache-parity gate.
No complete answers were generated or scored. The failure is preserved; neither
the tolerances nor any outcome has been changed.

Software validation passed882 tests, with three optional CUDA tests skipped and
three existing multiprocessing-fork warnings; Ruff passed. The exact tested
source is `ecebcdaa6358850e8a9a529cb654ffb8bf6d69584b5c671ac6ec474e3220c6da`.
These CPU checks do not substitute for the real Spark numerical preflight.

## Actual GPU result

The fixed expanded checkpoint loaded successfully on GB10, with16,501,200,960
parameter bytes and the expected full-model fingerprint
`ef098441579bfdcd27f3db156f1722e52e659a3d07edc24acdd6c34474e89d9d`.
The first prefix was held-in `held-coverage-code_branch-10`, offset0,65 tokens.
Both cached and uncached paths passed finite/shape checks, all36 layers/all32
hierarchy updates, physical8 slots, positions65–72 and unchanged65-token text cache.

| Cached versus uncached BF16 logits | Observed |
| --- | ---: |
| Maximum absolute error | 0.3125 |
| RMS error | 0.0458422 |
| Relative L2 error | 0.0158586 |
| Outside `0.08 + 0.02 * abs(full)` | 2.56358% |
| Argmax disagreements | 0 /8 |
| Uncached top-one margins | 14.5–18.25 |

The registered gate requires zero outside-tolerance logits and zero argmax
disagreements. It therefore correctly stopped the study. Agreement of eight
argmax choices on this one prefix is not a quality result or evidence of numerical
agreement on other prefixes. No three-model/four-mode score table exists yet.

The failed attempt used three backbone traversals,211 source positions,16 answer
positions and16 canvas positions. Its conservative model-asset read reservation
was33,044,193,414 bytes. One model attempt remains under the original two-attempt
contract. The run closed after28.48 observed seconds; no clock or work cap caused
the failure. The failed parity JSON, receipt, source snapshot and charges remain.

## Prelaunch metadata correction

The unused first plan had been sealed with CUDA hidden. Torch's configuration
report adds CUDA-runtime, architecture and CuDNN diagnostic lines when CUDA is
visible, changing the report hash even with identical compiled settings, package
versions and backend flags. Its launch guard rejected that plan before any model
attempt. Preserve it under `20261208-four-mode-r1`; the GPU-visible successor is
`20261208-four-mode-r2`. Data, weights, source, modes, scoring and numeric caps are
identical. Both planning attempts and the first32MiB write charges were carried;
the predecessor's6.83MB logical artifacts are included in successor storage.

## Next numerical validation

The current evidence does not distinguish backend/rounding effects from a cache
implementation problem. PyTorch documents differences between mathematically
equivalent batched/sliced operations and reduced-precision computations. This
motivates controls, not an explanation already established for this model.
[PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html).

Select a bounded calibration using the same adapted checkpoint and three fixed
prefixes: the failed held-in branch at0, fresh sorting at0 and fresh clamp at8.
Compare default BF16, BF16 with math SDPA, math BF16 with reduced GEMM accumulation
disabled, and math FP32 with TF32 disabled. Include causal-cache and same-path
repeat controls. Record raw errors, argmax/margins, probability KL/TV, reference
NLL and layer-wise prefix/answer differences. All native proposals retain8 slots
and32 updates; no training or full-response generation occurs. The original
failed gate remains unchanged. The installed2.13 APIs were inspected locally;
the current public docs also describe explicit backend selection.
[SDPA backend control](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.sdpa_kernel.html).

The calibration is selected, not yet executed. Its finite limits allow at most
two attempts, one checkpoint load/attempt,128/256 actual backbone calls,
20k/40k work,1M/2M source positions,4,096/8,192 answer/canvas positions,
512MiB/1GiB retained data,1GiB/2GiB logical writes and48GiB/96GiB model-asset
reads. FP32 control admission permits40GB parameters/48GB CUDA allocation,
with four-hour inactivity checks. Preserve BF16 weights by an exact round-trip
fingerprint check after the FP32 control. This calibration does not replace the
uncompleted768-conversation study. Further training and any new loss remain
unselected pending measured numerical diagnosis.

Evidence:

- `runs/block8_commitment_diagnostic/20261208-four-mode-r1/validation/full-software-validation-ecebcdaa.json`.
- `runs/block8_commitment_diagnostic/20261208-four-mode-r1/validation/launch-contract-rejection.json`.
- `runs/block8_commitment_diagnostic/20261208-four-mode-r2/validation/prelaunch-successor.json`.
- `runs/block8_commitment_diagnostic/20261208-four-mode-r2/validation/gpu-preflight-failure.json`.
- `runs/block8_cache_numerics/20261208-prefix-calibration-r1/selection.json`.
