# Fourfold long-problem coverage: completed results

The512-problem arm improves strict eight-token confirmation accuracy by3.91
percentage points over128-problem replay, with a descriptive paired case interval
of[1.56,6.25]pp. It does **not** meet the preregistered five-point practical
threshold. The same broader checkpoint scores256/256 with ordinary causal
decoding, compared with232/256 in native eight-token mode. This motivates
investigating the block-training objective before another large coverage increase.

## Controlled comparison

Both arms start from the same verified parameter export with fresh optimizers
and complete exactly1,000 updates. Broader includes replay's128 long problems
plus384 new problems, with the same512 short rehearsal conversations. Sealed
draws match49,747 supervised tokens,3,420 EOS anchors,19,311 short/30,436 long
labels and8,000 native views per arm. All512 broader problems and27,232 true
long target positions have actually been supervised by update900.

Both arms preserve physical eight-token canvases, eight committed tokens, all32
hierarchy updates, sixteen cumulative latent losses, full-backbone optimization
and the original frozen teacher/codec. Evaluation uses full-context uncached BF16
MathSDPA in both native and causal modes. This is a separate execution cohort
from the earlier FP32/cache diagnostic; their totals must not be pooled.

## Fixed-endpoint measurements

| Panel / metric | Replay128 | Broader512 | Cases |
| --- | ---: | ---: | ---: |
| Fresh confirmation: native8 complete long | 222 | 232 | 256 |
| Fresh confirmation: native8 complete code | 125 | 123 | 128 |
| Fresh confirmation: native8 complete sorting | 1 | 13 | 32 |
| Fresh confirmation: same-backbone causal complete long | 254 | 256 | 256 |
| Fresh confirmation: same-backbone causal complete code | 128 | 128 | 128 |
| Fresh confirmation: same-backbone causal complete sorting | 30 | 32 | 32 |
| Short retention: native8 | 95 | 94 | 128 |
| Short retention: same-backbone causal | 105 | 108 | 128 |
| Development long: native8 | 222 | 231 | 256 |
| Development long: physical8/commit1 | 246 | 254 | 256 |
| Development sorting: physical8/commit1 | 22 | 30 | 32 |

Initial native8 short retention is94/128. Every response in the closed final
native and causal panels reaches genuine EOS. Commit1 still computes all eight
positions/all32 updates and changes prefix refresh and work; it is a diagnostic,
not a measured speed result or an isolated architectural intervention.

| Registered paired contrast | Difference | 95% case interval | Gains / losses |
| --- | ---: | ---: | ---: |
| Broader minus replay, fresh native8 long | +3.91pp | [1.56,6.25] | 12 / 2 |
| Replay native8 minus same-backbone causal, fresh long | −12.50pp | [−14.45,−10.55] | 0 / 32 |
| Broader native8 minus same-backbone causal, fresh long | −9.38pp | [−12.11,−6.64] | 0 / 24 |
| Replay native8 short minus initial | +0.78pp | [−2.34,3.91] | 3 / 2 |
| Broader native8 short minus initial | 0.00pp | [−2.34,2.34] | 1 / 1 |

These are family-stratified paired conversation bootstraps with5,000 resamples
per contrast. The logical primary sample is256 conversations, each evaluated by
both models. There is one training seed per arm; the intervals exclude training
seed variation. The retention guard passes, but the registered practical-margin
gate is false and no automatic winner is declared. A positive case interval is
not a replacement for the failed practical threshold or seed replication.

## Error structure and interpretation

Every primary correctness change is accounted for by twelve sorting gains/no
sorting losses and two new list-code syntax failures. All three replay and five
broader code failures are syntax errors rejected before candidate execution,
including repeated operators and missing/duplicated operands. They are genuine
failures, not merely formatting penalties. Broader sorting preserves the required
input multiset on14/32 cases versus2/32 for replay; nondecreasing outputs rise
from7/32 to21/32. Eighteen of the nineteen remaining broader sorting failures have
the wrong multiset; the other preserves the values but orders them incorrectly.

More varied supervision helps this narrow task distribution. However, perfect
causal confirmation and persistent native8 errors on identical adapted weights
make block generation the next useful target. These paths differ in attention,
hierarchy use, within-block feedback and work; the comparison does not isolate
one cause or establish an architectural ceiling. The common-initial causal
control was not measured on this cohort, so this cannot establish longitudinal
preservation of original Qwen capabilities. Synthetic shared-family confirmation
does not establish broad instruction, natural-language or coding quality.

## Evidence and recovery

Run root: `runs/block8_coverage_scaling/20261209-coverage512-r1`.
Plan SHA256: `3d144459214ec3996ea485a45a34b0f2d2a6bf7dbd5fa46c3c4921b71ac30093`.
Scientific executor: `ce8373ec934783ed1141602da63164085207a3ab333d915150be27b5d1810831`.
Its inventory contains148 Python files plus the preserved license. Prelaunch
validation passed934 tests,3 optional skips and Ruff; fixtures establish software
behavior only. Actual controller25538 exited0 after all ten jobs completed.

`validation/completed-study-audit.json` independently rehashes8,892 referenced
artifacts, binds per-stage strict-case/geometry/target/export-byte proofs,
recomputes all five registered contrasts and reconciles closed work, writes,
elapsed observations and finite caps. Main work is160,655 units,11,926,106 source
positions,755,806 answer positions and595,558 canvas positions, including25,000
CPU bootstrap draws. Main conservative writes are1,848,591,651,439 bytes, within
the2.5TB aggregate allowance. Four-hour inactivity replaces absolute-hour limits.

The first aggregate CPU verifier incorrectly compared a Python-only inventory
with an executor inventory that also contains `LICENSE`. Its failed script and
attempt are preserved. Distinct v2 verifies both the license and Python source
identity and passes within the unchanged second/last CPU attempt and all caps.
No model run failed or was repeated for this verification correction.

Both final parameter exports, tokenizer files and evaluated fingerprints pass
independent CPU byte verification. Successful full optimizer payloads were
retired after verified export, with manifests and retirement markers retained.
These final optimizer states cannot resume; parameter exports support inference
and fresh-optimizer training. Actual full8B optimizer restore remains untested.

## Next experiment

First measure the objective on fixed broader-endpoint weights: per-position
gold-prefix CE/accuracy and full-parameter gradient norms/alignment for native
text CE, latent supervision and causal auxiliary CE, separately on fitting,
development and short rehearsal probes. No optimizer update or fresh confirmation
case enters this diagnostic. This will distinguish a measured auxiliary-gradient
conflict/scale imbalance from a later-position error profile before committing
to another long training pair. Scalar loss magnitudes alone cannot do that.

If auxiliary gradients strongly conflict with native CE, compare a lower positive
auxiliary weight against the unchanged objective, preserving the hierarchy and
all sixteen targets. Otherwise, if later-position errors dominate, compare
uniform token CE with modest later-position weighting while holding label mass
and EOS weight fixed. If neither pattern appears, reassess exposure/conditioning
before selecting a training change. These are prospective hypotheses, not
demonstrated fixes; each quality pilot needs fixed endpoints, matched work,
retention checks and newly sealed confirmation groups.

Gradient diagnostics are motivated by measured gradient scale/interference
research ([GradNorm](https://arxiv.org/abs/1711.02257),
[PCGrad](https://arxiv.org/abs/2001.06782)); their published results do not establish
a fix for this hierarchy. The current clean-prefix/hidden-future block training
already follows the alignment principle studied in
[Blockwise SFT](https://arxiv.org/abs/2508.19529).
