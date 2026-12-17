# Conditional work after the position-loss study

This is a researched decision aid, not a selected or launched experiment. The
fixed native comparison is −9/512 for later-slot versus uniform, with tied
fresh-short totals. Common-initial causal performance is511/512 long versus
native460/512. Candidate causal controls, new oracles, the registered comparison
and all four structured suites must finish. Keep the current study immutable.
Measured details are in the [progress report](block8_position_weight_confirmation_progress_2026-12-12.md).

The preceding experiments already test reduced latent weight, smaller commitment,
block curriculum, greater unique-problem coverage and one lagged on-policy-KL
recipe. Lower latent weight supplies no practical improvement; coverage supplies
a smaller positive effect; the old on-policy recipe harms stopping/repetition.
Actual fitting views already contain middle blocks. Another unchanged KL run,
missing-middle fix or generic increase in late-slot weight would repeat an
unsupported explanation. See the [consolidated record](experiment_summary.md).

## What published work does and does not support

Multi-token prediction trains multiple future positions on a shared trunk. Its
reported inference acceleration uses self-speculative acceptance, and its paper
distinguishes training from scratch from adding prediction heads by finetuning.
This is relevant motivation for auxiliary supervision, not evidence that our
unverified eight-token commitments inherit that quality or speed. We retain
the existing Qwen causal baseline and do not substitute a custom baseline or
introduce an AR verifier. [Gloeckle et al., 2024](https://arxiv.org/html/2404.19737v1).

Block diffusion generates successive blocks while modeling each block through
a denoising process and allowing communication within that block. Its training
and sampling contracts differ from a prompt-only hierarchy with one backbone
traversal per block. It motivates examining coordination and the number of model
evaluations; it does not validate adding iterations, noisy reference tokens or
KV caching to our unchanged experiment. [Arriola et al., 2025](https://arxiv.org/html/2503.09573v1).

Non-autoregressive translation research tests sequence-level rewards and
differentiable n-gram objectives rather than relying only on token-wise CE.
Those results concern translation, so applying a joint-output objective here is
an untested hypothesis. Sorting has a canonical answer; multiple valid target
sentences cannot simply be declared the cause of our sorting failures.
[Shao et al., 2021](https://aclanthology.org/2021.cl-4.29/).

## Choose from the completed measurements

| Observed outcome | Informative next eight-token test | What it distinguishes |
| --- | --- | --- |
| Causal strong; correct-prefix native errors persist; late-slot weighting fails | One training-only whole-block consistency contrast against the unchanged token-CE control, with exact supervision/constraints defined before launch | Whether coordination-sensitive supervision improves unseen complete answers beyond rearranging marginal token weights |
| Correct-prefix predictions strong; generation loses quality after history changes | A small supervised prefix-recovery contrast on valid, solver-consistent prefixes, distinct from the old lagged KL method | History robustness versus prediction within the current block; never claim an immutable wrong prefix can be repaired by its suffix |
| Native and causal quality both regress | A preservation/rehearsal-mixture contrast before adding model complexity | Shared backbone damage versus native-specific failure |
| Sudoku/graph/maze/ConceptARC are low for both native and original-Qwen/causal controls | Audit format controls, context/EOS admission and validators; then matched task training with language rehearsal if needed | Task/format learnability versus a claimed architectural advantage; shared floor scores cannot discriminate architectures |
| Causal structured results strong; native results weak | Correct-prefix and first-invalid-constraint diagnostics at8, followed by one targeted training contrast | Missing local coordination versus loss of usable plan state across committed blocks |
| A practical gain survives retention and independent confirmation | Replicate the matched effect, then apply the existing fresh8/fresh16 gate | A reproducible recipe versus a cohort-specific improvement |

A whole-block consistency pilot must specify its estimator, normalization,
variance diagnostics and exact-match endpoint before training. A bag-of-tokens
reward alone does not enforce sorted order; a differentiable surrogate alone
does not establish functional code correctness or Sudoku validity. Trusted
validators supply labels/rewards outside the forward API, with generated code
restricted to the existing isolated evaluator. No host execution or inference
repair is introduced. Existing frozen teacher/codec targets remain explicit;
any changed target construction is a separate declared intervention.

For structured task training, preserve whole Sudoku instances, graph/maze roots
and all ConceptARC queries/demonstrations of a task across splits. Teach formats
and simpler cases in training without substituting them for the required frozen
evaluation. Do not assume arbitrary ARC geometry/color augmentation preserves
its rule. Compare matched starting backbones/data/exposure, retain both language
and structured metrics, and report decoding work alongside correctness. A trained
hierarchy ablation would be a later contribution test, not a conclusion drawn
from the present causal/native comparison.

No counts, source, model, data split or inference policy of the running study
change for this note. Any selected implementation still needs a prospective
protocol, finite work/storage/retry budgets, full pytest/Ruff and relevant real
tensor/recovery gates before launch. Weak structured scores must be investigated
and improvement tests run at8 before scaling. The fresh16 model starts from the
pinned base Qwen with a fresh8 control under the [scaling plan](block_size_scaling_plan_2026-12-11.md).
