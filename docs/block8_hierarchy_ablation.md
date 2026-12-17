# Frozen-checkpoint hierarchy contribution experiment

This implements the first follow-up to the Block8 inference diagnostic: determine
whether the small later hierarchy contributions change predictions. It performs
inference only, using the saved step-20,000 checkpoint, with 48 development cases
balanced across reference length and component sources. Selection uses the same
seed and candidate pool as the previous diagnostic, retaining its twelve cases.
No examples are used for optimizer updates or checkpoint selection.

## Predeclared conditions

| Condition | Zero-based updates | Backbone addition | Compact-state addition |
| --- | --- | --- | --- |
| Intact | All | Preserved | Preserved |
| Late bridges off | 16–31 | Discarded | Preserved |
| Late compact additions off | 16–31 | Preserved | Discarded |
| Early bridges off | 0–15 | Discarded | Preserved |

Forward hooks discard additions after both the refinement network and its output
projection have computed them. They return the unmodified input tensors, avoiding
floating-point subtraction to undo an addition. Every condition still executes
all 32 updates, keeps all position/resolution geometry, and uses one native
backbone traversal per generated block. The early intervention is a comparison
condition to assess sensitivity to larger, earlier contributions; it is not
assumed in advance to produce any particular outcome. Hooks are removed even
when a forward fails. They operate only during inference. Parameters are not
edited, and their object identities, storage pointers and version counters are
checked during the experiment.

The initial design included a condition discarding both late additions. That
condition was redundant for output logits with discarding all late backbone
additions: compact state has no separate output readout after the last refinement.
After this design issue was identified, the first attempt was interrupted with
16 completed cases. Its plan, raw records, receipt, work ledger, design review
and executor snapshot remain preserved under
`runs/inference_diagnostics/20261130-late-hierarchy-ablation`. The corrected v2
plan explicitly references that plan and lives in a separate directory. It
retains all late backbone additions in the compact-only condition so altered
compact state can influence subsequent, active refinements. Unit tests verify
that this condition can change predictions independently.

For each case, compare all conditions at the identical correct-prefix offsets
0, 8, 32, 120 when available, plus the terminal reference block. Each prefix's
causal text cache is shared read-only across conditions. Report per-position CE,
accuracy and EOS probabilities, KL(intact || intervention), logit errors, argmax
changes, and all physical update indices/resolutions. The primary summary is the
paired change in each parent's token-weighted reference CE, with an exploratory
95% bootstrap interval resampling the 48 parents 2,000 times. Multiple block views
are not treated as independent examples. Positive CE change means worse
reference prediction.

Also generate independently under each condition from the same prompt with the
deployment special-token suppression and genuine EOS rule, capped at 128 tokens.
Save the texts and token IDs, identical outputs, repetition, genuine stopping,
output caps and executed updates. These are diagnostic metrics; neither lower
repetition nor more EOS establishes task correctness. Long correct answers are
censored by the cap. Suppression may put the model out of distribution, and its
effect does not establish what retraining would do. No inference repair is used.

## Execution and recovery

The immutable plan references the preceding diagnostic plan, sealed settings,
dataset and selected export. The run uses local assets only. Each attempt has
10,000 charged model calls, 20 million visible input positions, 200,000 answer
and canvas positions, 128 MB retained output and two hours. The aggregate phase
allows three attempts with three times these limits. A process-level timeout
bounds blocking calls as well. Failed attempts and work charges remain preserved;
a retry repeats the same planned measurements. A writer lock prevents concurrent
execution. Events are saved immediately and completed case/condition records
are fsynced; `status.json` is atomic. Progress prints case, condition, block and
charged model calls.

Create the plan with `scripts/ablate_block8_hierarchy.py --parent-plan PRIOR_PLAN
--output DIRECTORY`, then launch with `--output DIRECTORY --execute`. Inspect
progress with `--output DIRECTORY --status`. The saved output contains the exact
plan, resolved attempt configuration, event records, report, and receipt. Use the
asset-owning checkout as `NCM_REPO_ROOT` when running from another worktree.
Use `--supersedes EARLIER_PLAN` when documenting a revised design.

Tests check exact intact-forward equivalence, isolated bridge/compact effects,
all 32 physical network/projection computations, position lengths, frozen model
weights, a zero-gate null intervention, hook cleanup after failure, every EOS
position, parent bootstrap behavior, immutable inputs and persistent retry caps.
Historical producer identities retain strict registered executor transitions.

## Corrected GPU observations on 2026-11-30

The corrected v2 experiment completed successfully on the saved BF16 generator,
with 48 development examples from 48 distinct conversation groups, 219 reference
probes per condition and 192 independently generated case/condition pairs. It
charged 5,515 model calls over 577.09 seconds and retained approximately 4.6 MB.
All 32 updates executed and parameter identities, storage pointers and version
counters remained unchanged. All twelve intact anchor outputs exactly reproduced
the earlier diagnostic. Input manifests and the final report passed hash checks.
Elapsed observations support no speed comparison with earlier experiments.

| Condition | Mean parent reference CE | Paired CE change, exploratory 95% interval | Capped at 128 tokens | Runs of at least 32 identical tokens |
| --- | --- | --- | --- | --- |
| Intact | 2.759203 | — | 28/48 | 20/48 |
| Late bridges off | 2.760053 | +0.000849 [−0.000660, +0.002408] | 28/48 | 21/48 |
| Late compact additions off | 2.760695 | +0.001492 [+0.000299, +0.002801] | 31/48 | 22/48 |
| Early bridges off | 2.784967 | +0.025763 [+0.005588, +0.045661] | 28/48 | 16/48 |

Later backbone additions have very little average effect on this reference-loss
measure; the interval spans zero. Later compact additions have a small adverse
suppression effect. Neither intervention resolves generation degeneration. Early
backbone additions affect predictions more strongly: 198/1,752 canvas argmax
positions changed, compared with 31 and 19 for the late bridge and compact
conditions. Canvas comparisons include positions beyond EOS in partial blocks;
reference CE and accuracy use valid labels only.

Small conditional changes can still alter the generated trajectory: 24/48 late
bridge outputs and 25/48 late compact outputs were identical to intact, versus
7/48 for early bridge suppression. The early condition's lower identical-token
run count does not establish better answers; its reference loss worsened and
semantic correctness was not measured. All conditions predicted terminal EOS
at its true reference position in 37/48 probes.

These results motivate investigating how later hierarchy contributions are
learned, alongside within-block coordination and generated-prefix training.
They do not justify removing levels, forcing gates larger, or attributing the
quality failures to one cause. A suppression experiment measures the frozen
model's current dependence, while adaptation could change that dependence.

Exact values and immutable artifact references are in
the recorded observations (`docs/block8_hierarchy_ablation_observations_2026-11-30.json`, local artifact).
The corrected implementation passed all 22 focused regressions and the full
offline CPU suite with 619 passing tests and three optional CUDA skips. Ruff and
whitespace checks passed. Real GPU observations are separate from fixture tests.
