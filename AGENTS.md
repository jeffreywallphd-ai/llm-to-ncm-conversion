# Development and scientific integrity

Preserve GPL-3.0 and vendored third-party notices. Keep shared implementation in
`src/ncm_lab`; workflows compose it. Do not start model downloads, training,
benchmark sweeps, remote provisioning, or submissions during planning/install.
Every executable run needs finite per-run and aggregate phase work/storage budgets.
Wall limits stay enabled by default. The real pilot explicitly disables run/phase
clock enforcement while retaining elapsed observations and every non-time cap.
The full Block8 launchers use four-hour inactivity checks by default with elapsed
observations and finite non-time budgets.

Keep reference tokens, true answer lengths/masks, teacher states and target codes
outside the generator's prompt-only forward API. Keep whole conversation trees
together across splits. Never execute generated Python on the host. Fixtures are
software tests and cannot support research or business claims.

Run `python -m pytest` and `ruff check .` after scientific changes. Test actual tensor
lengths, all hierarchy updates, attention/position geometry, label alignment,
full-backbone gradients, frozen teacher/codec targets, EOS and sharded recovery.
Preserve failed runs and immutable
resolved configurations. Do not edit outcomes to make a hypothesis work.

Main implements a proposed native embedded hierarchy, with one original-backbone
traversal per answer canvas and no drafter or AR correction. The old drafter is
preserved on archive/hierarchical-drafter. GPU compatibility, full-8B optimizer and
recovery feasibility, quality, and speed require separate measured evidence. Do not
infer novelty or semantic concepts from names, pooling, or masks. Record deviations
in docs/decision_log.md, blockers in implementation status, and actual contributions.

User-directed scaling sequence (2026-12-11): resolve the within-block8 weakness;
if Sudoku, graph search, maze planning or ConceptARC scores are low, investigate
and test improvements at8 before progressing to16. Then establish fresh training
from the pinned base Qwen for16, with a fresh8 control, and continue measured
block-size scaling through16,32,64,128,256 and512 when feasible under declared
quality/resource budgets (user extension2026-12-15). Do not advance a width merely
because it runs; retain within-block, language/code/retention and all four suites.
Do not substitute warm-started8 weights or an unvalidated width relabeling for
fresh16. Preserve the four suites and language/retention throughout. Record the
actual transition evidence and limits in docs/block_size_scaling_plan_2026-12-11.md.

# Standard measurements for subsequent experiments

After the already frozen latent-weight study, every new model experiment must
include Sudoku, graph search, maze planning and ConceptARC measurements alongside
the relevant language, code and retention checks. Select the main intervention
from accumulated experimental evidence; these suites do not require an
exclusively puzzle-focused experiment or task-specific training. Follow
`docs/research_evaluation_standard.md` and
`configs/evaluation/research_evaluation_standard_v1.json`. Bind baseline/candidate
checkpoints and actual decoding/resource policies. Carry forward a prior result
only for the identical checkpoint, data and inference contract, explicitly labeled
as reused. Repeated benchmark panels are tracking evidence, not fresh confirmation;
reserve independent confirmation for stronger final claims. Do not modify the
active study or silently omit an unmeasured required suite.

Before selecting each next scientific experiment, close and analyze the current
experiment and the relevant prior results, including negative evidence. Record
the remaining uncertainty, plausible competing explanations, candidate tests and
why the selected test gives useful information about model quality or mechanism.
Freeze its hypothesis, main intervention, matched controls, fixed endpoints,
metrics, outcome-dependent next actions and finite resource budgets before launch.
Do not repeat an unchanged failed intervention or mechanically increase training
or block size without an evidence-based reason. Diagnose formatting/admission,
implementation and resource failures separately from model capability.
Prioritize the largest credible advance in model capability or research
understanding under the available budget. Compare broader high-upside directions
with narrow tuning before selecting. If choosing a small optimization, explain
which important uncertainty it resolves or larger improvement it unlocks.
Reassess the broader strategy when marginal studies return little information;
do not stay in a convenient local tuning loop. Smaller gains become reasonable
as evidence shows the model is maturing, rather than being the default ambition.
Call these scientific choices Experimental Decision Records (EDRs), using
`docs/experimental_decision_records/README.md` and its template. Link each closed
EDR to `docs/training_recipe_ledger.md`, maintaining evidence-based working notes
and eventually a versioned, validated, efficiently reproducible training recipe
at every block scale. Separate tested components and warm starts from validated
fresh recipes; preserve rejected changes and open questions. Final replication
must not require rerunning the exploratory branches that discovered the recipe.

# Experiment review and handoff

After closing each experiment and verifying its required measurements, dispatch
a results-evaluation agent using `gpt-6.3-astra` with `xhigh` reasoning. Give it
the frozen plan, audits, actual resource use, prior results and matched controls.
Have it assess effects, uncertainty, failure modes and comparability.

After that review, dispatch a separate `gpt-6.3-astra` agent with `xhigh`
reasoning to plan the next experiment. Give it the review and cumulative
evidence. Ask it to compare high-information interventions and specify the
recommended experiment, controls, outcomes and finite feasibility gates.

The lead agent owns the Experimental Decision Record, implementation, testing,
launch, monitoring and recovery. Keep observers and the live experiment running
while the review and planning agents work. Use bounded read-only evidence access
for both handoffs. Record the two reviews and the actual decision in the EDR.

# Base Qwen reporting

Include the pinned original Qwen causal profile in new evaluation plans and in
every interim status update and final outcome table. Start with
`docs/base_qwen_baseline.md` and `configs/evaluation/base_qwen_control_v1.json`.
Carry forward closed results on identical evaluation contracts and label them
reused. Measure the base control once for each new contract. Label unmatched
or still-pending controls explicitly. Keep frozen studies and inputs intact.

Plan publication comparisons against independently fine-tuned causal Qwen and
a matched retrained Block8 hierarchy ablation. See
`docs/block8_publication_comparison.md` for the data, attribution, retention
and confirmation design. Use these arms at the relevant decision gates and
reuse compatible closed controls.

# GPU memory safety and recovery

For full GPU experiments on this shared-memory DGX Spark, require an independent
memory guardian before launch. Stop only the bound experiment service after two
one-second samples below12GiB host MemAvailable, or immediately below8GiB. Warn
internally below16GiB; progress reporting remains step/case based. Do not count
swap or reclaimable cache as additional RAM. Bind the worker's lifetime to its
guardian so loss of the guardian stops the worker. Use verified owned cgroups and
PID handles, never broad process-name kills.

Declare and enforce both a CUDA allocator ceiling and a process/cgroup limit;
cgroup accounting alone does not cover all unified GPU memory. The initial
recovery policy is56GiB CUDA allocator memory and40GiB CPU/cgroup memory, with
worker swap disabled. Validate allocator support, bounded termination and the
actual failing geometry before a full retry. Any threshold or ceiling change
needs a prospective resource policy and measured justification.
The user explicitly permits lowering the12GiB/8GiB reserves if measured demand
shows they are too conservative; validate the reduced reserves with a bounded
safety test and record a new resource policy rather than changing active policy
records. No further permission is needed for that already authorized adjustment.
Apply the CUDA ceiling in every GPU-owning process; the Python setter does not
propagate to child processes. A resumed controller may skip already closed work
only after verifying its publications; never let an unprotected child retrain.

On a memory stop, retain the immutable configuration, committed cases/checkpoints,
all charged work and a diagnostic receipt. Distinguish active tensor demand from
reserved allocator memory and host pressure. Diagnose and test a repair before
resuming; never blindly restart or reset retry budgets. Keep the original frozen
scientific executor available when operational tooling changes. Bind the actual
resource-policy overlay to the affected attempts, and do not pool performance
measurements collected under different memory policies. Preserve finite repair,
validation, guard-observation and storage budgets as well as the four-hour
durable-progress inactivity checks. A memory failure does not establish a model
quality or architectural limit.

Before a guarded experiment runs isolated code scoring, exercise a trusted
functional fixture in the actual worker service profile. Verify its private
network, filesystem and process namespaces with a bounded probe. A sandbox
startup failure is an infrastructure failure. Preserve scored cases and
charged work, validate the repaired worker profile, and resume the same
evaluation contract within its registered allowances.
