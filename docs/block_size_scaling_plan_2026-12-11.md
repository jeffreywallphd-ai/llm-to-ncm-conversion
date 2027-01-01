# User-directed sequence: repair8, establish fresh training, then scale

On 2026-12-24 the audited goal-state study failed its execution and
protection gates. The accepted successor tests reversible spatial input
at physical8 through crossed checkpoint/input controls, all four suites
and language retention. Software validation passed and the guarded
workflow is building frozen targets. Fresh8 and
fresh16 remain dependent on the measured execution and recipe evidence.
[EDR-0008](experimental_decision_records/EDR-0008-block8-spatial-input.md).

The user explicitly requests this sequence on2026-12-11. It extends the standing
experimental program; it does not change the completed latent-weight study or
authorize silently relabeling an8-trained checkpoint as a16-token model.

Updated2026-12-15: the user extends measured scaling toward512-token blocks if
feasible and explicitly prioritizes thoughtful outcome-based experiment selection.
The sequence is8→16→32→64→128→256→512, with evidence gates at each transition.
This is a research target, not evidence that any larger width is implemented or
feasible. The active frozen study and its measurement contracts stay unchanged.

1. Resolve the native eight-token within-block prediction weakness using the
   accumulated evidence. The position-loss study tests normalized later-slot
   native CE versus uniform CE, preserving the hierarchy, EOS weight, teacher/
   codec targets, exposure, optimizer setup and fixed endpoints. Its closed core
   does not support the registered practical gain; the mandatory structured
   comparison remains incomplete. Select a successor after that closes, rather
   than repeating the same weighting change. Test alternative
   joint-block consistency/communication or data-diversity hypotheses if the
   measured outcomes warrant them. Increasing update count alone is not evidence
   that the mechanism is understood.
2. Include Sudoku, graph search, maze planning and ConceptARC alongside language/
   retention in the next and future experiments. **If these scores are low,
   investigate and test improvements while the physical block remains8 before
   proceeding to16.** Separate formatting/EOS/context admission from task
   correctness, and compare original Qwen, same-weights causal decoding and
   appropriately matched task-adapted controls. The current checkpoints have not
   been project-trained on the four new task families.
3. Once the8-token investigations establish a viable recipe, build and train a
   **fresh16-token hierarchical model from the pinned base Qwen backbone**.
   Inheriting the successful recipe does not mean initializing from an earlier
   trained hierarchical export. A fresh8-token control from the same base is
   needed to check that the recipe transfers to fresh training and to separate
   a block-size effect from warm-start history.
4. Continue measured block-size increases through16→32→64→128→256→512 while quality
   and resource evidence supports advancing. Stop earlier if quality or
   resource limits make further increases infeasible under an explicit recipe,
   hardware and finite work/storage allowance. Diagnose implementation bugs and
   accidental budget/admission problems before declaring a scientific limit.
   A failed run does not prove universal architectural infeasibility.

## Experimental Decision Record before every successor

Use the [EDR convention and template](experimental_decision_records/README.md) and update the
[training-recipe ledger](training_recipe_ledger.md) from each closed outcome.
Take time to review the completed experiment and cumulative evidence before
choosing the next intervention. Record what was learned, what remains uncertain,
which competing explanations still fit, and which feasible test best separates
them. Include negative results; explain why a repeat, longer run or larger block
would add information instead of assuming it will help.

Each EDR must prioritize the **largest credible leap in model
capability or research understanding**, rather than defaulting to fine tuning a
convenient parameter. Compare broader high-upside opportunities with incremental
options. Relevant possibilities include data/exposure, supervision and latent
targets, block-level learning, and hierarchy communication; select among them
from the measured bottleneck, not from a fixed list or a preference for large
code changes. Explain both the potential improvement and what a negative result
would teach. A small decisive diagnostic can unlock a large opportunity.

Include a compact candidate comparison: the question each test answers, its
plausible capability gain, the information from different outcomes, its resource
cost, and the reason for selecting or deferring it. A narrow optimization needs
an explicit link to an important uncertainty or a larger improvement. Repeated
null or low-information tuning results trigger a broader strategic review.
Expected gains can shrink as the model matures; justify that maturity from the
evidence rather than treating small improvements as the initial ambition.

Before launch, write the hypothesis, main changed factor, appropriate matched
controls, fixed endpoints, full measurement matrix, finite work/storage/retry
budgets and the next actions under different outcomes. Keep whole-root splits
and independent confirmation limits explicit. A small feasibility or overfit
diagnostic may precede a quality pilot when it resolves a demonstrated uncertainty.
Software success, task formatting and a weak control are not sufficient model
quality evidence.

At every width, retain within-block position/gold-prefix and free-generation
measurements alongside language, code, retention, Sudoku, graph search, maze
planning and ConceptARC. Select the main experiment from the evidence; no suite
has to become the sole training objective. A larger physical canvas is not by
itself a successful transition. Define viable quality and resource criteria from
the accumulated8-token evidence before the first16-token launch.

## Responding to low structured scores at8

Use the frozen suite's whole-solution/path/task scores and error strata, rather
than treating token accuracy or a valid output format as problem solving.

- If copying/format/EOS controls fail, repair the data/serialization/stopping
  contract and test it before drawing a reasoning conclusion.
- If both native and original/adapted AR are at floor, test bounded matched
  training on the exported training-only roots, with relevant language rehearsal.
  Compare training fit against held-out root and difficulty/concept transfer.
  Do not attribute lack of task training to the hierarchy alone.
- If AR solves the tasks and native8 lags, localize first errors under gold
  prefixes and free generation. Use that result to choose block supervision,
  consistency or hierarchy-communication changes, one controlled factor at a time.
- For graph/maze/Sudoku, consider broader solver-verified training data and
  difficulty curricula. Solvers produce trusted references or diagnostic scores;
  they do not repair primary model answers at inference.
- For ConceptARC, audit the limited number of training task roots and context
  exclusions. Any augmentation must preserve the task's rule, keep complete task
  trees together and avoid held-out tasks/concepts. Do not assume arbitrary
  color/geometry transforms preserve every ConceptARC rule.
- Any proposed constraint losses, auxiliary reasoning supervision or new latent
  targets need a separate finite protocol and matched controls. References,
  masks, gold lengths and targets remain outside the prompt-only model API.

These are conditional experiment choices, not claims of implemented improvements.
Retain negative results and report if a bounded intervention cannot improve a
suite; do not silently omit the suite or move to16 without assessing the low8
scores. The transition should cite the actual8-token findings and their limits;
it does not require unsupported claims of perfect performance on every task.

## Fresh16 and subsequent scaling evidence

Keep the one-pass native hierarchical design. Implement and test actual canvas,
attention/position geometry, token-label alignment, EOS handling and all intended
hierarchy updates for each width. Hold hierarchy depth/latent width constant when
appropriate for a clean size comparison; explicitly document any change. The
current structured runtime validates physical8/all32 and is not a validated16
adapter.

Rebuild width-dependent data views and teacher/codec target alignment from the
base-model recipe; validate whether codec components transfer before claiming
reuse. Freeze grouped training/development/test roots and report both supervision
exposure and compute. Use original Qwen AR and the fresh8 control, measure free
complete answers and all four structured suites, and measure actual throughput,
memory/storage, optimizer feasibility and save/restore/continuation separately.

Predeclare the work/retention and resource criteria for each successor before
launch. Full launchers retain four-hour durable-progress inactivity checks and
finite non-time caps. Do not mistake extra traversals/repair, public benchmark
exposure, inference-only gate removal or task-specific adaptation for isolated
evidence that hierarchical concepts are superior.

The structured comparison, serialization assay and matched copy study have
completed at Block8. Joint native8 copied 23/28 easy controls and missed the
ordinary admission gate. Neither fitted checkpoint changed ordinary solve
outcomes relative to its matched uniform decoder. Correct prior blocks
still left early target errors and zero ordinary admission on Sudoku, maze
and ConceptARC. The evidence supports another Block8 experiment. Fresh16 and
its fresh8 control remain conditional on measured improvement and guarded
feasibility. [Copy-supervision comparison](experiment_summary.md#block8-matched-copy-supervision-results)
[Memory and recovery procedure](block8_memory_recovery_2026-12-15.md).

On 2026-12-21, the matched ordinary-solution study raised joint-native8
admission to 25/28 and complete solutions to 4/28. All complete solutions
were graph search. Both trained arms scored zero complete Sudoku, maze and
ConceptARC roots even on the training-root ordinary queries. The causal
decoder exhibited the same non-graph fit deficit. Native predictions with
correct prior blocks still made wrong cell assignments and illegal moves.
The evidence keeps the next experiment at Block8. Fresh16 and its fresh8
control remain gated on progress in solving and retention at Block8.
[Audited ordinary-solution comparison](block8_ordinary_supervision_results_2026-12-21.md).

The concentrated-fit comparison increased native Block8 Sudoku fit from
0/4 to 4/4 by repeating 99 Sudoku and maze blocks ten times each. Both native
and same-weight causal decoding scored 0/4 on the exposed maze roots.
Both passed matched retention and solved zero held-out Sudoku, maze or
ConceptARC roots. Block8 remains the experimental scale while constraint
solving and held-out transfer are open.
[Audited concentration comparison](block8_concentrated_fit_results_2026-12-21.md).

On 2026-12-22, two matched Block8 fits tested legal tokens per slot and
legal tuples across a block. The joint objective scored 21/64 on legal
first-eight maze moves against 22/64 slot-wise and 18/64 concentrated.
Neither fit solved an exposed or held-out maze. Both native profiles
regressed on sorting. The next investigation remains at physical8 and
commit8. Fresh8 and fresh16 remain conditional on executable native
transitions and retained complete-answer quality.
[Audited joint-legality comparison](block8_constraint_fit_results_2026-12-22.md).

On 2026-12-23, matched balanced and crossed maze-orientation fits scored
1/24 and 0/24 paired wall responses. Both passed matched language
retention and retained exposed Sudoku fitting, while complete maze and
non-graph development solving remained at zero. All registered primary
response, transfer and solve gates failed. The measured transition
weakness keeps the next intervention at physical8 and commit8. Select
that intervention after independent review of the accumulated results,
including the proposed hierarchical relational and intermediate-state
supervision candidate. Fresh8 and pinned-base fresh16 remain conditional
on measured quality and guarded feasibility.
[Audited orientation comparison](block8_maze_orientation_results_2026-12-23.md).

On 2026-12-24, both 1,500-update paired-goal fits completed with exact
full-size recovery and a passed raw audit. Each native arm solved the
same two of 128 short non-detour routes and scored 0/64 on joint exact
first-eight execution. The added state loss produced no new goal solve.
Both missed protected sorting and free Sudoku floors. The two fits
improved direction coverage but still failed away moves and adjacent
native coordination. These observations keep the next experiment at
physical8 and commit8. Fresh8, pinned-base fresh16 and later scales
remain conditional on demonstrated execution, generalization, retention
and guarded feasibility. [Audited goal-state comparison](block8_goal_state_results_2026-12-24.md).

On 2026-12-25, the spatial-input crossover completed its 1,500-update
fit and passed raw audit and independent results review. Matching
table input gives 128/128 legal openings and 99/128 correct first moves,
with 0/64 paired exact eights and 3/128 solves. Ordinary exposed pairs
score 0/32 J8. Remote response, later branching and protected sorting,
Sudoku and ConceptARC criteria remain unmet. A label-only ceiling also
finds zero paired goals with every odd-position choice correct when
duplicate slots are ignored. The next accepted experiment should address
operation acquisition, state-dependent branching or task-general block
interaction at physical8 and commit8. Fresh8, pinned-base fresh16 and
larger scales remain conditional on measured execution, transfer,
retained capability and guarded feasibility.
[Audited spatial-input comparison](block8_spatial_input_results_2026-12-25.md).

## Learned-relation transition evidence on 2026-12-26

EDR-0009 completed 1,500 updates, 2,974 fresh outcomes and 790 internal
canvases, followed by raw audit and independent AI results review. Native
held-out paired exact eight is 0/64, ordinary fit 1/32 and through 5/32.
Development completion is 0/8 Sudoku, 4/8 graph, 0/8 maze and 0/4 ConceptARC.
The registered acquisition and promotion gates fail. The experiment stays
at physical8/commit8 while separate planning selects a broader informative
intervention. A continuous graph ordering signal warrants independent
initialization, task-family and causal-use controls.

The fresh8/fresh16 transition requires the recorded quality and guarded
feasibility evidence. Each future scale needs its own measured geometry,
training, recovery, retention and structured-task results.
[Audited learned-relation results](block8_learned_relations_results_2026-12-26.md).

## Earlier-slot access comparison at Block8

EDR-0010 accepts the separate successor proposal for a matched local/prefix
comparison at physical8 and commit8. Both 768-update arms retain all 32
hierarchy refinements and receive identical broader sequence practice.
Sorting, move copying, causal controls, source interventions and all four
structured suites will test coordination and transfer. Fresh8, fresh16
and wider models remain conditional on the measured transition gates.
The new branch and data recipe are provisional pending full-size
feasibility, audited quality and retained capability.
[EDR-0010](experimental_decision_records/EDR-0010-block8-prefix-scan.md).

## 2026-12-26 — EDR-0010 sequence practice and prefix access

Two matched 768-update continuations retain all 36 original blocks,
32 hierarchy updates and 16 codec losses. Both transfer to complete
sorting and movement copying. D reaches 71/128 new held-out pairs and
S 78/128. S misses the registered primary, late-slot and source-use gates.
Its same-weight causal mode reaches 123/128 pairs. The native gap remains.

Full Sudoku, maze and ConceptARC development solves remain zero, and true
maze-opening decisions decline against P. The shared package remains
provisional. Keep physical8/commit8 while the separate successor planner
uses this evidence and the accumulated record to select a consequential
architectural or training test. Fresh8 and fresh16 still require pinned-base
initialization and separately measured feasibility and quality.
[Measured results](block8_prefix_scan_results_2026-12-26.md).

## 2026-12-27 — EDR-0011 qualifies a matched Block8 geometry comparison

The separately planned successor retains physical8/commit8 and every
hierarchy update. T and E separate the final hidden pair after original
block 8, with matched key corrections and 232 answer-row layer inputs.
Their rotary positions differ in blocks 9–23. Both use the original
251 selected tensors, the same P initialization, 2,199 frozen targets
and 768 updates. Software qualification passed. Actual full-size BF16
control calibration reached 93/95 supported greedy agreement with P,
0.0048 nat native-CE difference and gradient cosines above 0.998.

The two full-size sharded continuation proofs precede both fits. The
complete outcome matrix includes the four solver suites, language/code
retention, sequence copying and ordering, genuine choices and all-canvas
ordered-child interventions. Quality and transition evidence are pending.
Fresh8 and fresh16 training require their own pinned-base initialization,
codecs, data, physical geometry, recovery and quality measurements. The
scaling sequence continues from the accumulated Block8 evidence.
[Experimental Decision Record](experimental_decision_records/EDR-0011-block8-early-position-separation.md).

## 2026-12-27 — EDR-0011 closes without Block8 promotion

The matched tied/early comparison completed both fixed 768-update fits,
all 7,164 ordinary passes, all 15,360 diagnostic canvases and independent
raw/AI review. Both native fits solve 10/32 independent movement families
and 70/128 pooled families. The early component's primary, localization,
folded numerical, breadth and solver-protection criteria fail. The
registered frozen-geometry precaution is triggered. Language and code
guards pass. Both new profiles score 0/8 Sudoku, 4/8 graph, 0/8 maze
and 0/4 ConceptARC, with genuine opening recovery still incomplete.

Continue evidence-led physical8/commit8 investigation. The separate
Astra successor planner selects the next experiment from the accumulated
results. A measured dependence on ordered states supplies a mechanism
observation. Transition still requires the declared fresh8 control and
fresh16 training from pinned base Qwen, their actual hierarchy geometry,
recovery/resource feasibility and complete quality evidence.
[Audited results](block8_early_separation_results_2026-12-27.md).

## 2026-12-28 — EDR-0012 investigates operation learning at Block8

The separate results evaluator and successor planner selected matched
direct and shorter-goal practice with an independently trained causal
arm. All three fixed 1,280-update continuations use P initialization.
The original eight-token hierarchy geometry stays active. Software and
data qualification, both goal-context target stages, zero-update parity
and three exact full-size continuation proofs pass. F completed its
1,280-update endpoint, H is training and A is queued under the guardian.

Opening branch choices, within-block eights, full routes, nearer-goal
acquisition and nuisance edits distinguish the outcomes. All four
solver suites, language/code/retention and original Qwen comparisons
remain required. New quality and transition evidence are pending.
[Experimental decision](experimental_decision_records/EDR-0012-block8-short-goal-curriculum.md).

## 2026-12-29 — EDR-0012 retains Block8 investigation

All three 1,280-update continuations and the full independent raw and
Astra review closed. H has 0/64 distant J2 families against F's four.
Nearby prefix gains have zero same-horizon distant transfer among
H's 27 successful near families. Native independent-symbol sequence
scores remain 14/32 and 12/32, with persistent repeated-cell and late
errors. Independent causal A reaches 32/32.

F/H ordinary Sudoku, maze and ConceptARC solves remain zero, with
4/8 graph roots. The recipe, within-block improvement and solver
protection criteria fail. The separate Astra 6.3 xhigh planner selected a spatial state-use
assay addressing goal-directed operations and native emission. Physical8/commit8 stays active. Fresh8
and fresh16 remain conditional on their declared quality, geometry,
recovery and resource measurements.
[Audited results](block8_short_goal_results_2026-12-29.md).

## 2026-12-29 — EDR-0013 qualifies a state-use assay at Block8

The matched spatial-read and interpolation experiment retains physical8/commit8.
Its training-only state fit and fresh replay pass, with all 12,010 training
locations ranked correctly. The 32 full-size numerical qualification views
also pass. Both optimizer continuations pass. Held-out state acquisition, complete
within-block outputs and every required solver/retention panel follow
the fixed text fits. Original Qwen carries 1,642 exact-contract reuses.
Fresh8 and fresh16 remain governed by the declared transition gates.
[Experimental decision](experimental_decision_records/EDR-0013-block8-spatial-state-use.md).

## 2027-01-01 — EDR-0014 closes and EDR-0015 retains Block8

The complete slot-query experiment and independent raw and Astra reviews
closed. Late and early native models solve 92/128 and 88/128 complete sequence
pairs. Both reach 64/64 distant J8 and near optimal pairs. Placement and solver
protection criteria fail. Correct preceding blocks leave errors concentrated
in native slots seven and eight, while Sudoku, ConceptARC and raster-maze
solving remain weak. Original Qwen contributes 1,642 exact-contract reuses.

The separate successor planner selected contextual predictive-state supervision
against token-mean targets. Both planned 1,280-update fits start from G and
retain the late-query hierarchy at physical8/commit8. Implementation and all
software, teacher, parity, storage and recovery gates precede fitting. All four
solver suites and language/code/retention stay required. Fresh8 and fresh16
from pinned base Qwen remain conditional on the declared transition evidence.
[Audited results](block8_slot_query_results_2027-01-01.md),
[experimental decision](experimental_decision_records/EDR-0015-block8-predictive-state-transfer.md).
