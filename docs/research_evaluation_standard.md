# Standing evaluation standard for subsequent experiments

The user requires Sudoku, graph search, maze planning and ConceptARC in the next
and subsequent model experiments. These are additional measurements alongside
the language, code and retention checks relevant to each study. Choose each
experiment's main intervention from the current result and the cumulative
evidence; a new experiment need not focus on puzzles or optimize those scores
exclusively. Their measured outcomes should inform later choices when relevant.

The current frozen latent-weight0.1-versus0.01 study remains unchanged. Finish its
fixed endpoints, registered confirmations and diagnostics. Then choose the next
viable intervention from those results and include the four-suite measurements
in that study's protocol/report. An initial frozen-checkpoint comparison may
establish baseline capability and interface feasibility, but does not replace
the evidence-driven research objective or make every follow-up evaluation-only.

The separate implemented workflow is documented in
`docs/block8_structured_evaluation_workflow.md`. The machine-readable standing
requirement is `configs/evaluation/research_evaluation_standard_v1.json`.

## Selection and measurement contract

- State the scientific question, prior evidence and main changed factor before
  selecting the next training/inference intervention. Keep suitable matched
  controls and finite per-attempt/enclosing work, storage and retry budgets.
- Include all four structured suites and the relevant existing language/code/
  retention guards in the measurement matrix. Bind fixed, completed model
  publications, exact data and actual prompt/decoding/precision/context policies.
  The established original Qwen AR control and adapted native/causal controls
  remain useful; a hierarchy-causality claim needs its own matched mechanism
  control. None of these comparisons establishes broad LLM equivalence by itself.
- The first new comparison should include the original model and appropriate
  completed experimental checkpoints, plus any new outcome-selected candidates.
  Labels must distinguish project-task-adapted models from checkpoints without
  recorded training on these puzzles; unknown pretraining remains unknown.
- Use whole valid Sudoku boards, correct graph answers, legal goal-reaching maze
  paths with optimality separately, and complete three-query ConceptARC task
  success, including genuine EOS. Preserve root-level paired statistics, error
  categories, concept/difficulty/transfer coverage and actual resource use.
- Before real execution, complete full repository pytest/Ruff and tensor-adapter
  checks, actual tokenizer/context/cost admission and a frozen executable plan.
  Report whole-root exclusions and unsupported geometry explicitly. Data/scorers
  can serve larger blocks; the present adapter supports physical8/all32 only.
  Do not pretend an8-trained checkpoint is a validated larger-block model.
- A required suite without valid admitted cases or completed measurements is
  pending, not an implicit pass or omission. Resolve that protocol/admission
  issue before the final cross-metric experimental decision. Software fixtures
  and static reference checks cannot stand in for model outcomes.

## Base Qwen control in plans and reports

Include original pinned Qwen3-8B causal as a control alongside experimental
checkpoints and adapted causal controls. The [baseline register](base_qwen_baseline.md)
gives its completed puzzle results, relevant historical language and code evidence,
and a machine-readable record. Show the base row in interim status updates and
final outcome tables. Reuse an exact closed control contract where available.
If a panel or inference contract changes, complete the matching base evaluation
once and carry those results forward.

Use the [publication comparison design](block8_publication_comparison.md)
when an experiment will support an architecture claim. It matches puzzle
training and general rehearsal with a separately fine-tuned causal Qwen arm
and includes a retrained eight-token hierarchy ablation.

## Iteration, reuse and confirmation

Use repeated fixed panels for tracking across experiments. Label them as reused
benchmark/development evidence after inspection; they are no longer an untouched
confirmation set for later decisions. Preserve existing immutable split labels
and artifacts while documenting their role in each new report. Do not tune a
recipe, checkpoint or serialization on a panel and subsequently call it fresh.

New candidate checkpoints need actual measurements. Existing measurements may
be carried into a new comparison only when checkpoint fingerprint, dataset,
tokenization, inference policy, context/horizon and scoring contract all match;
cite their closed provenance and do not count reuse as new model execution.
This avoids repeated expensive baseline calls while retaining the full matrix.

For stronger final claims, freeze independent confirmation before seeing the
candidate results: new procedural roots and appropriate separate task/generator
families where feasible. Public ConceptARC is a fixed benchmark with unknown
pretraining exposure and a finite task pool, so repeated scores alone cannot
prove fresh concept generalization. Report those limits and use independent
transfer tasks when needed. Case/root intervals do not replace matched training-
seed replication.

The four new suites should influence subsequent experiments when they reveal a
useful gain, regression, floor, ceiling or interface issue. A floor in models
without recorded puzzle adaptation is not alone an architecture verdict. Choose
whether task adaptation, loss balance, preservation, block size, global planning
or another controlled change is next from the measured evidence, keeping the
hierarchy unless a reviewed experiment justifies a change.
