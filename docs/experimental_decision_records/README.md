# Experimental Decision Records (EDRs)

Use EDRs for scientific experiment choices. Their purpose is to select the
largest credible advance in model capability or research understanding from
completed experiments and accumulated evidence. Compare broad opportunities
before defaulting to fine optimization. A small test is valuable when it resolves
an important uncertainty or unlocks a larger improvement. Repeated low-information
results require a broader reassessment; smaller gains are reasonable as evidence
shows the model is maturing.

Create `EDR-0001-short-title.md`, then increment the number. Use the
[EDR template](TEMPLATE.md). Statuses are Draft, Accepted, Running, Completed,
Rejected or Superseded. A draft is not a launch decision. Freeze an accepted
snapshot with the experiment's immutable planning artifacts before execution;
later dated outcomes in the repository record must preserve that snapshot.

Every EDR should:

1. Review the completed study and relevant earlier positive and negative results.
2. Compare plausible explanations and candidate experiments, including broader
   high-upside alternatives when considering narrow tuning.
3. Explain what success and failure would teach, expected capability benefit,
   resource cost and why the chosen test is the best next use of resources.
4. Bind the hypothesis, main intervention, controls, fixed endpoints, metrics,
   work/storage/retry budgets, memory policy and outcome-dependent next actions.
5. Link the measured result and the resulting update to the
   [training-recipe ledger](../training_recipe_ledger.md).

Keep native within-block/gold-prefix and complete free-generation checks,
language/code/retention, Sudoku, graph search, maze planning and ConceptARC in the
measurement plan. Include the [base Qwen causal row](../base_qwen_baseline.md)
in interim and final reporting and identify any reused evidence.
Separate software, resource and format failures from capability.
Use whole-root comparisons and distinguish case uncertainty from seed variation.
Respect reused-panel and independent-confirmation limits. A hierarchy-causality
claim requires a suitable mechanism control.

After a study closes, dispatch a results evaluator on Astra 6.3 with xhigh
reasoning. Then dispatch a separate planner on Astra 6.3 with xhigh reasoning
using the evaluation and prior results. Link both reviews in the successor
EDR. The lead agent verifies the evidence, finalizes the EDR, and implements,
tests, launches, monitors and recovers the experiment.

Keep the recipe delta explicit: proposed, adopted, retained, rejected or still
uncertain. Acceptance of an experiment does not establish its recipe change as
successful. Preserve failed configurations, negative results and immutable
registrations.

Legacy scientific choices remain indexed in the
[experiment summary](../experiment_summary.md) and
[historical decision log](../decision_log.md); their original names and artifacts
are retained. New scientific decisions use the EDR convention. No new successor
EDR is accepted while the current mandatory structured comparison is incomplete.
The [scaling plan](../block_size_scaling_plan_2026-12-11.md) governs the measured
8→16→32→64→128→256→512 sequence.

## Latest accepted experiment

[EDR-0015 — Context-specific predictive-state supervision](EDR-0015-block8-predictive-state-transfer.md)
was selected by the separate Astra 6.3 xhigh successor planner after the formal
R9 review. Two matched 1,280-step continuations from G compare contextual
teacher states with token-mean targets. Implementation and software, teacher,
numerical, storage and recovery qualification are in progress. All four puzzle
suites and language/code/retention remain required. The ordinary Qwen control
reuses 1,642 exact contracts, with 1,536 new forced-state windows planned.

## Latest completed experiment

[EDR-0014 — Early and late independent slot queries](EDR-0014-block8-slot-queries.md)
completed both fixed fits, all 32,680 fresh passes, independent audits and a
separate Astra 6.3 xhigh review. Late and early native models reach 92/128 and
88/128 complete sequence pairs. Both reach 64/64 distant and near pairs. The
primary, mechanism, breadth, directed and structured-protection criteria fail.
Physical8 remains active. [Measured results](../block8_slot_query_results_2027-01-01.md).

[EDR-0013 — Spatial state use at Block8](EDR-0013-block8-spatial-state-use.md)
completed both fixed fits and independent audit and review. G reached 60/64
distant J8 pairs. Directed conversion and structured retention vetoed promotion.
Preserve G as the initialization and serialization reference.
[Measured results](../block8_spatial_state_results_2026-12-31.md).

[EDR-0012 — Shorter-goal practice and causal training](EDR-0012-block8-short-goal-curriculum.md)
completed all three fixed 1,280-update fits, 16,570 fresh evaluations,
independent raw audit and separate Astra 6.3 xhigh review. The recipe
and within-block improvement criteria fail. All four structured suites,
language/retention and original Qwen results are recorded. The separate
Astra 6.3 xhigh planner selected a spatial state-use assay for
implementation from these outcomes and the prior history. [Measured results](../block8_short_goal_results_2026-12-29.md).

[EDR-0011 — Earlier separation of the final Block8 pair](EDR-0011-block8-early-position-separation.md)
completed its two-arm test, independent raw audit and separate Astra results review. The component criteria fail and physical8 remains active.
[Completed results](../block8_early_separation_results_2026-12-27.md).
