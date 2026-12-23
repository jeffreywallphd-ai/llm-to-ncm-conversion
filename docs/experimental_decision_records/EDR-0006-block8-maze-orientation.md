# EDR-0006 — Ground maze moves in the walls

- **Status** Closed after both fits and the audited fixed evaluation
- **Date** 2026-12-22 UTC
- **Scale** Eight physical and committed tokens
- **Predecessor** [Audited joint-legality comparison](../block8_constraint_fit_results_2026-12-22.md)

All three native profiles in the preceding comparison started east on all
eight development mazes. Three entrances permitted only south. The training
schedule started east 135 times and south 67 times, with all 40 focal starts
east. Slot-wise and joint legal-mass training yielded 22/64 and 21/64 legal
first-eight moves, compared with 18/64 for concentration. Both regressed on
sorting. The next test asks whether within-topology directional variation
teaches the model to respond to the maze state.

The separate Astra 6.3 xhigh results review and successor proposal have
SHA-256 `55b5ee19f865046cb28a7eb99cd44e1d63ffebadbd926d948b9791f537ccae29`
and `b92ac76162dc90e563a6ea1536bf8f728b9b70b1f353646efe0b35d63b0efb04`.
The paired edits use the principle of changing a small part of an input
while changing its correct answer. [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/).

## Intervention

Train two independent endpoints from uniform1000 with fresh optimizers,
251 selected tensors and the same deterministic runtime. Use the ordinary
native CE, latent weight 0.1 and causal anchor 0.1. Keep all 32 hierarchy
updates, eight-token commitment and the same prompt-only inference path.
Both runs use 1,000 updates of eight views from the concentrated schedule.
Preserve all non-maze draws, 54,069 answer positions and 2,289 EOS anchors.
The no-auxiliary concentration endpoint remains a historical reference.

Both new schedules contain 101 east and 101 south starts with the same
per-size quotas. In the balanced arm, each topology appears in one
orientation. In the crossed arm, exchange 80 scheduled starting views
between opposing roots with identical canonical eight-move prefixes.
Transpose both exchanged roots and retain each actual suffix, target and
prompt. Every root retains the same start count. All remaining views and
every supervised token at every update are matched. Forty topologies
appear in both orientations in the crossed schedule.

The [frozen assignment](../../configs/block8/maze_orientation_assignment_v1.json)
comes from the independent CPU search. Its full row-ID assignment digest is
`36357aa41224e74e09c04ec937c5655736185266c94ac6add7e9a00dffdf10cb`.
Both arms require 3,955,576 native positions and maximum native input
geometry 2,329. The absolute source-length change summed across exchanged
draws is at most 304, with at most 13 tokens on an individual draw.
Recount both schedules from actual tokens before fitting.

Keep the original 1,255 cached target rows under their exact corpus
certificates. The shared overlay has 48 transposed rows and uses fresh
frozen teacher and codec forward passes. Verify their full tensor lengths
and equal-length future-token invariance at four registered examples.
Bind the merged target index and original codec scales to both fits.

## Measurement and gates

Keep the 216-query legacy panel with Sudoku, graph, maze, ConceptARC,
language, sorting, code and genuine EOS. Reuse 4,104 exact legacy control
passes, including all 216 base Qwen passes. Measure 648 new legacy passes
per new endpoint. Add 12 transposed maze prompts and 24 two-wall-edit
pairs. The latter use six pairs per maze size and first divergence at move
one or five. Require connected perfect trees, equal path and tokenizer
prompt lengths, an unchanged prefix before the divergence, a forced
different direction and two independent route checks. Generate new pairs
before model work. Keep all D4 relatives in their assigned split.

Measure both native modes and same-weight causal on the new cases for
the two new endpoints and concentration. Run pinned base Qwen causal
once on the 60 new cases. All 1,896 new passes retain the original
greedy non-thinking and genuine-EOS policy. Keep legacy, exposed and
new held-out statistics distinct. [Research evaluation standard](../research_evaluation_standard.md).

The primary paired score requires both free answers to pass admission
and emit the two correct moves after the intervention. The crossed arm
must score at least 12/24, including 8/12 opening and 3/12 later pairs.
Require at least four net gains against each reference, positive net
gains versus balanced in both strata and two additional later pairs with
the entire prefix through the pivot executed. Report token responses
before admission and strict prefix execution separately.

Require at least 30/64 legal non-revisiting moves across the eight legacy
development mazes with all eight admitted and at least four roots
improved over concentration. Keep suite solve counts, language and
late-slot retention floors and the registered Sudoku fit and missing-digit
floors. Assess retention independently for both endpoints and modes.
Keep complete solve success separate. It requires a 12.5-point macro gain,
two additional non-graph solves, gains in two suites and graph
non-regression. Resample whole pairs or roots within the registered strata.

| Observation | Next decision |
| --- | --- |
| Crossed improves paired response and guarded transfer | Confirm with independent roots and matched seeds. |
| Both improve and the paired advantage is small | Carry the simpler balanced schedule provisionally. |
| Opens improve and later moves fail | Test verified transition state and goal distance supervision. |
| Gains concentrate on exposed families | Add topology and starting-state diversity at a matched work budget. |
| Neither arm learns the operation | Test a materially different spatial representation or intermediate-state objective. |
| Retention falls | Diagnose late-slot interference before promoting either schedule. |

The fit contrast changes which grid is shown and how often each exact
orientation is reused. Same-weight causal and reused base Qwen are
comparators. Architecture attribution requires a task-adapted causal
Qwen model, a retrained hierarchy control and independent confirmation.
Fresh Block8 and Block16 remain conditional on successful native Block8
quality and resource evidence.

## Execution

Allow two charged CPU preparation attempts with 1,800 seconds each.
Require 86 GB initially free, a 30 GB floor and at most 56 GB incremental
retention. Use an independent guardian, 56 GiB CUDA allocation cap,
36/40 GiB cgroup limits, zero worker swap, 16/12/8 GiB host memory
thresholds and a four-hour inactivity trigger.

Prove exact fresh-process continuation through the second and third
updates on the actual longest geometry and mixed views. Require
checkpoint steps 10, 250, 500, 750 and 1,000. Verify the deployable
export before retiring a successful optimizer payload. Preserve failed
attempts and all their charges. Use one active GPU service and at most one
diagnosed resume. Run full pytest, Ruff, focused tensor and recovery
checks and an independent evaluation recount. Code scoring stays in its
isolated sandbox.

Use the existing bounded validation runner. Its full test allowance is
10,800 seconds and 8 GiB retained per attempt. The immediately preceding
full test run took 5,068 seconds and retained 2.79 GB, so the proposal's
shorter validation allowance would have stopped that measured run.

The first CPU preparation attempt treated all tracking cases as legacy
puzzle encodings. Language cases use a separate encoding key. The
corrected overlap check reads every frozen variant. The retry carries the
first attempt's recorded work and storage under the original caps.

The second preparation attempt verified the schedule and held-out quotas
before its mixed recovery batch selected one view twice. Select its partial
terminal example from structured supervision so it is distinct from both
rehearsal views. Allow one final CPU preparation attempt with both failed
receipts charged to the original aggregate work and storage envelope. No
model work or data selection changed.

The first full validation process ran inside a command sandbox that
blocked its nested namespace checks. It was interrupted with the receipt
and reservation preserved. The same trusted isolation test passed in the
host test environment, where the full suite was restarted against the
identical source and preparation.

The host full suite detected that the new study modules changed the
historical resume source reconstruction. The corrected registration
excludes these separately owned study modules when reconstructing the
historical package and records the exact new successor digest. The
preparation certificates carry forward through a source-only rebind.

## Measured outcome

Both arms completed 1,000 updates. Their fresh-process CUDA gates reproduced
the second and third updates exactly at input length 2,329, with 251 active
tensors and a 28.23 GB allocation peak. Full pytest passed 1,105 tests with
seven optional skips and three fork warnings. Ruff and four actual-tensor
checks passed. The source-only preparation rebind preserved the schedules,
targets and cases. Failed attempts and charges remain recorded.

The independent raw audit passed on 1,896 new passes and 4,104 exact
reuses. Crossed native scored 0/24 wall-response pairs versus balanced
1/24 and concentrated 0/24. All three registered primary gates failed.
Crossed improved three legacy maze roots by one move overall, reaching
19/64 against the 30/64 floor and four-improved-root requirement.
Balanced scored 22/64. Both native checkpoints solved all four exposed
Sudoku roots and zero exposed maze roots. Development complete solves
remained four graph roots and zero Sudoku, maze and ConceptARC roots.

Both endpoints passed matched language retention. Balanced nevertheless
scored 113/328 free Sudoku digits against the primary crossed guard's
118-digit floor. Crossed scored 125/328 and passed its protection guard.
Native sorting reached 13/32 and 14/32, compared with reused base Qwen
31/32. Qwen's 60 new maze passes were measured freshly, with 0/24 paired
responses. Its legacy passes carry forward under their identical contract.

The observed exposure change left maze transition prediction weak under
free and correct-prefix histories. Select the next substantial Block8
intervention from this result and the accumulated experiments through a
separate results review and successor plan. The user-requested candidate
set includes hierarchical relational and verified intermediate-state
supervision, assessed with matched controls, adequate exposure, transfer
and retention. [Full measured results](../block8_maze_orientation_results_2026-12-23.md).

The separate Astra 6.3 xhigh results review has SHA-256
`457355d431c48e7a2a7ee3c1de5c2ce4487b873c3ca5290aa19ea111b2419a80`.
It independently verified zero individual complete solves on all 60 new
mazes, sparse changed-conditioning exposure and the absence of north or
west among the first eight generated moves on all 48 edited mazes.
The successor planner is dispatched separately after this closed review.
