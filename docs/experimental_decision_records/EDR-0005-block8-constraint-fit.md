# EDR-0005 — Joint legality within Block8

- **Status** Closed and audited on 2026-12-22
- **Date** 2026-12-21 UTC
- **Scale** Eight committed tokens
- **Predecessor** [Audited concentration results](../block8_concentrated_fit_results_2026-12-21.md)

Concentration produced four native Sudoku training-root solves and zero maze
training-root solves. On the repeated development panel it changed no complete
solves. In the independent recount of the native correct-prefix maze cases,
14 of 25 held-out move-bearing blocks contained an individually unsupported
prediction. Eight more hit a wall even though each move was possible at its
position in some legal walk from the block's start. On the four exposed maze
paths, twelve of thirteen remaining move errors hit walls at the reference
coordinates. This motivates a direct test of compatibility between slots.

The results evaluator and the successor planner were separate Astra 6.3
agents using xhigh reasoning. Their reports are recorded with SHA-256
`b40d27a71f7960ab01faa976d1b2cd5a90b704efbffd16d71a156f44fee0f6ae` and
`0479e089273e80a17ed76a7d0186cbd894aba2c5deb575f147c9c004e65cccda`.

## Intervention and controls

Fit two models independently from uniform1000 with fresh optimizer state
and the same frozen draws, selected 251 parameters, and 1,000 updates of
eight views. The first model rewards legal tokens separately at each slot.
The second rewards legal tuples across slots. Both retain all 32 hierarchy
updates, eight-token commitment, ordinary native CE, and the latent and
causal losses at weight 0.1. Reuse the audited concentration endpoint as a
matched reference with zero extra loss.

Construct loss-side supports for the exact training-only Sudoku and maze
rows. Maze supports enumerate open walks from the coordinate reached by
the reference blocks before the current block. They include reversals.
Sudoku supports enumerate missing values that agree with given clues,
earlier reference blocks and row, column, and box constraints within the
current block. Validate the canonical roots, single EOS, token round trips,
unique Sudoku solutions and shortest maze paths. Holdout roots and prompts
stay disjoint. Mark the retained training-root evaluation cases as fit checks.

Recount legal supports independently and verify the actual reference tuple
after enumerating. The prepared schedule must contain 605 Sudoku and 173
maze blocks with support across 1,437 and 449 draws. Each arm uses 54,069
supervised positions, 2,289 EOS anchors and 3,955,802 native input positions.
Use the identical 1,255-row teacher and codec target contracts.
The two independent enumerators count 1,605 unique-block Sudoku tuples and
31,326 unique-block maze tuples. Over the scheduled draws, the corresponding
counts are 4,325 and 60,992.

Both arms derive the extra loss from one native head projection over the
full vocabulary. The individual-slot arm uses the sum of each slot's
negative log legal mass. The joint arm uses the negative log mass of the
legal tuples. Divide the extra cost by all valid labels in the view and
give it weight one. Keep the same batch weighting by label count. Record
both legal costs and the cost of the reference values in each applicable
view. Constraint supports stay outside the prompt-only model forward call.
Inference uses the existing greedy native and causal decoders.

## Measurement and decision

Run 648 fresh passes per checkpoint on the identical 216 queries using
native free and correct-prefix decoding and same-weight causal decoding.
Reuse the 4,104 verified earlier passes, including all 216 base Qwen
passes. Retain ordinary Sudoku, graph, maze, ConceptARC, language, sorting,
code and genuine EOS.

The primary mechanism measure counts consecutive legal, non-revisiting
moves from the start, capped at eight, on each of eight ordinary development
mazes. Invalid formatting or missing EOS scores zero. Concentrated native
Block8 scored 18/64, ordinary native Block8 scored 19/64, and base Qwen
scored 0/64. Joint supervision must reach 30/64, beat individual-slot
supervision by at least eight total moves and improve at least four roots
over concentration. Maintain maze admission and the complete solve counts
per suite. Require at least 3/4 exposed native Sudoku solves and at least
232/328 correct-prefix and 118/328 free missing Sudoku digits.

Measure wall-only prefix length, first wall or revisit, early EOS, goal
reach, optimality, legal blocks, unsupported values, incompatible tuples,
and correct-prefix slot and sorting accuracy. Use whole-root paired
statistics on the repeated tracking panel. Keep the registered complete
solve gate of 12.5 macro points, two net non-graph gains, gains in two suites
and graph non-regression. Apply the five-point language retention and
one-point late-slot limits against concentrated, ordinary and uniform
matched decoding controls.

| Result | Next decision |
| --- | --- |
| Joint improves legality and complete solving | Confirm on independent roots with matched seeds and separate task-adapted causal Qwen. |
| Joint improves legality with flat complete solving | Test solver-verified state or distance-to-go supervision for longer search and reversals. |
| Joint and individual-slot supervision improve similarly | Carry the simpler individual-slot objective into a controlled curriculum check. |
| Correct-prefix improves while free generation stays flat | Test robustness to generated history. |
| Fitted roots improve while held-out roots stay flat | Increase training-only topology and start-state diversity at a matched exposure budget. |
| Neither arm improves | Test explicit local-state and transition supervision and check optimizer interference before changing width. |

One seed and this repeated panel provide development evidence. Advance to
fresh8 and fresh16 only after the within-block and puzzle gates support
scaling. Reserve a separate task-adapted causal Qwen comparison and a
retrained hierarchy ablation for architecture attribution.

## Guarded execution

Require 86 GB initially free, a 30 GB disk floor, and at most 56 GB retained
by the full study. Warm and fresh GPU processes must agree across the
2,329-position longest view and a mixed batch that exercises both largest
support sets, a partial terminal view and an inactive view. Retain separate
recovery identities and verify both deployable exports before retiring
successful optimizer payloads. Preserve failed attempts.

Use 56 GiB CUDA, 36/40 GiB cgroup memory limits, zero swap, independent
16/12/8 GiB thresholds, four-hour durable-progress inactivity and isolated
code scoring. Allow one diagnosed resume, at most 1,250 charged fitting
updates per arm, and finite attempt, phase and aggregate budgets for
calls, source/answer/canvas positions, writes, asset reads, tuples,
evaluation passes, sandbox calls and resampling. Run full pytest, Ruff,
actual tokenizer checks and tensor validation against the sealed source
before the guarded CUDA proof.

Preparation allows two charged attempts under one aggregate envelope. The
first CPU attempt was stopped when per-node journaling projected above its
write cap. The corrected preparation uses precharged batches of solver
nodes and carries the interrupted attempt's usage and receipt.

The first full validation found a regression in legacy resume rejection.
The repaired compatibility check verifies the approved training-file hash
before reconstructing the older implementation identity. Both source
registrations and all validation receipts are preserved. The unchanged draw
schedule and local constraint proofs carry forward under the revised source.

## Measured decision

The registered primary maze progress, shared guard and complete solve gates
failed. Joint legality scored 21/64 legal prefix moves, slot-wise scored
22/64, and concentration scored 18/64. Joint improved one of eight roots
over concentration. Both new native profiles scored 11/32 on sorting
against 14/32 for concentration. Joint retained 4/4 exposed native Sudoku
solves and passed both missing-digit floors. Development solve counts
remained graph-only. Follow the branch that tests how the model learns
valid transitions and accounts for interference at Block8.
[Audited results](../block8_constraint_fit_results_2026-12-22.md).
