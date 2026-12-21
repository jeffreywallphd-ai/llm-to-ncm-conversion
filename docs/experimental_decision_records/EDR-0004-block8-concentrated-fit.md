# EDR-0004 — Concentrated training-root exposure at Block8

- **Status** Completed and audited
- **Date** 2026-12-21 UTC
- **Scale** 8 tokens
- **Predecessor** [Audited ordinary-solution comparison](../block8_ordinary_supervision_results_2026-12-21.md)

Independent results review and next-experiment planning used separate Astra
6.3 xhigh agents. All ordinary-supervision profiles solved zero training-root
Sudoku, maze and ConceptARC tasks, including the causal profile that admitted
all 16 training roots. Of 462 unique blocks in the training-root panel, 429
appeared once. In native Sudoku, the first slot was always formatting and
matched 168/168 times. Correct earlier blocks still gave 253/328 accurate
missing digits and zero complete boards. Fitting under higher exposure is the
first uncertainty to resolve.

| Candidate | Question | Decision |
| --- | --- | --- |
| Concentrate fixed-budget ordinary supervision | Can this model fit the same Sudoku and maze roots with repeated verified answer views? | Select one joint arm. It preserves the objective, target corpus, context policy, label slots, and per-slot difficulty. |
| Solver-verified intermediate supervision | Can training on legal transitions and deductions improve complete solving? | Prioritize after the exposure check. A changed trajectory corpus would also change training targets. |
| Joint within-block consistency | Does coupling token predictions repair an identifiable native deficit? | Prioritize if the matched causal decoder responds to exposure and native still fails with correct prior blocks. |

## Intervention

Start one joint arm from the same uniform1000 checkpoint with fresh optimizer
state. Use the same 1,000 batches of eight views and all 32 hierarchy updates.
Train the same 251 selected tensors and keep the ordinary arm's joint native,
latent-code and causal-anchor losses. Use the original tokenizer, reference
answers, teacher, codec and exact target cache. Preserve prompt-only native
inference and physical eight-token commitment.

Keep the 140 existing views from four training Sudoku roots and four training
maze roots. Give each of their 99 distinct blocks ten appearances. Replace 733
Sudoku and 117 maze donor views. Each replacement matches suite, difficulty,
offset, label count, and terminal EOS. Choose donors in time strata across the
same schedule and prefer the closest prompt length within each maze stratum.
Use a deterministic order for ties. Ten is the maximum common exposure under
these constraints. Keep the other 7,150 views, including every graph, ConceptARC
and language rehearsal view. Total supervision stays at 54,069 positions and
2,289 EOS anchors. Measure the actual source positions and lost donor breadth.
The static remap added 97 source positions to the draw total. It removed
755 distinct donor blocks from the schedule while retaining at least one view
from every previously visited row and root.

## Measurement and decision

Run native free, native correct-prefix and same-weight causal decoding on
the same 216 cases. That adds 648 passes. Reuse the 3,456 audited passes under
the exact case, checkpoint, decoding and scorer contracts, including the 216
pinned Qwen passes. Keep the four puzzle suites, easy copies, short and long
language, functional code, EOS and late language slots. Use whole-root scores.

The primary fit gate requires at least three of four complete ordinary answers
in each of Sudoku and maze on the selected training roots. Check native and
causal fit separately. Development transfer requires a 12.5 macro-point gain
over the ordinary joint-native control, at least two net non-graph gains, gains
in two suites, and graph at least 4/8. Retention allows at most five percentage
points of deterioration per language panel against both the ordinary and
uniform controls in matched decoding, and one point in late native language
slots. Track easy-copy and ordinary-admission floors of 6/8 for procedural
suites and 3/4 for ConceptARC. Repeated development roots support tracking.

| Outcome | Next decision |
| --- | --- |
| Both decoders fit and development transfer is weak | Compare solver-verified intermediate supervision with direct answers at demonstrated exposure. |
| Causal fits and native lags with correct prefixes | Test a joint within-block consistency or communication intervention. |
| Correct-prefix assembly fits and free generation lags | Test robustness to generated history. |
| Both decoders miss despite concentration | Inspect local value supervision and optimizer interference before drawing a capacity conclusion. |
| Fit, transfer and retention improve | Confirm on independent roots and seeds with matched task-adapted controls. |

## Guarded budget

Require 64 GB free at launch with a 30 GB floor and 34 GB retained run cap.
Bind an active-only sharded recovery to the immutable uniform base, frozen
fingerprint, tensor layout, buffers, optimizer moments, private and ambient
RNG, schedule and exposure. Warm and fresh processes must match through
continued updates on the longest 2,329-position and remapped mixed geometries.
Verify a full deployable endpoint before retiring a successful optimizer
payload. Preserve failed attempts and published manifests.

Allow one diagnosed resume, at most 1,250 charged fit updates, 125,000 total
model calls, 120 million source positions, 650,000 answer and canvas positions
each, 150 GiB writes, 2 TiB asset reads, 800 charged evaluation passes and two
evaluation loads. Use 56 GiB CUDA, 36/40 GiB cgroup limits, zero swap, independent
16/12/8 GiB thresholds, four-hour durable-progress inactivity and a trusted
isolated code probe. Continue the study at Block8 while the solve gate is open.

## Outcome

The concentrated arm completed the fixed 1,000 updates and the evaluation
audit verified 648 new and 3,456 exact reused passes. Native decoding solved
4/4 exposed Sudoku roots and 0/4 exposed maze roots. Same-weight causal
decoding solved 1/4 and 0/4. Both failed the joint fit gate. All development
solves remained graph search, and both passed matched retention. The
repeat-dose intervention showed that native Block8 can fit the four exposed
Sudoku roots. Holdout transfer and maze validity remain open.
[Audited results](../block8_concentrated_fit_results_2026-12-21.md).
