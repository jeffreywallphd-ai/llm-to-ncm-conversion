# EDR-0001 — Block8 answer serialization

- **Status** Completed and audited
- **Date** 2026-12-19 UTC
- **Scale** 8 tokens
- **Predecessor** [Closed position-loss and structured comparison](../experiment_summary.md#structured-control-comparison)

The predecessor rehashed all 3,164 structured cases. Its final audit digest is
`e374f63761b7ce2516a204b9367f3868fc68f7723a094f59d786910f6574c2b5`.
The separate results review and experiment proposal used Astra 6.3 with xhigh
reasoning. The review identified shared format failure and correct-prefix slot
errors as distinct bottlenecks. The planner proposed a frozen serialization
test to decide which failure warrants the next training intervention. Both
handoffs and the accepted snapshot are retained with the local run.

## Evidence and choice

Later-slot weighting missed its registered gain. Native8 scored 452/512 on
the long panel versus 461/512 for uniform training, with 14 gains and 23 losses.
Sorting accounts for eight of the net nine lost successes. All five retention
guards passed. Correct-prefix errors persisted. Every adapted profile failed
every format check in Sudoku, maze and ConceptARC. All four graph successes
lost by later-slot native8 became format errors. Uniform native8 and its causal
control solved 27/64 and 30/64 graph tasks. Uniform guessing between the two
valid labels would average 32/64.

| Candidate | What it tests | Decision |
| --- | --- | --- |
| Frozen paired serialization | Whether a simpler answer representation enables both copying and scored solutions at the same native commit width | Run first. This exposes the interpretation of the observed floor with no optimizer updates. |
| Verified solving versus copy supervision | Whether models with comparable interface exposure learn puzzle rules and retain general capabilities | Conditional on measuring admission. It requires a derived training manifest, rehearsal and a separate full-state feasibility gate. |
| Joint within-block learning | Whether modeling dependencies between slots improves correct-prefix and free predictions | Prioritize if causal can produce the answer representation while native8 still fails on copy and correct-prefix diagnostics. |

The intervention changes the answer representation. Every ordinary question has
the same task information in the two conditions. One uses JSON grids,
comma-separated paths and vertex labels. The other uses digit rows, contiguous
maze moves and graph option letters. Each scorer parses the requested syntax
and evaluates the same underlying solution. Native8 retains 32 hierarchy
updates, physical and committed width eight and one backbone traversal per
block. All paths use the uncached BF16 Math SDPA greedy policy and genuine EOS.

## Frozen contract

- Evaluate the completed uniform1000 checkpoint in native8 and same-weight
  causal modes, and pinned original Qwen3-8B in causal mode. Base Qwen's
  closed four-suite panel is contextual. Its results on this development assay
  and language subset will be measured directly. [Base control](../base_qwen_baseline.md).
- Select ordinary and disjoint copy or one-blank development roots using seed
  20261219 and bounded whole-root tokenizer admission. Each procedural suite
  contributes eight roots per role. ConceptARC contributes four complete
  three-query tasks per role. The two formats share suite caps of 200, 40,
  96 and 384 tokens for Sudoku, graph, maze and ConceptARC. References fit
  with a 32-token margin and prompts fit a 4,096-token context. Graph choices
  are balanced by correct option position. No ordinary solve prompt contains
  the target. Academic confirmation will require independent roots.
- Measure 432 structured free rollouts and 144 separate native gold-prefix
  passes. Measure 288 free rollouts and 96 native gold-prefix passes on 96
  tracking language, code and retention roots. The language set includes 64
  long cases, with 32 sorting, 16 code and 16 other cases, plus 32 short cases.
  Use a 128-token generation cap and the prior 1,536-token language context.
  Run code tests only via the existing isolated static admission and sandbox.
  Gold-prefix passes advance on prior answer tokens only and verify physical
  width eight, all hierarchy updates and full backbone work.
- Report genuine EOS, syntax, syntax plus EOS, semantic correctness, exact
  copy, complete solution, and macro root-level admission. The practical
  signal is a gain of at least 25 percentage points in native8 ordinary
  macro admission, with at least 6/8 ordinary roots admitted and 6/8 exact
  copies per procedural suite, and 3/4 on both ARC endpoints. Also report
  matched causal and original results, paired root uncertainty and actual
  calls and memory. These development cases provide no seed variance estimate.
- The prospectively budgeted execution permits one diagnosed resume. Each
  attempt admits up to 100,000 traversals, 410 million source positions,
  170,000 answer positions, 85,000 native canvas positions, 1,000 row-passes, 256 GiB asset reads and 4 GiB
  writes and retained data. Aggregate limits are 110,000 traversals, 451
  million source positions, 187,000 answer positions, 93,500 native canvas positions, 1,100 row-passes,
  512 GiB asset reads and 8 GiB writes and retained data. Actual roster bounds
  are sealed before model work. Cached rows retain their original charges
  and must pass digest and contract verification on resume.
- The admission gate requires successful full pytest, repository Ruff,
  actual tensor integration and a ready bound guardian. Use 56 GiB CUDA,
  40 GiB cgroup memory, no worker swap, expandable segments, 12/8 GiB host
  floors and four-hour durable-progress inactivity. CPU preparation,
  validation, memory observation and analysis have separate finite budgets.

## Outcome-dependent actions

| Outcome | Next experiment |
| --- | --- |
| Both modes reliably produce the interface, with wrong solutions persisting | Compare verified solving supervision with matched format-only supervision and language rehearsal, subject to guarded training feasibility. |
| Causal succeeds while native8 still fails on copy and correct gold prefixes | Test a joint within-block objective at eight tokens and match supervision and prior-context exposure. |
| Both modes fail to copy reliably | Establish learnability of the interface through bounded matched copy supervision before a broad solving run. |
| Both improve on complete solutions | Confirm on independent whole roots before promoting the representation. |
| Admission, resource, sandbox or software failure | Preserve actual outcomes and charges, diagnose the operational failure, and use only the remaining registered attempt allowance. |

Keep uniform training as a comparator and keep the hierarchy while this
diagnostic runs. A width transition requires measured gains at Block8 and
the fresh Qwen8/16 controls. Publication attribution requires matched
independently fine-tuned causal Qwen and a retrained hierarchy ablation.
[Recipe ledger](../training_recipe_ledger.md), [publication design](../block8_publication_comparison.md).

## Outcome on 2026-12-19

All 960 passes closed and passed recount. Native8 macro admission gained
3.13 pp and missed the 25 pp gate. It solved 3/8 graph tasks in legacy and
4/8 in compact, with three gains and two losses. Both causal uniform and
base Qwen completed 31/32 sorting answers, compared with 12/32 for native8.
Base Qwen admitted four legacy ConceptARC roots and six compact maze roots.
It solved zero roots in either suite. Keep the existing representation as a
control and leave compact formatting unadopted. The exact accepted snapshot
remains bound to the frozen run. [Measured comparison](../experiment_summary.md#block8-answer-serialization-assay).
