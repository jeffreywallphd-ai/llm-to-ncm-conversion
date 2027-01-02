# Experimental results and EDRs

**Base Qwen3-8B on the matched legacy development panel**
**0/8 Sudoku, 2/8 graph search, 0/8 maze planning, and 0/4 ConceptARC tasks**.
The larger direct-answer panel uses a separate evaluation contract.
[Baseline results and reuse rules](base_qwen_baseline.md).

Living record of the hierarchical Block8 research program. Update this file after
each completed experiment and label interim results explicitly. Detailed reports
and their immutable manifests remain authoritative; this file does not replace or
rewrite them. Different cohorts, generation horizons and metrics must not be pooled.
Software fixtures establish software behavior, not model quality.


New scientific choices use [Experimental Decision Records (EDRs)](experimental_decision_records/README.md).
Evidence-linked per-scale recommendations are maintained in the
[training-recipe ledger](training_recipe_ledger.md); final recipes will omit exploratory detours.

<!-- current-study-status -->

## Block8 predictive-state experiment running

EDR-0015 tests context-specific causal teacher states against category, slot and
target-token mean states. Both independent 1,280-step continuations start from
G, retain the late-query eight-token hierarchy and share the original losses
and practice order. Auxiliary states are training targets outside the native
prompt-only API. Complete software qualification passed with 1,712 tests,
74 skips, 525 dedicated checks and Ruff. CPU preparation verified all 4,759
frozen teacher/codec targets and sealed the training-only joins. The guarded
workflow is constructing frozen causal teacher states. Teacher quality,
numerical parity and exact cold recovery qualify before fitting.
All four puzzle suites, language/code/retention and the unchanged original-Qwen
baseline remain required. The new forced-state panel adds 1,536 Qwen windows
and the same windows for G causal, late native and both candidates.
[Experimental decision](experimental_decision_records/EDR-0015-block8-predictive-state-transfer.md).

## Block8 slot-query experiment audited

Both fixed 1,280-update fits, all 48 scientific jobs and 32,680 fresh evaluation
passes completed. Independent raw and operational audits passed. A separate
Astra 6.3 xhigh review rehashed 692 metadata entries. The lead reconciled 252
core table cells and accepted the closed evidence.

| Profile | Independent sequence /32 | Pooled sequence /128 | Distant J8 /64 | Near optimal pairs /64 | Long language /64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late queries, native | 19 | 92 | 64 | 64 | 54 |
| Early queries, native | 18 | 88 | 64 | 64 | 54 |
| G native, reused | 16 | 81 | 60 | 0 | 54 |
| Late-query weights, causal | 31 | 127 | 0 | 18 | 64 |
| Original Qwen causal, reused | 11 | 76 | 0 | 0 | 63 |

The primary early-minus-late independent-pair effect was −1/32, with a paired
95% interval of −18.75 to +12.50 percentage points. Both placement directions
failed the registered requirements. Late-versus-G gains are descriptive and
confound geometry, exposure, optimizer restart and selected Q/V updates.

Correct preceding blocks leave 19/25 late-profile independent-movement errors
in positions seven and eight. All near answers now stop on time. Directed
internal ordering is 32/32 for both arms while complete text pairs reach 1/32
late and 2/32 early. Legacy Sudoku, ConceptARC and raster-maze solves stay at
zero. Table mazes reach 7/8 late and 6/8 early, with 4/8 graphs for each.
Original Qwen carries 1,642 exact-contract reuses, including legacy scores of
0/8 Sudoku, 2/8 graph, 0/8 maze and 0/4 ConceptARC. Its 448 operation answers
all reached the 32-token cap, with zero genuine EOS.

Two preserved CPU audit failures led to retirement registration and geometry
callback repairs. The combined source passed 1,549 full-suite tests, 60 skips,
348 dedicated checks and Ruff. Development and formal raw audits passed with
zero model calls. The registered combined-adoption and scaling criteria failed.
Eight positions remain active. The main checkout's Git-ignored
`runs/EXPERIMENT_STATUS.json` points Dot to the current local index and audited
result digest. [Audited results](block8_slot_query_results_2027-01-01.md).

## Block8 spatial state-use experiment audited

R8 completed its independent raw and operational audits and separate Astra
review. G reached 60/64 distant J8 pairs and 81/128 complete sequence pairs.
Directed conversion and structured retention vetoed promotion. G remains the
initialization and serialization reference for EDR-0015. The completed R9 late
model supplies a separate outcome reference.
[Audited results](block8_spatial_state_results_2026-12-31.md).

## Block8 shorter-goal experiment audited

EDR-0012 completed all three fixed 1,280-update fits, 16,570 fresh
passes and the full independent raw audit. A separate Astra 6.3 xhigh
results review is sealed. The separate planner selected a spatial state-use assay for implementation.
Original Qwen reuses 1,194 exact older contracts and completed 448 new
questions, all reaching their 32-token cap with zero genuine EOS.

| Profile | Distant J2 /64 | Distant J8 /64 | Independent sequence /32 | Pooled sequence /128 |
| --- | ---: | ---: | ---: | ---: |
| F direct native | 4 | 0 | 14 | 81 |
| H shorter-goal native | 0 | 0 | 12 | 76 |
| A independent causal | 4 | 1 | 32 | 127 |
| Original Qwen causal | 0 | 0 | 11 | 76 |

One action ID is one cell move. J2 is two moves in both siblings and
J8 is eight. H improves nearby raw prefixes from F's 7/64 to 27/64,
with zero same-horizon distant transfer among those 27 successes.
Near-two and near-four openings all point toward the goal. H loses
13/70 correct individual first actions at the repeated second cell.
Its causal mode loses zero of 68. The planning recipe and within-block
improvement criteria fail. Both native fits retain language/code guards
and score 0/8 Sudoku, 4/8 graph, 0/8 maze and 0/4 ConceptARC.

The audit preserves the output-budget stop, receipt-name correction,
exact JSON tuple/array reconciliation and every failed charge. The saved
and independently recounted disputed artifact has identical bytes.
The raw audit adds zero scientific model calls. The default reporting-byte
fix passes 1,356 full-suite tests, 21 skips, 56 dedicated tensor checks and Ruff. The next decision must address
conflicting-cue operation acquisition and native output coordination.
[Audited results](block8_short_goal_results_2026-12-29.md).

## Block8 early-position separation completed

EDR-0011 completed matched 768-update continuations from P with zero
added parameters. All 7,164 fresh outcomes and 15,360 diagnostic canvases
closed. The raw audit and separate Astra 6.3 xhigh results review passed.
The 1,194 original-Qwen contracts carry forward as exact reuses.

| Profile | Sorting pairs /64 | Movement pairs /64 | Pooled /128 |
| --- | ---: | ---: | ---: |
| Original Qwen causal, reused | 55 | 21 | 76 |
| P native, reused | 17 | 0 | 17 |
| S native, reused | 35 | 43 | 78 |
| T tied native | 33 | 37 | 70 |
| E early native | 34 | 36 | 70 |
| T causal | 62 | 62 | 124 |
| E causal | 63 | 63 | 126 |

Both new native profiles solve 10/32 independent movement families.
E gains two and loses two, with a nominal interval of −4 to +4 families.
It avoids two of 198 unequal-pair failures, retains 42 wrong actions
and adds five equal-pair failures. Exchange and rotary crossover reveal
strong ordered-state dependence. The E folded check has four net
failure changes against three allowed. The frozen-route precaution
is triggered, and the overall component criteria fail.

T reproduces most of D's shared gain using the original trainable
parameter set. T and E retain language/code guards but score 0/8 Sudoku,
4/8 graph, 0/8 maze and 0/4 ConceptARC. Genuine joint opening firsts are
7/32 and 10/32 against P's 15/32. T solves one directed pair and E zero.
The task/slot reporting supplement reconciles with all audited aggregates.
The active scale stays physical8/commit8 while the separate Astra planner
selects the successor. [Audited results](block8_early_separation_results_2026-12-27.md).

## Block8 earlier-slot access comparison completed

EDR-0010 completed two independently initialized 768-update continuations
from P, the table-input step-1,500 checkpoint. D uses local access and S
uses strict-prefix access in a matched added module. All 36 original
blocks, 32 hierarchy refinements and 16 codec losses remain present.
The raw audit and separate Astra 6.3 xhigh AI results review passed.

| Profile | Sorting pairs /64 | Movement-copy pairs /64 |
| --- | ---: | ---: |
| Original Qwen causal, fresh | 55 | 21 |
| Prior P native, fresh | 17 | 0 |
| D local native, fresh | 33 | 38 |
| S prefix native, fresh | 35 | 43 |
| D causal, fresh | 62 | 62 |
| S causal, fresh | 62 | 61 |

S gains seven whole families and loses zero against D. The nominal 95%
interval is +2.34 to +9.38 points. It misses the registered twelve-family
minimum, six sorting gains, late-digit and source-use criteria. Both fits
show large shared gains. S meets exposed acquisition in both new banks.
Its incremental wins occur after the first canvas, beyond the location
of the frozen source-exchange diagnostics.

Full development solves remain 0/8 Sudoku, 4/8 graph, 0/8 maze and
0/4 ConceptARC for both native arms. Original Qwen's reused row is
0/8, 2/8, 0/8 and 0/4. Both new native arms reach 8/8 supplied movement
copies. Sudoku copy completion falls from P's 3/8 to 1/8. True table-goal
first moves decline from P 99/128 to D 87/128 and S 86/128. Paired exact
eights remain 0/64. The frozen historical progress gain uses the older
concentrated reference. Direct table legal progress is P 48/64, D 46/64
and S 44/64.

Both native arms retain 26/32 short, 31/32 functional code, 96/96 genuine
EOS and 6/11 arithmetic. Long results improve to 53/64 with 22/32 legacy
sorting. Those ten long gains coincide with sorting gains. Both causal
profiles reach 64/64 long and 32/32 sorting. Registered protection passes.
The shared training package remains provisional while the separate
successor planner selects the next Block8 experiment.

All 8,316 fresh outcome passes, 3,624 exact current-control reuses and
2,560 intervention canvases have closed. Qwen contributed 288 fresh
sequence passes and 906 exact old contracts. Failed reader admission and
zero-case Qwen loading retain their receipts. Recovery preserved the
original science, target cache, outcomes and memory limits. Both full-size
continuation proofs reproduced updates two and three exactly.
[Full results](block8_prefix_scan_results_2026-12-26.md).
[Experimental Decision Record](experimental_decision_records/EDR-0010-block8-prefix-scan.md).

## Block8 learned-relation experiment completed

The fixed 1,500-update fit, 2,974 fresh outcome passes and 790 internal
diagnostic canvases have closed. The independent raw audit and separate Astra 6.3 xhigh AI results review
passed on 2026-12-26. Its separate successor plan is accepted in EDR-0010.

| Development profile | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Sorting /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 2 | 0 | 0 | 31 |
| Matched P native, reused | 0 | 4 | 0 | 0 | 12 |
| Learned-relation L native, fresh | 0 | 4 | 0 | 0 | 12 |
| Learned-relation L causal, fresh | 0 | 4 | 0 | 0 | 31 |

The L/table native goal panel has 95/128 correct first moves, 0/64 paired
exact first eights and 2/128 complete routes. P/table records 99/128,
0/64 and 3/128. The new native graph-switch panel solves 0/32 paired
families for both L and P. Base Qwen also solves 0/32 under its frozen
strict-answer contract, admitting 36/64 individual prompts. Registered
promotion and protected-quality criteria fail. Physical8 remains the
experimental scale.

Original Qwen contributes 64 fresh graph-switch passes alongside 842
exact reuses, giving 906 measured contracts. Its checkpoint and contract
bindings are available in the local progress index. The full matrix carries
13,310 historical context passes, including 3,368 exact core reuses.
The four suites, language, code, arithmetic, sorting and EOS remain visible.

The graph-address capture and remaining-stage resume path received
operational repairs. The current implementation passed 1,177 tests with
11 skips, eight actual tiny-Qwen tensor checks and repository-wide Ruff.
The raw audit reproduced the outcome report and diagnostic sidecar.
[Experimental Decision Record](experimental_decision_records/EDR-0009-block8-learned-relations.md).

[Audited learned-relation results](block8_learned_relations_results_2026-12-26.md).

## Block8 spatial-input crossover completed

The 1,500-update fit and all 4,214 fresh evaluation passes closed on
2026-12-25. Raw audit and separate Astra 6.3 xhigh results review passed.
Original Qwen contributes 422 fresh contracts and 420 exact reuses.
The full matrix carries 1,680 core reuses within 9,096 historical context
passes. A stage-owner supplement qualifies inherited freshness fields
on the frozen report's legacy profile aliases.

| Free profile | Goal admission /128 | Correct first /128 | Paired exact eight /64 | Goal solves /128 | Legacy maze P8 /64 | Sorting /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal/table | 0 | 0 | 0 | 0 | 0 | 31 |
| Exposure native/raster | 128 | 55 | 0 | 2 | 15 | 12 |
| Exposure native/table | 125 | 45 | 0 | 0 | 8 | 12 |
| Spatial-input native/raster | 128 | 44 | 0 | 0 | 12 | 12 |
| Spatial-input native/table | 128 | 99 | 0 | 3 | 48 | 12 |
| Spatial-input causal/table | 128 | 94 | 2 | 1 | 30 | 31 |

Matching table input yields 128/128 legal openings and 25/44 correct
away choices. With an open toward distractor it scores 3/17 against
the five-case floor. Correct paired approaches reach a later fork on
13/32 families, then choose both required turns on 2/13. Remote wall
switches score 1/39 jointly exact two-move openings natively and 5/39
causally. Ordinary exposed native fit remains 0/32 paired exact eights.

The review's additional label-only ceiling holds odd-position choices
fixed and ignores duplicates. Zero of 64 held-out and zero of 32 ordinary
fitting pairs have every odd choice correct. Native duplicate losses
also occur. The evidence directs attention to state-dependent branch
choice and coordinated emission. The legacy maze-prefix transfer gate
passes on table inputs. Primary execution, ordinary fit, remote response,
complete solving and protected-quality requirements fail.

All four development solve counts remain 0/8 Sudoku, 4/8 graph, 0/8 maze
and 0/4 ConceptARC for the new native model. Exposed Sudoku falls to 2/4,
free Sudoku is 113/328 and native ConceptARC admission is 2/4. Sorting
12/32 misses the protected 14/32 comparison by 6.25 points. Base Qwen's
zero goal admissions combine strict format, EOS and route failures at
the frozen horizon. A separate planner is selecting the next Block8
experiment. Recipe promotion and width progression remain conditional.
[Audited spatial-input results](block8_spatial_input_results_2026-12-25.md).
[EDR-0008](experimental_decision_records/EDR-0008-block8-spatial-input.md).

## Block8 paired goals and verified hierarchy states

Both 1,500-update fits from uniform1000 completed on 2026-12-24.
The raw audit verified 3,096 fresh and 6,000 reused outcome passes,
2,048 diagnostics and exact full-size continuation in both arms.
Both retain physical8, commit8, all 32 hierarchy updates, all 16 codec
losses and the causal anchor. The matched state arm adds coefficient
0.05 through three fixed loss-only readouts.

| Checkpoint and decoding | Goal solves /128 | Paired first-eight J8 /64 | Legacy maze P8 /64 | Dev Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Sorting /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 31 |
| Crossed native8 | 0 | 0 | 19 | 0 | 4 | 0 | 0 | 14 |
| Exposure native8 | 2 | 0 | 15 | 0 | 3 | 0 | 0 | 12 |
| State native8 | 2 | 0 | 21 | 0 | 4 | 0 | 0 | 12 |

Both native fits solve the same two short, non-detour routes and produce
the same four exact individual first blocks. Both admit all 128 goal
prompts. All registered execution, solving, transfer and protection
gates fail. The added state loss supplies no new goal solve or paired
first-eight success. Both native fits lose two sorting cases against
the prior controls, beyond the five-point retention margin.

New exposure restores north/west actions and improves toward-goal choices.
Both fits still choose only 7/44 away openings correctly. Every unsolved
goal route eventually enters a wall. Same-weight causal decoding preserves
adjacent repeated moves more reliably, while spatial errors persist.
The separate results review identifies input grounding and native
adjacent coordination as consequential remaining uncertainties.
Fixed readout and shortcut-sensitive probe scores supply no planning proof.

Qwen's 276 matching prior passes are reused and 144 new goal passes are
fresh. Its 128 held-out goal answers all hit the output cap without EOS
and encounter an illegal action within three moves. Its legacy four-suite
and language results remain visible above. Separate successor planning
keeps the next experiment at physical8 and commit8.
[Audited results](block8_goal_state_results_2026-12-24.md).
[EDR-0007](experimental_decision_records/EDR-0007-block8-goal-state-supervision.md).

## Block8 paired maze-orientation contrast

Both matched 1,000-update fits and all 1,896 new evaluation passes completed.
The independent raw audit passed, including 4,104 identical reuses.
Crossed exposure scored 0/24 paired wall responses and balanced exposure
scored 1/24. Both admitted all 48 edited prompts. All three primary
response, transfer and complete-solve gates failed.

| Checkpoint and decoding | Wall responses /24 | Legal maze prefix /64 | Dev Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Sorting /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 0 | 0 | 0 | 2 | 0 | 0 | 31 |
| Concentrated native8 | 0 | 18 | 0 | 4 | 0 | 0 | 14 |
| Balanced native8 | 1 | 22 | 0 | 4 | 0 | 0 | 13 |
| Crossed native8 | 0 | 19 | 0 | 4 | 0 | 0 | 14 |

Qwen's 216 legacy passes are reused and its 60 new maze passes are fresh.
Concentration's legacy scores are reused and its new maze scores are fresh.
All four new native and causal profiles passed matched language retention.
Both new native profiles retained 4/4 exposed Sudoku solves and 0/4
exposed maze solves. Balanced free Sudoku digits fell to 113/328 against
the primary arm's 118-digit guard floor. Crossed scored 125/328 and passed
that protection guard. Correct-prefix maze tuple scores remained at three
of 25 for balanced and two of 25 for crossed. The next intervention stays
at physical8 and commit8, after independent results review and successor
planning. [Audited results](block8_maze_orientation_results_2026-12-23.md).
[EDR-0006](experimental_decision_records/EDR-0006-block8-maze-orientation.md).

## Block8 joint-legality comparison

Both fixed 1,000-update fits completed. The audit verified 1,296 new passes
and 4,104 exact reuses. The native joint objective gained three first-eight
maze moves on one development root over concentration and finished one
move behind the slot-wise objective. Both native retention checks failed
on sorting. Every adapted row in this table solved four graph roots and
zero Sudoku, maze or ConceptARC development roots.

| Checkpoint and decoding | Dev Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Legal maze prefix /64 | Sorting /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 2 | 0 | 0 | 0 | 31 |
| Concentrated native8, reused | 0 | 4 | 0 | 0 | 18 | 14 |
| Slot-wise native8 | 0 | 4 | 0 | 0 | 22 | 11 |
| Joint-legality native8 | 0 | 4 | 0 | 0 | 21 | 11 |
| Joint-legality causal | 0 | 4 | 0 | 0 | 24 | 31 |

The native joint arm solved 4/4 exposed Sudoku roots and zero exposed
maze roots. It recovered 252/328 development Sudoku digits with correct
previous blocks and 134/328 freely. Joint training yielded two legal
correct-prefix maze blocks out of 25, versus three each for slot-wise and
concentration. All three native checkpoints opened east on all eight
development mazes, including three south-only starts. Both new arms
lost the same three sorting roots through slot-eight errors under correct
history. The full maze progress and solve gates failed. Continue the
Block8 investigation before physical16.
[Audited results](block8_constraint_fit_results_2026-12-22.md).
[EDR-0005](experimental_decision_records/EDR-0005-block8-constraint-fit.md).

## Block8 concentrated-fit comparison

The concentrated fit completed 1,000 updates and passed the audit of 648
new and 3,456 exactly reused evaluation passes. Ten exposures per focal block
raised native Sudoku fit on four selected training roots from **0/4 to
4/4**. The same concentrated weights with causal decoding solved **1/4**.
Both concentrated decoders solved **0/4** exposed maze roots.
Development solves remained graph-only at 4/28, compared with 2/28 for pinned
base Qwen. Both concentrated decoders passed matched retention.

| Checkpoint and decoding | Training Sudoku /4 | Training maze /4 | Development solved /28 | Long language /64 |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 0 | 2 | 63 |
| Joint ordinary native8, reused | 0 | 0 | 4 | 44 |
| Joint concentrated native8 | 4 | 0 | 4 | 45 |
| Joint concentrated causal | 1 | 0 | 4 | 63 |

The registered joint fit and development transfer gates failed. Continue
at Block8 to test constraint solving and transfer on disjoint roots.
[Audited results](block8_concentrated_fit_results_2026-12-21.md).
[EDR-0004](experimental_decision_records/EDR-0004-block8-concentrated-fit.md).

## Block8 ordinary-solution supervision

Both 1,000-step fits completed. The audit verified 1,608 new passes and
1,848 reused passes. The joint native8 endpoint admitted 25/28 ordinary
puzzles and solved 4/28. The matched copy endpoint admitted 8/28 and solved
3/28. Every solve was a graph-search root.

| Checkpoint and decoding | Ordinary admitted /28 | Ordinary solved /28 | Training-root ordinary solved /16 | Long language /64 |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen causal | 7 | 2 | 1 | 63 |
| Uniform native8 | 7 | 3 | 2 | 43 |
| Causal copy, causal | 18 | 4 | 1 | 64 |
| Causal ordinary, causal | 28 | 4 | 4 | 63 |
| Joint copy, native8 | 8 | 3 | 1 | 45 |
| Joint ordinary, native8 | 25 | 4 | 4 | 44 |
| Joint ordinary, causal | 27 | 4 | 4 | 63 |

All ordinary-trained profiles solved zero Sudoku, maze or ConceptARC roots
on both the held-out questions and the training-root prompts. With correct
previous blocks the joint native model recovered 253/328 missing Sudoku
digits and solved zero complete boards. Legal moves and correct grid changes
remain the primary gaps. All four ordinary profiles passed matched retention.
The study leaves the transition to physical16 conditional on improvement at
Block8. [Full audit and results](block8_ordinary_supervision_results_2026-12-21.md),
[EDR-0003](experimental_decision_records/EDR-0003-block8-ordinary-supervision.md).

## Block8 matched copy-supervision results

The study completed on 2026-12-20. Both arms started at uniform1000 and
completed 1,000 updates with 5,000 copy views, 1,500 short rehearsal views,
1,500 long rehearsal views, 54,069 supervised positions and 2,289 EOS anchors
each. The audit recounted all 1,176 new passes. The original Qwen control reused
168 exact legacy and language cases and completed 24 new held-in copy passes.
[Experimental Decision Record](experimental_decision_records/EDR-0002-block8-copy-supervision.md).

| Checkpoint and decoding | Held-out easy copies exact /28 | Held-in copies exact /16 | Sudoku admitted / solved | Graph admitted / solved | Maze admitted / solved | ConceptARC admitted / solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 14 | 9 | 0 / 0 | 3 / 2 | 0 / 0 | 4 / 0 |
| Uniform native8 | 8 | — | 0 / 0 | 7 / 3 | 0 / 0 | 0 / 0 |
| Uniform causal | 12 | — | 0 / 0 | 8 / 4 | 0 / 0 | 0 / 0 |
| Causal-trained native8 | 8 | 4 | 0 / 0 | 7 / 3 | 0 / 0 | 0 / 0 |
| Causal-trained causal | 28 | 16 | 5 / 0 | 8 / 4 | 3 / 0 | 2 / 0 |
| Joint-trained native8 | 23 | 13 | 0 / 0 | 8 / 3 | 0 / 0 | 0 / 0 |
| Joint-trained causal | 24 | 13 | 7 / 0 | 8 / 4 | 5 / 0 | 0 / 0 |

Sudoku, graph and maze have eight ordinary roots each. ConceptARC has four,
with three queries per root. Admission requires syntax and
genuine EOS. Only causal-trained causal decoding passed the registered
easy-copy gate. Joint-trained native8 copied 4/8 Sudoku, 8/8 graph, 8/8 maze
and 3/4 ConceptARC controls. Its macro ordinary admission rose 3.13 pp,
driven by one graph admission. Both trained checkpoints rose 37.5 pp in
macro ordinary admission under causal decoding against the matched uniform
causal control. All profiles missed the per-suite ordinary admission gate.
The paired ordinary solve counts registered zero gains and zero losses against
each matching uniform control.

| Checkpoint and decoding | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Native late-slot oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 63 | 28 | 31 | 32 | — |
| Uniform native8 | 43 | 26 | 12 | 32 | 1,748/1,793 |
| Uniform causal | 63 | 28 | 31 | 32 | — |
| Causal-trained native8 | 43 | 26 | 12 | 32 | 1,752/1,793 |
| Causal-trained causal | 64 | 28 | 32 | 32 | — |
| Joint-trained native8 | 45 | 26 | 14 | 31 | 1,753/1,793 |
| Joint-trained causal | 63 | 28 | 31 | 32 | — |

All four fitted decoding profiles passed retention against their matching
uniform controls. All 96 language items in each profile reached genuine EOS.
Joint-trained native8 still trailed original causal Qwen by 18 long answers
and 17 sorting answers. Its free ordinary Sudoku and maze outputs all reached
EOS, and all eight queries in each suite failed the format check. With correct
prior blocks, its reference tokens matched 51/64 in the first Sudoku blocks,
5/64 in maze, and 49/90 in ConceptARC. Reference-bounded oracle assembly still
admitted zero roots in those three suites. The joint checkpoint in causal mode
admitted seven Sudoku and five maze roots, where clue and path constraint
violations remained.

The held-out gains establish copy and format changes on this development
panel. They leave the ordinary solving and native block-commitment hypotheses
open. The two arms use different losses and trainable sets. Paired root
uncertainty is descriptive on repeated development roots, and seed variance
remains unmeasured. An architecture-only comparison requires matched
fine-tuning and retraining controls. The registered report digest is
`d930a2a9784830917e988a6673f5989e3cfdad4d81c59a3d3e9168ab02197dfe`.

## Block8 copy-supervision feasibility

Both guarded attempts closed on 2026-12-19. The first saved 200 target
rows before encountering sequence-shape drift in the prefix check. The
corrected attempt reused those rows, prepared all 1,255 targets and passed
the fixed-length causal alignment audit on four registered rows.
[Experimental Decision Record](experimental_decision_records/EDR-0002-block8-copy-supervision.md).

| Measurement | Evidence |
| --- | --- |
| Causal memory and gradients | 72 active Q/V tensors and a 22.82 GiB CUDA allocation peak |
| Causal checkpoint restoration | Exact step-one parameters, optimizer, RNG and training state |
| Causal continuation | Fresh-process step two differed from the uninterrupted state |
| Joint native8 feasibility | Pending |
| Completed fitting steps | 0/1,000 causal and 0/1,000 joint native8 |

These were the original feasibility-attempt outcomes. Independent review
verified the state and continuation checks before the separately guarded
proof and fixed fitting run.

### Deterministic checkpoint proof

The guarded follow-up on 2026-12-20 isolated default CUDA update variability
and tested deterministic automatic attention. Both full-size arms restored
step one exactly and matched their uninterrupted trajectories through steps
two and three, including the mixed third batch. The proof measured 72 active
tensors in the causal arm and 251 in the joint arm, with all 32 hierarchy
updates active. Peak CUDA allocation was 24.92 GiB. The two 1,000-step fitted
endpoints subsequently completed. [Experimental Decision Record](experimental_decision_records/EDR-0002-block8-copy-supervision.md#operational-continuation-proof--2026-12-20-utc).

## Structured control comparison

The comparison closed on 2026-12-19. Independent profile audits decoded and scored
all 3,164 cases. The whole-study audit rehashed those cases, verified the shared
452-case roster and recomputed nine registered paired contrasts for each suite.
Each native8/causal pair uses the same adapted checkpoint.
[Original control](block8_structured_original_control_2026-12-13.md),
[common native audit](block8_structured_common_initial_2026-12-15.md),
final comparison audit (`runs/block8_position_weight/20261211-position-loss-r1/validation/structured-final-audit-r1/final.json`, local artifact).

| Complete tasks | Base Qwen3-8B causal | Common-initial native8 | Common-initial causal | Uniform native8 | Uniform causal | Later-slot native8 | Later-slot causal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 |
| Graph search | 0/64 | 25/64 | 29/64 | 27/64 | 30/64 | 25/64 | 30/64 |
| Maze planning | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 |
| ConceptARC | 0/86 | 0/86 | 0/86 | 0/86 | 0/86 | 0/86 | 0/86 |
| Development format controls | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |

| Graph search, native8 relative to causal | Native8-only successes | Causal-only successes | Difference | Nominal paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Common-initial | 4 | 8 | −6.25 pp | [−15.63, +3.13] pp |
| Uniform | 5 | 8 | −4.69 pp | [−14.06, +4.69] pp |
| Later-slot | 5 | 10 | −7.81 pp | [−18.75, +3.13] pp |

Later-slot native8 gains two graph successes and loses four against uniform.
Each lost success becomes a format error. Native graph format failures
increase from four to ten. The causal comparison has two gains and two losses.
All 64 later-slot causal responses finish with genuine EOS and pass the graph
format check. Thirty-four select the wrong target. A uniform guess between the
two valid labels with valid stopping would average 32/64 on this panel.

| Genuine EOS by query | Base Qwen3-8B causal | Common-initial native8 | Common-initial causal | Uniform native8 | Uniform causal | Later-slot native8 | Later-slot causal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | 11/64 | 23/64 | 54/64 | 40/64 | 58/64 | 43/64 | 56/64 |
| Graph search | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| Maze planning | 0/64 | 18/64 | 36/64 | 63/64 | 48/64 | 46/64 | 36/64 |
| ConceptARC | 258/258 | 120/258 | 258/258 | 205/258 | 258/258 | 219/258 | 257/258 |

Every query in Sudoku, maze and ConceptARC fails the format check for all six
adapted profiles. Base Qwen solves 13 individual ConceptARC queries and zero
whole tasks. The shared floor and failed development controls limit the reasoning
comparison. The graph gains against base Qwen compare the combined effects of
checkpoint adaptation and decoding. The intervals reflect paired roots on a
tracking panel, with one training seed per arm and no multiplicity adjustment.

The final audit preserves 505 cases generated under the original resource
policy and partitions them from later guarded work. The last causal profile
used 66,535 backbone calls across 452 cases, with 50,613 of those calls on
ConceptARC. The audit carries forward the separate closed language, code,
retention and gold-prefix findings. The independent results review supports
continued Block8 work.

## Block8 answer serialization assay

The guarded assay completed on 2026-12-19. The audit rehashed all 960 saved
passes and recounted the outcomes and paired contrasts. Both formats used
the same development roots, with disjoint easy controls and solve tasks. The
roster had 720 free rollouts and 240 native correct-prefix passes. No weights
changed. [Experimental Decision Record](experimental_decision_records/EDR-0001-block8-answer-serialization.md).

| Complete ordinary tasks, legacy → compact | Base Qwen3-8B causal | Uniform native8 | Uniform causal |
| --- | ---: | ---: | ---: |
| Sudoku | 0/8 → 0/8 | 0/8 → 0/8 | 0/8 → 0/8 |
| Graph search | 2/8 → 0/8 | 3/8 → 4/8 | 4/8 → 4/8 |
| Maze planning | 0/8 → 0/8 | 0/8 → 0/8 | 0/8 → 0/8 |
| ConceptARC | 0/4 → 0/4 | 0/4 → 0/4 | 0/4 → 0/4 |

| Ordinary roots passing syntax and genuine EOS, legacy → compact | Base Qwen3-8B causal | Uniform native8 | Uniform causal |
| --- | ---: | ---: | ---: |
| Sudoku | 0/8 → 3/8 | 0/8 → 0/8 | 0/8 → 0/8 |
| Graph search | 3/8 → 0/8 | 7/8 → 8/8 | 8/8 → 8/8 |
| Maze planning | 0/8 → 6/8 | 0/8 → 0/8 | 0/8 → 0/8 |
| ConceptARC | 4/4 → 0/4 | 0/4 → 0/4 | 0/4 → 0/4 |
| Macro admission change | −6.25 pp | +3.13 pp | 0.00 pp |

The native8 change missed the registered +25 pp admission gate. Its one new
graph admission coincides with three gains and two losses in graph correctness.
All three profiles answered every easy graph control correctly in both formats.
The uniform profiles never exactly completed the Sudoku or ARC easy controls.
Uniform causal admitted 7/8 legacy maze controls and exactly completed 4/8.
It admitted zero compact maze controls. Both adapted modes reached genuine EOS
on all ordinary maze queries and failed their syntax checks.
Base causal completed all four legacy ARC easy controls and admitted all four
ordinary roots in that format. It solved zero of those ordinary roots. Its
legacy ARC copy prompts displayed the grid in the requested representation.
The paired counts come from a small development panel. Some difficulty strata
contain one root, limiting the interpretation of the nominal bootstrap intervals.

| Shared language and code panel | Base Qwen3-8B causal | Uniform native8 | Uniform causal |
| --- | ---: | ---: | ---: |
| Complete long answers | 63/64 | 43/64 | 63/64 |
| Complete sorting answers | 31/32 | 12/32 | 31/32 |
| Complete short answers | 28/32 | 26/32 | 28/32 |
| Functional code passes | 32/32 | 32/32 | 32/32 |

Native8 correctly predicts 3,665/3,722 language positions under gold prefixes,
with exact reference tokens on 67/96 queries. It has no exact Sudoku, maze, or
ConceptARC gold-prefix queries in either format. Compact and legacy references
have different token lengths. The whole-root results support separating
admission, task correctness, and within-block prediction in the next study.

The first attempt saved 352 passes and stopped on an isolated evaluator startup
failure. The resumed worker used the tested service profile with the same
private code sandbox and preserved all 352 cases. The first resumed code answer
passed all eight isolated tests. The final audit digest is
`a5e7fe00e1c83f2c1cd5825109b0df6df3af5f70d427ef882c2fdc538e5a99ba`.
The independent review favors testing matched interface supervision at
Block8 first. A separate planner is evaluating the feasible training designs.

## Program status

User direction updated2026-12-15: establish a viable hierarchical8-token model
across within-block, language/code/retention and all four structured suites, then
test fresh16 from pinned Qwen with a fresh8 control. Progress through32,64,128,256
and512 only when measured quality and resource evidence supports it. Before each
successor, review completed and prior experiments, compare plausible explanations
and candidate tests, and record the selected hypothesis, controls, endpoints,
metrics, budgets and outcome branches. See the
[scaling and experiment-selection plan](block_size_scaling_plan_2026-12-11.md).

The full-hierarchy latent0.1-versus0.01 study is completed: all18 jobs close and
controller66620 exits0. Both arms finish1000 updates under the sealed fa4758ae
source, with identical49747 labels/3420 EOS/8000 draw views, all32 hierarchy
updates and16 positive latent losses. All six confirmation profiles, all-block
oracles and the registered comparison are closed. Failures/configurations remain.

| Fixed outcome | Common initial | Latent0.1 | Latent0.01 |
| --- | ---: | ---: | ---: |
| Fresh long native8 |457/512|461/512|457/512|
| Fresh long same-weights causal |511/512|508/512|508/512|
| Fresh short native8 |187/240|188/240|185/240|
| Fresh short same-weights causal |211/240|211/240|212/240|

Low-minus-current is−0.78125pp, paired95% case interval[−2.5391,+0.9766]pp.
All registered retention guards pass, but the+5pp quality criterion fails; no
winner or seed-replication recommendation follows. One seed per arm and synthetic
families do not establish broad quality, mechanism or speed. Full short retention
adds16 explicitly reused code_add roots to the fresh240. Common initial is
adapted a7cb, not original Qwen; decoding work/architecture paths differ.

Gold-prefix correctness is3388/3394/3390 of3408 positions. All-oracle-exact
conversation counts55/56/56 match free exact-reference counts. No same-prefix
prediction mismatch is observed. Current first errors fall in slots5–8 in seven
of eight reference-failing conversations; partial-tail head geometry differs but
shows no mismatch. This supports a within-block hypothesis without excluding
later error propagation. Actual training includes2862/4000 long middle views;
the earlier diagnostic limitation did not describe the fitting bank.
Both successful exports and the full-state recovery gate are verified.
[Final report and figures](block8_latent_weight_results_2026-12-11.md),
[recovery report](block8_full_state_recovery_results_2026-12-10.md).

The matched position-loss workflow is implemented in the shared
checkout on exact source5cf3bc75 (169 files), with the complete isolated source
byte-identical. Both arms retain latent0.1/full32 and matched1000-update exposure.
Seventy compatibility/gradient checks and34 end-to-end/recovery/monitor tests
pass; actual tiny-Qwen adapter adoption, candidate Ruff and root Ruff pass.
The full suite closes1050 passed/four optional skips (5341s); repository Ruff
and the separate actual tiny-Qwen tensor gate pass. Exact-source acceptance is
closed. The public controller launches the new15-job workflow at17:15UTC,
run `20261211-position-loss-r1`. QA, targets and initial assessment close; all384
common-initial records reproduce prior tokens, physical geometry and scores
(dev231/256, retention94/128). These are shared panels, not independent evidence.
All15 position-loss core jobs close: both matched full8B1000-update arms,
verified inference exports, six fresh native/causal profiles, three64-conversation
development oracles and the registered comparison. Actual8000 views/49747
supervised positions/3420 terminal anchors and scheduler exposure match. Both
successful full optimizer payloads retire after verified export; no hot optimizer
continuation is claimed.

| Fresh fixed outcome | Common initial | Uniform1000 | Later-slot1000 |
| --- | ---: | ---: | ---: |
| Native8 long |460/512|461/512|452/512|
| Same-backbone causal long |511/512|510/512|508/512|
| Native8 fresh short |177/240|176/240|176/240|
| Same-backbone causal fresh short |207/240|206/240|206/240|
| Native8 long sorting |21/64|25/64|17/64|

The primary weighted-minus-uniform effect is−1.7578pp,95% paired family-stratified
case interval[−4.1016,+0.3955]pp,14 gains/23 losses (5000 resamples). All five
registered retention guards pass; the+5pp practical criterion fails, no automatic
winner or seed replication follows. Native-versus-causal long gaps remain9.57pp
uniform and10.94pp weighted, with different inference compute/factorization.
One seed/arm and synthetic families do not establish hierarchy causality,
semantics, broad quality or speed. Short totals explicitly separate240 fresh and
16 reused code_add cases. Common initial is adapted a7cb, not original Qwen.

The full independent audit now passes4608 fresh native/causal records,192 oracle
records and192 paired free development records, all input/model/geometry/EOS
contracts, summaries and16 paired point/McNemar checks. It reads26.35MB/5056files
with no new inference or bootstrap resampling. Gold-prefix reference accuracy is
3385/3387/3381 of3404 positions; oracle-exact/free-reference-exact counts are
54/56/53 of64. Observed same-prefix mismatches are0/9703 positions; partial40
terminal views/profile show none. Reference equality is distinct from valid-code
correctness, and later error propagation remains possible. Late-slot reweighting
does not resolve this panel's within-block weaknesses.
[Independent oracle/case audit](block8_position_weight_oracle_audit_2026-12-12.md).
The seven-profile structured phase closed on December 19 with 452 audited
cases per profile. A December 15 host reboot interrupted profile 2 after 53 saved
cases. A later recovery was killed by the host OOM killer at15:30 UTC; all53
cached native files remain unchanged and all three attempts' charges are retained.
The separately budgeted full-model memory gate now passes: one cached case has
exact token parity, and the interrupted840-token case completes with21.125GB
peak reserved CUDA memory and98.511GB minimum available host RAM. The original
evaluation completed on attempt4, carrying every prior charge. That attempt used expandable
segments, a56GiB CUDA ceiling, a40GiB cgroup ceiling, no worker swap and an
independent12GiB host-reserve guard; there is no absolute hour cap.
The original169-file scientific executor stays frozen; new operational guard code
is tested separately. These transient services do not automatically resume after
another host reboot. Original Qwen's452 records pass an independent token, provenance,
geometry and static-score recount. Original whole-task successes are Sudoku 0/64, graph 0/64,
maze 0/64 and ConceptARC 0/86. ARC has 13/258 correct individual queries but no
task with all three correct. Both development copying controls fail, 0/2.
Decoded examples expose prose/formatting and horizon failures as well as wrong
constraints and maze alphabet loops. The completed matched outcomes appear in
the [structured control comparison](#structured-control-comparison).
[Original-control audit and interface diagnosis](block8_structured_original_control_2026-12-13.md).
[Memory failure, validated repair and operating procedure](block8_memory_recovery_2026-12-15.md).
[Closed language comparison](block8_position_weight_language_results_2026-12-12.md),
[shared endpoints](block8_position_weight_fixed_endpoints_2026-12-12.md),
[progress/inspected figures](block8_position_weight_confirmation_progress_2026-12-12.md).
[Researched conditional options](block8_conditional_objectives_2026-12-12.md)
inform the independent review and successor decision.
[Protocol/implementation](block8_position_weight_pilot.md).

The older167-file full suite closes33 failed/979 passed/four skipped:32 failures
expose added modules missing from exact resume registration, and one test checks
Torch in the wrong interpreter. The new loss is separate and historical
training.py is byte-identical. Explicit module registration/exact successor and
stronger child-process isolation checks fix these issues without weakening
unknown/core/diagnostic rejection. All failed/interrupted validation remains.

Fresh-language preparation now closes512 long/240 short plus16 explicitly reused
code_add holdouts, real tokenization and2560 isolated gold-code checks; no model
updates. All four structured suites remain mandatory alongside language/
retention. Earlier actual tokenizer admission excludes five whole ConceptARC
roots and retains86 test tasks/all258 queries; new endpoint admission is refrozen.
The public launcher locks the complete core-plus-structured workflow; a real
three-process software check verifies waiting, unblocked monitoring and no lock
clearing. Final admission observes213.82GB available against211.65GB for both
arms, including atomic recoveries, the first retained export and unchanged30GB
reserve. Additional lossless archival and byte-preserving zero-extent release
retain all failed/latest checkpoints and immutable outcomes; successful software
fixtures are archived with full byte/metadata comparison. Real per-arm memory/
staging admission and measured execution remain authoritative.

User-directed next phases: resolve within-block8, investigate/test any low
Sudoku/graph/maze/ConceptARC outcomes at8, then establish fresh16 training from
base Qwen with a fresh8 control and continue measured size scaling. No16 model
has started. [Scaling sequence](block_size_scaling_plan_2026-12-11.md).

<!-- /current-study-status -->

## Provisional successors during the latent-weight study — 2026-12-10

At15:38UTC the first arm is243/1000 and the low-weight arm has not started;
there is no current halfway quality comparison. Finish the fixed endpoints and
sealed confirmation before choosing. A useful fresh native8 gain with preserved
short/causal quality calls for matched seed replication before scaling. A
low-weight win that only offsets control regression is preservation rather than
improvement beyond common initial. An ambiguous effect calls for replication.
If causal quality stays strong but native8 does not improve, use all-block
correct-prefix and first-divergence diagnostics: later-slot prediction errors
could motivate one normalized position-weighted loss contrast; a verified
gold-prefix/free-generation gap could motivate a small supervised generated-
prefix contrast. Verify execution/head geometry first and do not repeat the
regressing on-policy-KL recipe unchanged. Shared native/causal/short degradation
instead motivates a preservation or rehearsal-mixture test. All are conditional
hypotheses retaining the hierarchy, with no change to the active experiment.

## Structured-reasoning evaluation research — 2026-12-10

At the user's explicit request, a separate agent researches additions while the
unchanged latent-weight study runs. Prioritize standard9x9 Sudoku plus short-answer
ProsQA-style graph reachability; later add mazes or graph coloring, then ConceptARC.
Retain a distinct general-language capability panel: the existing synthetic/code
tasks do not establish broad LLM equivalence. Published NCM Sudoku results use
whole-board refinement, unlike our irreversible eight-token blocks; any benefit
must be measured rather than transferred from that paper. The parent independently
checks the NCM Sudoku table/architecture and Coconut graph-search setup in the
original papers.

Use whole valid solutions/genuine EOS, root-level/symmetry-safe splits, declared
difficulty/length transfer and short-answer tasks that separate search from output
serialization. Compare native8, same-weights causal and original/matched-trained AR;
budget AR reasoning/search separately. A later matched hierarchy ablation is needed
for hierarchy-specific causality. Resolve dataset terms, actual token horizons,
power and finite preparation/model/work/storage budgets in a concrete future
protocol. No new dataset acquisition, solver/model evaluation, training, current
endpoint change or hierarchy removal occurs in this research assignment.
[Research report](block8_structured_evaluation_research_2026-12-10.md).

The user subsequently requests an adoption-ready implementation by the agent.
The separate Sudoku/graph/maze/ConceptARC workflow is now implemented with frozen
real data, static scorers, original-Qwen/experimental checkpoint profiles,
case-atomic recovery, full completion recount, tests and commands. Prepared data
contain914 records/592 source roots:240 train/72 dev/280 test roots. All160 pinned
official ConceptARC tasks retain three queries; four whole concept groups are
held out. Parent independently checks21 owned files/the167-file source inventory,
the25-test and focused-Ruff logs, closed preparation owner/failure carry, all914
reference scores, train-only336-record export, split roots and all160 official
cached task hashes/outputs (7.48MB/363 files,0.194s). These are software/data checks,
not model-quality results. [Implementation](block8_structured_evaluation_implementation_2026-12-10.md),
[commands](block8_structured_evaluation_workflow.md).

Full repository pytest/Ruff, actual tiny-Qwen adapter tests, actual-tokenizer
context/coverage admission and measured8B execution remain pending. Run the heavy
gates at GPU idle, carrying prior validation consumption. The user clarifies that
the next main intervention should still follow cumulative/current results, with
all four suites as additional standard measurements in that and future studies,
alongside relevant language/retention metrics. Compare original Qwen, appropriate
completed common-initial/current0.1/low0.01 native/causal profiles and new selected
candidates; an evaluation-only detour is not mandatory. The standing requirement
is recorded in AGENTS.md and [the standard](research_evaluation_standard.md).
Reused panels are tracking evidence, not fresh confirmation. Existing endpoints are not thereby
project-puzzle-trained; a separate training-data binding is available for matched
adaptation. Data/scoring are canvas-independent, while the current adapter
truthfully accepts physical8/all32 only. Current latent-weight data, endpoints
and evaluations remain unchanged; no new benchmark model call occurs yet.

## Objective diagnosis completed — 2026-12-10

Actual8B controller2203 completes18 batches/144 first/terminal views from80
existing fitting/dev/rehearsal groups, with unchanged parameter fingerprint and
no optimizer update. Independent closure verifies all raw metadata/summaries,
2251 work units/132357 source/8370 answer/5760 canvas positions and68.66GB peak
CUDA allocation. This is not an8B optimizer-restore or quality/speed result.

| Probe pool | Groups / batches | Weighted latent/native hierarchy norm | Latent/native hierarchy cosine | Combined hierarchy projection |
| --- | ---: | ---: | ---: | ---: |
| Long fitting | 32 / 8 | 49.78 | −0.0963 | −2.62 |
| Long development | 32 / 8 | 5.59 | −0.0863 | 0.64 |
| Short rehearsal | 16 / 2 | 728.16 | −0.0096 | −10.76 |

Projection is dot(combined,native)/norm(native)^2, computed per batch before the
median. Raw gradients precede AdamW/clipping/rounding and do not prove optimizer
harm. The very small fitted text losses inflate ratios. Default-training/eval-
Math top1 agrees on all930 positions (929 correct); middle blocks are absent.
This does not explain every free-generation error or establish later-slot
weighting. Select a controlled0.1-to0.01 latent-weight quality pilot preserving
all32/all16, with two matched1,000-update arms, fresh512-long/256-short tests,
all-block development oracle probes and a separate actual8B restore gate.
Storage admission/implementation/full tests remain prerequisites. Full findings,
limitations and preserved validation/launch failures are in the
[report](block8_objective_diagnostic_results_2026-12-10.md); the
[next protocol](block8_latent_weight_pilot.md) is prospective, not launched.

## Coverage scaling: confirmation error patterns — 2026-12-10

A bounded posthoc read of the two closed native confirmation evaluations finds
exactly twelve sorting gains and no sorting losses for broader versus replay,
offset by two new list-code syntax failures. All three replay code failures and
all five broader code failures are syntax errors rejected before execution;
these are not merely code-format penalties. Shared examples include duplicated
operators (`% %`) and duplicated/missing operands. The stored isolated outcomes
remain authoritative; the analysis does not execute candidate code.

Both arms produce32 parseable sorting lists. Replay preserves the correct input
multiset on2/32 and produces a nondecreasing list on7/32; broader reaches14/32
and21/32 respectively, with complete success1/32 versus13/32. Broader's nineteen
remaining sorting failures comprise eighteen wrong multisets and one correct
multiset in the wrong order. Correct item count improves30/32 to32/32.
This describes error structure, not an isolated architectural mechanism or a
justification for changing the frozen endpoints. Formal statistics and broader
causal controls remain pending.

Proof: `validation/confirmation-patterns.json` in the coverage root. One CPU-only
attempt reads9,548,629 bytes within32MiB/512-case/1MiB-output/60s caps. No model calls or
generated-code executions occur. A prior read-only shell inspection assumed a
nonexistent `score` key; that inspection error is preserved and corrected by
using the actual stored `code.status` fields.

## Coverage scaling: replay causal control closed — 2026-12-10

The replay checkpoint's same-backbone causal control closes and passes the
independent final-stage audit. It uses the exact exported replay parameters,
ordinary causal generation without hierarchy or KV cache, and no optimizer
updates or correction of native outputs.

| Replay checkpoint on fresh confirmation | Native8 | Causal | Cases |
| --- | ---: | ---: | ---: |
| Complete long answers | 222 | 254 | 256 |
| Complete code answers | 125 | 128 | 128 |
| Complete sorting answers | 1 | 30 | 32 |

Causal short retention is105/128 and all384 causal outputs reach genuine EOS.
The large long-answer gap is observed on the same fresh groups and same adapted
weights, with different inference paths/information and work. It motivates
investigating block generation; it does not isolate a mechanism, establish
architectural superiority/speed, or measure change from the unmeasured
common-initial AR control on this cohort.

The audit verifies full-context zero-hierarchy geometry, stored isolated-code
outcomes/strict scores, contracts/rosters, fingerprint/source/closed receipt and
exact14,848 work units,1,587,510 source positions,14,688 answer positions and
zero canvas positions. Work includes160 admitted code subprocesses. Its causal
branch passes first attempt under the same four-target/eight-attempt aggregate
CPU caps as native confirmation. The actual controller now runs `causal_expanded`.

Proof: `validation/final-evaluation-audits/causal_replay/completed-audit.json` in
the coverage root. A separate bounded completed-study verifier is prepared and
syntax-checked, but cannot execute until actual controller exit0, all four
case-stage proofs and registered comparison exist. It will independently
recompute five registered contrasts/25,000 bootstrap draws and reconcile closed
main/preparation receipts, source/artifact identities and resource ledgers.
Preparation of that verifier is not a completed-study proof.

## Coverage scaling: fresh native8 confirmation closed — 2026-12-10

Both native confirmation stages close and pass a new bounded independent CPU
audit of owning receipts/publications, sealed source, both fixed endpoints,
export fingerprints, case contracts/rosters, token decoding, strict scores,
genuine EOS, physical8/all32 geometry, summaries and exact charged work.

| Fresh confirmation, native8 | Replay1000 | Broader1000 | Cases |
| --- | ---: | ---: | ---: |
| Complete long answers | 222 | 232 | 256 |
| Complete code answers | 125 | 123 | 128 |
| Complete sorting answers | 1 | 13 | 32 |
| Genuine EOS | 256 | 256 | 256 |

The raw long gap is ten cases (+3.91pp), with a twelve-case net sorting gain
and two-case net code loss. Code unadmitted counts are3 versus5; preserve those
errors. These fresh conversations are paired across models, so the sample size
is256 logical groups, not512 independent groups. Formal paired intervals,
retention guards and the registered decision remain pending the comparison
stage after both causal controls. Do not pool these cases with reused development
or select a successor recipe yet.

Replay confirmation uses1,918 work units,211,109 source and14,344 answer/canvas
positions; broader uses1,915/210,978/14,336. Their completed single-attempt receipts
reconcile exactly to actual native calls plus admitted isolated code subprocesses.
No model/candidate code executes in the CPU audit. Its four declared targets
have two attempts each,256MiB reads/4MiB writes/300,000 metadata units/512 cases/
120s per attempt, with explicit eight-attempt aggregate caps. The two native
targets pass on their first attempts; causal targets remain unverified until
their closed receipts exist. Scientific source/settings remain unchanged.

The actual live controller has moved into `causal_replay`, followed by
`causal_expanded` and registered comparison. The completed native proofs are
`validation/final-evaluation-audits/confirm_replay/completed-audit.json` and
`validation/final-evaluation-audits/confirm_expanded/completed-audit.json` in the
coverage root. Auditor: `validation/audit_final_evaluation_stage.py`.

## Coverage scaling: both training arms closed; confirmation started — 2026-12-10

Both fixed1,000-update arms have completed owning receipts and independently
verified final exports. Broader final evaluation covers768 outputs on384
development/retention conversations at physical8/commit1 and native8. All768
reach genuine EOS, with case contracts, token decoding, strict scores,
full-context/no-cache geometry and all32 physical updates audited.

| Native8 complete-answer score | Initial | Replay1000 | Broader1000 | Cases |
| --- | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 222 | 231 | 256 |
| Fresh long code | 125 | 126 | 127 | 128 |
| Fresh long sorting | 0 | 2 | 8 | 32 |
| Short retention | 94 | 95 | 94 | 128 |

Broader-minus-replay long is nine cases (+3.52pp), comprising eleven gains/two
losses. Compared with initial it gains ten long cases with no losses. Since750,
list83's syntax failure recovers and four sorting cases improve while one
regresses, net+4 long; one short sorting case regresses. Short equals initial by
one gain/one loss, and is one below replay through one gain/two losses. These
are descriptive reused-development contrasts, not fresh primary confirmation or
training-seed uncertainty. All128 broader long functions pass the isolated tests;
the remaining strict code failure is formatting in clamp191.

The broader physical8/commit1 diagnostic reaches254/256 long,30/32 sorting and
107/128 short, versus replay246/22/102. Within broader, commit1 gains23 long and
13 short cases over native8 with no losses. The long gap is23 cases versus
replay's24: broader data improves both modes while a large commitment gap
remains. Commit1 still computes physical8/all32 and changes prefix refresh and
work, so this does not isolate a mechanism or establish speed. Same-backbone
causal controls are still pending on the new confirmation cohort.

Broader native8 sorting item-count/multiset/nondecreasing/complete counts are
31/9/24/8 out of32; commit1 has30/30/32/30. All cases parse. Of24 native8 sorting
failures,23 have the wrong value multiset and one has the right values in the
wrong order. Keep those outcomes and the fixed endpoint; no favorable interim
checkpoint or altered metric is selected.

Both arms match49,747 labels,3,420 EOS anchors,19,311 short and30,436 long label
exposures. Broader's full prefix, final case work and closed receipt reconcile to
47,485 work units,3,920,677 source positions,281,014 answer positions and245,520
canvas positions. Final evaluation contributes16,698 native calls and320 admitted
isolated code subprocesses. Its conservative write charge924,225,037,061 bytes
fits the unchanged1.2TB attempt cap. For951–1,000, label-weighted text CE is
0.004368513, latent loss0.5002604 and maximum pre-clip norm11.21112.

An independent CPU audit hashes all329 weight shards (16,501,813,920 bytes) and
tokenizer files, then streams all8,250,600,480 parameter values to reproduce
`a7cb142a4d3b483a95dca60599760acab0bc35557ba719a7bdea9a58610c999f`, exactly
the fingerprint evaluated at1,000. It constructs no model/optimizer or CUDA
restore. The closed-stage audit verifies sourcece8373, fixed selection, exact
work and retirement of11 successful recovery payloads with15,268 absence checks.
Manifests and retirement markers remain. Final parameters survive for inference
or a fresh-optimizer warm start; the retired optimizer state cannot resume.
Actual8B optimizer restore remains untested. Failed runs/configurations remain
unchanged, and full-study aggregate closure is still pending.

The live controller moves automatically into fresh confirmation, with actual
`confirm_replay` cases observed after both endpoints close. Next are broader
confirmation, both same-backbone causal controls and the registered paired
comparison. Do not select the successor experiment from development alone.

Proofs in the coverage root: `validation/expanded-step1000-audit.json`,
`validation/development-audits/expanded-step-001000/completed-audit.json`,
`validation/expanded1000-patterns.json`,
`validation/export-byte-audits/expanded/completed-audit.json` and
`validation/arm-closure-audits/expanded/completed-audit.json`. All four bounded
posthoc milestone attempts are now used; do not rerun those completed targets.

## Coverage scaling: actual first full target pass verified at900 — 2026-12-09

The completed900-update prefix passes its sealed draw/record/label/EOS,
objective/schedule/ETA, finite norm/all32-gate-gradient and exact-work audit.
A separate bounded CPU audit binds the actual metric-prefix bytes to that proof
and verifies supervision of all512 long conversations and all27,232 distinct
true long-answer positions. Minimum visits is1, maximum2;27,346 long labels have
contributed, with no missing position or unseen conversation. This verifies
training exposure, not learned correctness or algorithmic generalization. Keep
the remaining100 registered updates and fixed final endpoint.

Recovery900 publishes and passes its manifest/shard-size/full-optimizer metadata
audit;82.51GB across1,388 shards, with114.438GB free disk after publication.
No tensor rehash or actual8B optimizer restore is claimed. Latest quality remains
the audited750 result; no extra evaluation or scientific-setting change occurs.

Proofs in the coverage root: `validation/expanded-step900-audit.json`,
`validation/expanded-first-pass-step900.json` and
`validation/expanded-recovery900-metadata-audit.json`. The exposure-only audit
uses one declared20MiB-read/1MiB-write/100,000-unit/60s attempt and equal aggregate
caps, without model or generated-code execution.

## Coverage scaling: broader750 development — 2026-12-09

The full384-case broader750 native8 evaluation passes independent contract,
roster, tokenizer, strict-score, EOS and physical8/all32 geometry checks. The750
training prefix also passes, including completed250/500 evaluation work.

| Complete-answer score | Initial | Replay750 | Broader500 | Broader750 | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 222 | 224 | 227 | 256 |
| Fresh long code | 125 | 126 | 126 | 126 | 128 |
| Fresh long sorting | 0 | 2 | 2 | 5 | 32 |
| Short retention | 94 | 95 | 94 | 95 | 128 |

All384 broader outputs reach genuine EOS. Since500, four sorting cases become
correct and one regresses, net+3; one short sorting case recovers. All other
complete-correct flags remain unchanged. The remaining list-code syntax failure
and separate code-format failure persist. Broader-minus-replay long remains
five cases (+1.95pp): both arms added three long successes since500. Short now
matches replay's count through one gain/one loss. This is reused development,
not the fresh primary confirmation or measured seed repeatability.

Sorting item-count/multiset/nondecreasing/complete counts, each/32, change from
broader50029/2/14/2 to broader75027/5/22/5. All32 still parse. All27 remaining
sorting failures lack the correct value multiset; the ordering improvement alone
does not establish reliable sorting. Keep the fixed1,000 endpoint and sealed
confirmation. Native1 and causal endpoint controls remain unmeasured for this arm.

The750 prefix has37,307 true labels (14,504 short/22,803 long),2,568 EOS anchors
and6,000 native views. For701–750, label-weighted text CE is0.01022479, latent
loss0.4947918 and maximum pre-clip norm102.3193; the configured clipping path
applies, and all records remain finite. Recovery700 remains published and
metadata-verified. No scientific source, budget or training setting changes;
actual8B optimizer restore remains untested.

Proofs in the coverage root: `validation/expanded-step750-audit.json`,
`validation/development-audits/expanded-step-000750/completed-audit.json` and
`validation/expanded750-patterns.json`. The posthoc description uses the third
of four unchanged bounded milestone attempts. It rechecks all32 raw sorting
cases; other same-case contrasts derive from the validated common-initial score
contrasts. It executes no model or candidate code and selects no checkpoint.

## Coverage scaling: broader midpoint development — 2026-12-09

Broader500 completes its384-case native8 evaluation and published recovery500.
The independent case/contracts/tokenizer/EOS/geometry/strict-score audit, full
training-prefix audit and recovery metadata audit pass. No scientific source,
setting, scorer, endpoint or sealed confirmation changes.

| Complete-answer score | Initial | Replay500 | Broader250 | Broader500 | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 219 | 220 | 224 | 256 |
| Fresh long code | 125 | 124 | 123 | 126 | 128 |
| Fresh long sorting | 0 | 0 | 1 | 2 | 32 |
| Short retention | 94 | 96 | 93 | 94 | 128 |

All384 broader500 outputs reach genuine EOS. Relative to broader250, three of
the four list-code regressions recover; two new sorting cases pass while the
earlier sole sorting success regresses. This is five long gains/one loss, net+4;
one short sorting case also recovers. List83 still generates invalid `* * 5`
syntax. Long code has127 functional passes but126 strict complete passes, so one
additional formatting failure remains. No sandbox failure or metric relaxation
is involved.

Relative to initial, four long gains/one loss give+3/256 (+1.17pp). Relative to
replay500, six gains/one loss give+5/256 (+1.95pp), while short loses two cases.
The short count equals initial through two gains/two losses, not identical
case-level behavior. These are descriptive contrasts on reused development;
they are not the primary fresh confirmation or evidence of training-seed
repeatability. Preserve both fixed1,000 endpoints and next development750.

Posthoc sorting item-count/multiset/nondecreasing/complete counts, each/32, are
initial29/2/10/0, broader25030/3/11/1 and broader50029/2/14/2. All32 parse. More
outputs are ascending, while only two preserve the input multiset, and both of
those are fully correct. Most sorting failures still change the required values;
the small complete-score improvement does not establish reliable generalization.

The500 prefix has24,795 true labels (9,573 short/15,222 long),1,736 EOS anchors
and4,000 native views. Exact work before the current evaluation is14,155 units,
884,969 source positions,65,574 answer positions and47,984 canvas positions,
including completed250 evaluation work. For451–500, label-weighted text CE is
0.01363493, latent loss0.5090015 and max pre-clip norm21.58261. Recovery500 binds
all1,388 shard sizes/82.51GB and full8.25B optimizer descriptors to this prefix;
free disk is114.452GB after publication. No payload rehash or actual8B restore is
claimed. Training continues unchanged.

Proofs in the coverage root: `validation/expanded-step500-audit.json`,
`validation/development-audits/expanded-step-000500/completed-audit.json`,
`validation/expanded500-patterns.json` and
`validation/expanded-recovery500-metadata-audit.json`. The posthoc CPU description
uses the second of four declared milestone attempts within the unchanged caps,
without model or generated-code execution.

## Coverage scaling: first broader development evaluation — 2026-12-09

Broader250 completes its full384-case native8 development/short-retention
evaluation. Independent audit verifies all cases/contracts, local tokenizer
decoding, strict scores, genuine EOS, physical8/all32 full-context geometry and
aggregate summaries. This is an interim reused development panel, not the sealed
final confirmation. No broader coverage advantage is visible at this point.

| Complete-answer score | Initial | Replay250 | Broader250 | Cases |
| --- | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 221 | 220 | 256 |
| Fresh long code | 125 | 126 | 123 | 128 |
| Fresh long sorting | 0 | 0 | 1 | 32 |
| Short retention | 94 | 94 | 93 | 128 |

All384 broader outputs reach genuine EOS. Against initial, long gains are one
sorting, one branch and one clamp case, offset by four list-code losses. Three
of those generate invalid syntax; the fourth produces list unpacking of a scalar
and fails all eight isolated tests. These are recorded model errors, with no
sandbox failure or scoring relaxation. Relative to replay250, the broader arm
gains sorting/copy/clamp and loses the same four list cases. Its short score has
one gain/two losses against initial and one loss against replay250.

Posthoc sorting counts (item count16 / matching multiset / nondecreasing /
complete), each out of32, are initial29/2/10/0, replay25022/0/8/0 and broader250
30/3/11/1. All32 parse in each snapshot. The small formatting/ordering gains do
not establish reliable sorting or a coverage effect. Only part of the broader
block pool has been exposed at250; the guaranteed complete first visit is over
the fixed1,000-update bank. Preserve the full budget, all32 updates and eight-token
commitment. The next development check remains500, with final confirmation sealed.

The first250 training prefix also passes. Exposure is12,516 true labels,4,856
short/7,660 long and848 EOS anchors; exact work is6,000 units,331,952 source,
25,032 answer and16,000 physical canvas positions before this evaluation. The
201–250 label-weighted text CE is0.02576243, latent loss0.5425324 and maximum
pre-clip norm25.16063. Recovery200 remains published and metadata-verified.
All training settings and scientific source are unchanged; actual8B optimizer
restore remains untested.

Proofs in the coverage root: `validation/expanded-step250-audit.json`,
`validation/development-audits/expanded-step-000250/completed-audit.json` and
`validation/expanded250-patterns.json`. The last is posthoc CPU-only description,
with no model/generated-code execution and a declared one-attempt/milestone,
four-target aggregate,20MiB-read/1MiB-write/300,000-unit/60s-per-attempt allowance.

## Coverage scaling: broader arm step100 — 2026-12-09

The first100 completed optimizer updates pass the independent full-prefix audit:
all sealed draws/membership/hashes, true labels/EOS, objective, scheduler/ETA,
finite losses/norms/all32 gate gradients and exact work. Exposure is5,000 true
labels (1,967 short/3,033 long),332 EOS anchors and800 native views, matching the
paired bank. Work is2,400 units,131,452 source positions,10,000 answer positions
and6,400 physical canvas positions. For51–100, label-weighted text CE is0.02372531,
latent loss0.5478374, causal CE0.0005374168 and objective0.07856279; maximum
pre-clip norm31.75373. Changing training values/batches do not establish a quality
trend. The first broader quality check remains250.

Recovery100 publishes after actual shard-writing progress. Independent CPU
verification binds its sidecar/manifest digest, all1,388 shard sizes/82.51GB,
full8.25B parameter/moment dtype/shape/step descriptors, RNG descriptors,
scheduler and exact exposure to the audited prefix. Free disk is114.474GB after
publication. No tensor payload is rehashed or loaded and actual8B optimizer
restore remains untested. The verifier's historical phrase "earlier recovery10"
refers to the replay10 payload hash audit; expanded10 was metadata-only. Original
proof/source remain unchanged. A distinct v2 clarifies that scope for remaining
targets while retaining the exact one-attempt/target and18-target aggregate caps.

Proofs: `validation/expanded-step100-audit.json` and
`validation/expanded-recovery100-metadata-audit.json` in the coverage root.

## Coverage scaling: broader arm step50 — 2026-12-09

Broader training reaches50/1,000 updates. Its full prefix passes the independent
sealed-draw, membership/record-hash, true-label/EOS, objective, scheduler/ETA,
finite loss/norm/all32-gate-gradient and exact-work audit. Exposure matches
replay50 exactly:2,514 true labels,976 short/1,538 long,165 EOS anchors and400
native views. Work is1,200 units,65,244 source positions,5,028 answer positions
and3,200 physical canvas positions. Published recovery10 remains available.

Label-weighted text CE is0.01874946, latent loss0.5622909, causal CE0.00003987761
and objective0.07498254; the maximum pre-clip norm is28.6194. Replay's first50
text CE was0.0001391985 on repeated problems. The broader arm sees new problem
values, so that loss difference does not establish worse generalization or a
training defect. No new broader-arm quality result exists before scheduled250
development. Step50's observed mean38.1064s includes the first checkpoint's
overhead and estimates about10h3m of remaining optimizer work; final evaluation
and future checkpoint overhead can change this estimate. No clock limit or
training recipe is changed. Proof: `validation/expanded-step50-audit.json`.

## Coverage scaling: broader arm first recovery — 2026-12-09

The broader arm publishes its first full recovery at10 completed updates. An
independent bounded CPU metadata audit verifies the published manifest digest,
all1,388 shard sizes (82,508,452,341 bytes),8,250,600,480 parameter/moment shape,
dtype and step descriptors, the sealed plan/draw/target identities, scheduler,
true-label/EOS exposure and all ten finite loss/32-gate-gradient records. It reads
11,656,564 metadata bytes; it does not rehash tensor payloads, materialize the
model/optimizer, or demonstrate an actual8B restore. Both attempts are bounded
at64MiB reads/1MiB writes/4,096 shard stats/50,000 metadata nodes/120s each, with
explicit two-attempt aggregate caps. Only the first attempt is used and passes.
Training continues unchanged; new broader-arm quality remains unmeasured.
Proof: `validation/expanded-recovery10-metadata-audit.json` in the coverage root.

## Coverage scaling: replay closed; broader arm launched — 2026-12-09

The replay1,000-update stage has its completed owning receipt and immutable
publication. Independent closure verifies sourcece8373, fixed endpoint selection,
49,747 labels/3,420 EOS anchors, all earlier score/prefix proofs and exact final
work:47,485 units,3,919,779 source positions,280,982 answer positions and245,488
physical canvas positions. Final evaluation adds16,691 native calls and320
admitted isolated eight-test subprocesses to the pre-evaluation counter. Its
conservative write charge is924,225,027,000 bytes within the1.2TB attempt cap.

All329 export weight shards (16,501,813,920 bytes) and tokenizer files pass a
separate CPU hash audit. Streaming all8,250,600,480 parameter values reproduces
`1fb8bff6d7c4004d22e0290d0a07cb899bde86b439b186178720a4ad54c7f100`, exactly
the fingerprint evaluated at1,000. No full model/optimizer is constructed and no
CUDA restore is executed by the auditor. All11 successful recovery payload sets
(10,100,…,1,000) are retired only after the verified export, with15,268 absent-file
checks and immutable retirement markers/manifests retained. Final parameters
survive; the retired replay optimizer state cannot resume.

The first closure checker expected the base runner's `executor_sha256` field;
the actual diagnostic runner records `source`. Its source/failure are retained.
A distinct second checker verifies the exact recorded source against the sealed
executor and passes within the original two-attempt/64MiB-per-attempt allowance.
No training, model, plan, scoring or outcome changes occur.

The controller automatically starts the broader512-problem arm after closure.
Actual admission passes with196,996,255,744 free disk bytes,165,079,118,464 bytes of
additional staging and the unchanged30GB floor; minimum declared training memory
107,007,205,760 fits effective capacity121,348,136,960. These are admission
observations, not a new peak-memory or optimizer-restore measurement. The common
initial EF fingerprint and fresh optimizer are observed, and actual updates with
finite losses/32-gate gradients have started. No favorable replay checkpoint or
recipe is selected; both fixed endpoints and fresh confirmation remain required.

Proofs in the coverage root: `validation/export-byte-audits/replay/completed-audit.json`,
`validation/arm-closure-audits/replay/completed-audit.json` and the expanded
attempt's `training-admission.json`. Use `audit_arm_closure_v2.py` for the other
arm; do not rerun the completed replay checks.

## Coverage scaling: final replay development, publication pending — 2026-12-09

The fixed1,000-update replay endpoint completes its768-output evaluation on384
conversations, with both physical8/commit1 and native8. All case identities,
contracts, tokenizer decoding, strict scores, EOS, actual full-context call/
physical8/all32 geometry and summaries pass independent audit. The model stage
still awaits final recovery/export and its closed owning receipt.

| Complete-answer score | Initial native8 | Final native8 | Final physical8/commit1 | Cases |
| --- | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 222 | 246 | 256 |
| Fresh long code | 125 | 126 | 128 | 128 |
| Fresh long copying | 32 | 31 | 32 | 32 |
| Fresh long JSON | 32 | 31 | 32 | 32 |
| Fresh long sorting | 0 | 2 | 22 | 32 |
| Short retention | 94 | 95 | 102 | 128 |
| Genuine EOS | 384 | 384 | 384 | 384 |

Native8 retains the exact same384 complete-correct flags as750, although29 token
predictions change. Its initial contrast remains three long gains/two losses and
three short gains/two losses, net+1 per panel. The final250 updates do not add a
complete-answer gain on this development set. These observed panels do not
establish a population or training-seed effect, and are not the sealed coverage
confirmation.

Physical8/commit1 gains24 long cases without losses versus native8:20 sorting,
two clamp, one copying and one JSON. Short gives native8 four JSON gains but11
losses across arithmetic, sorting and reversal, net−7. Prefix refresh and more
proposal work change together; this does not isolate a mechanism or establish
speed, and smaller commitment is diagnostic rather than the target behavior.

Posthoc native8 sorting has31 correct item counts, three correct multisets, six
nondecreasing outputs and two complete answers out of32, versus initial
29/two/ten/zero. Commit1 has25/23/30/22 respectively. Thirty native8 sorting cases
still fail despite genuine stopping. Preserve the hierarchy, fixed endpoints and
fresh final confirmation; the broader-data contrast remains pending.

Proofs: `validation/development-audits/replay-step-001000/completed-audit.json`
and `validation/replay1000-patterns.json` under the coverage root. CPU analysis
executes neither a model nor generated code. Parameter export/retirement and
closed receipt need separate verification before declaring this arm closed.

## Coverage scaling: replay optimizer endpoint, evaluation pending — 2026-12-09

Replay completes the fixed1,000 optimizer updates. Independent prefix audit verifies
all draw/group/record identities, true lengths/EOS, finite losses/full-backbone
norms/32-gate gradients, scheduler and exact charged work, including preceding
250/500/750 development. Actual exposure matches the sealed full bank:49,747
labels (19,311 short/30,436 long),3,420 terminal anchors and8,000 native views.

The final768-case development/retention evaluation measures both physical8/commit1
and native8 before final recovery/export/publication. The stage is still running;
optimizer completion alone does not prove stage closure or a final quality score.
Latest audited native8 quality is still750:222/256 long,95/128 short and2/32
sorting. Recovery900 remains available during evaluation. The broader arm and
sealed confirmations remain pending. Proof: `validation/replay-step1000-audit.json`
in the coverage root.

## Coverage scaling: replay750 development — 2026-12-09

All750 optimizer updates and384 development cases pass independent draw/group/
record, true-label/EOS, finite loss/gradient/32-gate, schedule/work, output-contract,
decode, strict-score and physical8/all32 geometry audits. Exposure is37,307 labels
(14,504 short/22,803 long),2,568 EOS anchors and6,000 native views. Recovery700
remains available; no750 checkpoint is scheduled. Training continues toward the
fixed1,000 endpoint before the broader arm.

| Complete-answer score | Initial | Replay250 | Replay500 | Replay750 | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 221 | 219 | 222 | 256 |
| Fresh long code | 125 | 126 | 124 | 126 | 128 |
| Fresh long copying | 32 | 31 | 31 | 31 | 32 |
| Fresh long JSON | 32 | 32 | 32 | 31 | 32 |
| Fresh long sorting | 0 | 0 | 0 | 2 | 32 |
| Short retention | 94 | 94 | 96 | 95 | 128 |
| Genuine EOS | 384 | 384 | 384 | 384 | 384 |

Relative to initial, long gains sorting49/50 and branch93, while losing copying53
and JSON73: net+1. Relative to500, the branch syntax and list-code test failures
recover and two sorting cases improve, offset by the new JSON loss: net+3. Short
has three gains/two losses versus initial, net+1; versus500 it gains subtraction4
and loses two sorting cases, net−1. Case changes are not monotonic and do not
justify selecting an interim checkpoint.

Posthoc long sorting now has30/32 correct item counts, four correct multisets,
ten nondecreasing outputs and two complete-correct answers, versus initial
29/two/ten/zero. Thirty sorting cases still fail. The new successes show that the
500-step null did not establish a ceiling; the modest net gains and regressions
still leave the pending coverage contrast unresolved. Keep both fixed endpoints
and sealed confirmation. Endpoint same-backbone AR controls measure a native/AR
gap at those weights; longitudinal backbone change would require a matched
common-initialization AR control on this same cohort/execution policy. Do not
infer that change from the earlier different-cohort FP32 diagnostic.

Proofs in the coverage root: `validation/replay-step750-audit.json`,
`validation/development-audits/replay-step-000750/completed-audit.json` and
`validation/replay750-patterns.json`. CPU analysis checks stored isolated outcomes
without executing generated code or changing model/scorer/outcomes.

## Coverage scaling: replay500 development — 2026-12-09

Replay is halfway through its fixed1,000 updates; broader training has not started.
All500 optimizer updates and384 development cases pass independent identity,
true-label/EOS, finite loss/gradient/32-gate, schedule/work, decoder, strict-score,
roster and physical8/all32 geometry audits. Optimizer exposure is24,795 labels
(9,573 short/15,222 long),1,736 EOS anchors and4,000 native views.

| Complete-answer score | Initial | Replay250 | Replay500 | Cases |
| --- | ---: | ---: | ---: | ---: |
| Fresh long | 221 | 221 | 219 | 256 |
| Fresh long code | 125 | 126 | 124 | 128 |
| Fresh long copying | 32 | 31 | 31 | 32 |
| Fresh long sorting | 0 | 0 | 0 | 32 |
| Short retention | 94 | 94 | 96 | 128 |
| Genuine EOS | 384 | 384 | 384 | 384 |

Relative to initial, long has zero gains/two losses: copying53 and list-code81.
The latter now passes only1/8 isolated tests. The branch93 code that improved at250
returns to its original syntax error at500. Short has two gains/no losses, both
sorting; its two250 losses recover. Long functional-code passes125/128 versus
initial126, while strict code passes124 versus125. These are paired descriptive
development changes, not a seed-level conclusion or a pooled panel score.

Posthoc long sorting has27/32 correct item counts versus29 initially/22 at250,
zero correct multisets versus2/0, and6 nondecreasing outputs versus10/8. All32
are parseable but none is complete-correct. Genuine stopping is preserved, while
sorting/value preservation and a few code/copy cases remain problematic. More
replay has no fresh-long benefit at this look; the pending broader-data contrast
and both fixed endpoints are still required. Keep the hierarchy and recipe fixed;
do not select an interim checkpoint or infer an architecture ceiling.

Proofs in the coverage root: `validation/replay-step500-audit.json`,
`validation/development-audits/replay-step-000500/completed-audit.json`, and
`validation/replay500-patterns.json`. No generated code is executed by the CPU
analysis. Checkpoint500 subsequently commits and training continues. Its bounded
metadata audit verifies all1,388 shard lengths (82.51GB), full8.25B moment
metadata, scheduler/exposure and RNG draw count. It does not rehash payloads or
execute an8B restore. Proof: `validation/replay-recovery500-metadata-audit.json`.

## Coverage scaling: later training milestones — 2026-12-09

All listed prefixes pass sealed draw/group/record, true label/EOS, schedule,
finite loss/full-backbone gradient norm/32-gate-gradient and exact-work audits,
including earlier completed development calls and admitted code checks. Losses
below are label-weighted over the preceding50 updates; the norm is the largest
pre-clip norm in that window. Changing batches do not establish a quality trend.
Full proofs are `validation/<arm>-step<step>-audit.json` in the coverage root.
Published intermediate recoveries additionally have pointer/manifest, all shard-size,
schedule/exposure and full-optimizer metadata checks under
`validation/<arm>-recovery<step>-metadata-audit.json`. These do not rehash payloads
or execute an8B restore. Replay recovery900 had131.019GB free disk at its audit;
that arm has since closed and retired successful optimizer payloads after export.
The earlier replay10 proof separately rehashed all shards.

| Arm | Update | Labels, cumulative | EOS anchors | Window text CE | Window latent loss | Max norm | Published recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 350 | 17,410 | 1,201 | 0.02539406 | 0.5226907 | 20.0696 | 300 |
| Replay | 400 | 19,870 | 1,381 | 0.02128018 | 0.4998237 | 20.57929 | 400 |
| Replay | 450 | 22,290 | 1,563 | 0.019983 | 0.5226518 | 37.97878 | 400 |
| Replay | 500 | 24,795 | 1,736 | 0.009957605 | 0.5031189 | 21.08416 | 500 |
| Replay | 550 | 27,299 | 1,900 | 0.003562338 | 0.5053985 | 15.51919 | 500 |
| Replay | 600 | 29,783 | 2,070 | 0.009923888 | 0.4937393 | 34.45465 | 600 |
| Replay | 650 | 32,251 | 2,240 | 0.01312877 | 0.4882625 | 28.9568 | 600 |
| Replay | 700 | 34,777 | 2,400 | 0.003799784 | 0.4935183 | 16.54848 | 700 |
| Replay | 750 | 37,307 | 2,568 | 0.008223923 | 0.4887553 | 29.09817 | 700 |
| Replay | 800 | 39,777 | 2,742 | 0.008578463 | 0.5059309 | 27.98365 | 800 |
| Replay | 850 | 42,254 | 2,912 | 0.002313053 | 0.4920356 | 41.97802 | 800 |
| Replay | 900 | 44,711 | 3,082 | 0.0002049892 | 0.4876686 | 2.734387 | 900 |
| Replay | 950 | 47,238 | 3,249 | 4.715424e-05 | 0.4910521 | 0.3723903 | 900 |
| Replay | 1,000 | 49,747 | 3,420 | 1.846587e-05 | 0.4933007 | 0.2178624 | retired after verified export |
| Expanded | 50 | 2,514 | 165 | 0.01874946 | 0.5622909 | 28.6194 | 10 |
| Expanded | 100 | 5,000 | 332 | 0.02372531 | 0.5478374 | 31.75373 | 100 |
| Expanded | 150 | 7,523 | 506 | 0.01862463 | 0.5539774 | 25.58353 | 100 |
| Expanded | 200 | 10,047 | 673 | 0.03755741 | 0.5291008 | 30.50481 | 200 |
| Expanded | 250 | 12,516 | 848 | 0.02576243 | 0.5425324 | 25.16063 | 200 |
| Expanded | 300 | 14,956 | 1,016 | 0.02138804 | 0.5247949 | 81.46434 | 300 |
| Expanded | 350 | 17,410 | 1,201 | 0.02243088 | 0.5261891 | 58.02175 | 300 |
| Expanded | 400 | 19,870 | 1,381 | 0.02622069 | 0.5027919 | 45.05586 | 400 |
| Expanded | 450 | 22,290 | 1,563 | 0.01675265 | 0.5267266 | 126.2279 | 400 |
| Expanded | 500 | 24,795 | 1,736 | 0.01363493 | 0.5090015 | 21.58261 | 500 |
| Expanded | 550 | 27,299 | 1,900 | 0.02999395 | 0.5118955 | 28.18113 | 500 |
| Expanded | 600 | 29,783 | 2,070 | 0.007522156 | 0.4975491 | 26.68282 | 600 |
| Expanded | 650 | 32,251 | 2,240 | 0.006222982 | 0.4937602 | 57.3413 | 600 |
| Expanded | 700 | 34,777 | 2,400 | 0.0163464 | 0.497804 | 66.01026 | 700 |
| Expanded | 750 | 37,307 | 2,568 | 0.01022479 | 0.4947918 | 102.3193 | 700 |
| Expanded | 800 | 39,777 | 2,742 | 0.001961556 | 0.5124494 | 12.2335 | 800 |
| Expanded | 850 | 42,254 | 2,912 | 0.006129304 | 0.4953877 | 18.82819 | 800 |
| Expanded | 900 | 44,711 | 3,082 | 0.0175888 | 0.4934894 | 46.37921 | 900 |
| Expanded | 950 | 47,238 | 3,249 | 0.007160088 | 0.4956132 | 8.132093 | 900 |
| Expanded | 1,000 | 49,747 | 3,420 | 0.004368513 | 0.5002604 | 11.21112 | retired after verified export |

Broader step270 records a pre-clip norm81.46434, text CE0.4481875 and causal
CE0.07004061. The existing gradient clipping path is applied before optimization;
all subsequent records through300 remain finite. No specific draw is identified
as its isolated cause and no training setting is changed. The300 prefix includes
the completed250 development work:2,155 additional units,221,952 source positions
and15,984 answer/canvas positions, including admitted isolated code subprocesses.
Recovery300 passes the published manifest/shard-size/full-moment metadata audit;
free disk is114.463GB. No payload rehash or actual8B restore is claimed.

## Coverage scaling: first300 replay updates — 2026-12-09

Replay reaches300/1,000. All300 sealed draws, true labels/EOS, scheduler rates,
finite losses/full-backbone gradient norms/32 gate gradients and exact work
counters pass audit. Exposure is14,956 labels (5,767 short/9,189 long),1,016 EOS
anchors and2,400 native views. Checkpoint300 is writing; recovery200 remains
published until commit. Latest quality remains the audited250 result:221/256 long,
94/128 short and0/32 long sorting; next dev500, expanded arm pending.

For251–300, label-weighted text CE0.0237433, latent loss0.520782 and objective
0.0764864; median batch CE0.00000874, maximum CE0.376110 and maximum pre-clip
norm26.0836. Step300 CE/norm0.000198504/0.0838790. These changing batches do not
establish a quality trend. The CPU work audit now includes the preceding dev:
1,993 native calls plus160 admitted eight-test code subprocesses,2,153 additional
work units/221,329 source positions/15,944 answer and canvas positions. This
matches an actual post-dev optimizer event and the exact300 counter; no charge
is omitted or changed. Each isolated subprocess is one work unit, not eight.

The reusable prefix auditor retains each milestone's two-attempt caps and adds a
40-target/80-attempt aggregate bound (5GiB artifact reads,160MiB writes and4M
metadata units), carrying earlier markers. The intermediate-recovery metadata
checker has18 one-attempt targets for both arms'100..900 recoveries, including
prior100/200 checks. Final successful optimizer retirement is a separate closure
claim. These are read-only analysis tools; model/source/plan/scoring stay fixed.
Proof: `validation/replay-step300-audit.json`, with additional accounting evidence
in `validation/replay250-evaluation-work-audit.json`, under the coverage root.

Recovery300 subsequently commits and training continues. Its independent metadata
audit checks published digest/identity, all1,388 shard lengths (82.51GB), full
8.25B moment shapes/steps, scheduler/exposure and private-rounding count. Payload
hashes are not recomputed and no8B restore is executed. Free disk131.072GB.
Proof: `validation/replay-recovery300-metadata-audit.json`.

## Coverage scaling: replay250 development — 2026-12-09

All250 optimizer updates and384 newly generated development/retention cases pass
independent audits of draw identities, true labels/EOS, finite losses/gradients,
all32 gate gradients, schedule/charged work, output contracts, local-tokenizer
decoding, strict scores and uncached physical8/all32 proposal geometry. Exposure
is12,516 labels (4,856 short/7,660 long),848 EOS anchors and2,000 native views.

| Measured complete-answer score | Initial | Replay250 | Cases |
| --- | ---: | ---: | ---: |
| Fresh long | 221 | 221 | 256 |
| Fresh long code | 125 | 126 | 128 |
| Fresh long copying | 32 | 31 | 32 |
| Fresh long sorting | 0 | 0 | 32 |
| Short retention | 94 | 94 | 128 |
| Genuine EOS | 384 | 384 | 384 |

One branch-code gain (`scaling-dev-code_branch-93`) offsets one copying loss
(`scaling-dev-copy32-53`). Short retention swaps two gains for two losses, all
sorting. Native long code functional-test passes rise126→127, while strict code
passes rise125→126. Exact-reference matches fall213→210 despite unchanged long
complete-correct count, reflecting distinct scoring criteria.

Posthoc sorting structure is worse on this panel: correct item counts29→22/32,
correct multisets2→0 and nondecreasing lists10→8. All32 outputs are parseable and
none is completely correct. These are descriptive auxiliary observations and
first lexical divergence positions, not new correct-prefix probes or an isolated
mechanism. Replay has no net complete-answer gain at this first check. It does
not decide the pending128-versus512 coverage contrast or justify changing fixed
endpoints. Both arms still run1,000 updates before fresh sealed confirmation.
The same uncached BF16 contract is used throughout; do not pool with the FP32
four-mode diagnostic.

Proofs under `runs/block8_coverage_scaling/20261209-coverage512-r1/validation`:
`replay-step250-audit.json`,
`development-audits/replay-step-000250/completed-audit.json` and
`replay250-patterns.json`. Stored isolated-code outcomes were checked without
executing generated code. The reusable CPU auditor's initial per-token vocabulary
query hit its120s cap; a distinct version caches the same vocabulary size and
passes within the unchanged two-attempt allowance, with original source/failure
preserved. No model, plan, case, scorer or outcome changed.

## Coverage scaling: first200 replay updates — 2026-12-09

Replay reaches200/1,000, with expanded pending and first continuation dev at250.
Independent audit verifies200 sealed draw lists, training membership/record hashes,
true label/EOS counts, schedule, exact charged work and finite losses,
full-backbone gradient norms and32 gate gradients/update. Exposure is10,047 labels
(3,909 short/6,138 long),673 EOS anchors and1,600 native views. Checkpoint200 is
writing; recovery100 remains the published resume point until commit.

For151–200, label-weighted text CE is0.0174520, latent loss0.522406 and objective
0.0697591. Median batch CE is0.00002237, maximum CE0.315281 and maximum pre-clip
norm24.2437; step200 CE/norm are0.0490714/5.70220. All values remain finite. These
changing batches provide no unseen-quality result or basis for changing the fixed
recipe. Proof: `validation/replay-step200-audit.json` in the coverage-scaling root.

Checkpoint200 subsequently commits and training resumes beyond200. Metadata audit
checks its published digest/identity, all1,388 shard sizes (82.51GB), all8.25B
moment shapes/steps, scheduler/exposure and private-rounding count. It does not
rehash tensor payloads or test an8B restore. Free disk131.096GB. Proof:
`validation/replay-recovery200-metadata-audit.json` in the same root.

## Coverage scaling: first150 replay updates — 2026-12-09

Replay reaches150/1,000; broader training remains pending and the first
continuation dev evaluation is at250. The first150 sealed draws, training group/
record identities, true labels/EOS, scheduler/charged work and finite losses,
full-backbone gradient norms and all32 gate gradients pass independent audit.
Exposure is7,523 labels (2,945 short/4,578 long),506 EOS anchors and1,200 native
views. Checkpoint100 remains published; actual8B restore is still untested.

For101–150, label-weighted text CE is0.0225818 and latent loss0.551774; median
batch CE0.00000988, maximum CE0.225180 and maximum pre-clip gradient norm28.9223.
Step150 CE is0.00001995 and norm0.071828. Rare spikes continue; all remain finite.
There is no new unseen-quality result and these changing batches do not establish
a loss trend or justify changing the fixed study. Proof:
`runs/block8_coverage_scaling/20261209-coverage512-r1/validation/replay-step150-audit.json`.

## Coverage scaling: first100 replay updates — 2026-12-09

Replay reaches100/1,000 updates, before the first dev check at250; expanded is
pending. Independent audit verifies all100 draw lists, training membership/record
hashes, actual lengths/EOS, exact scheduler/charged work and finite losses,
full-backbone gradient norms and32 gate gradients per update. Exposure is5,000
labels (1,967 short/3,033 long),332 EOS anchors and800 native views.

Label-weighted text CE is0.0001392 for1–50 and0.0275807 for51–100; median batch CE
is0.00000674 and0.00000288 respectively. The latter window includes isolated
spikes, notably text CE1.00342 at55 and maximum pre-clip gradient norm68.2244 at60.
Step100 text CE returns to0.000000504 with norm0.066665. Aggregate metrics cannot
attribute a spike to one draw in an eight-view batch. All values remain finite;
these observations do not establish divergence or improved unseen accuracy.
Checkpoint100 is writing; the independently verified step10 recovery remains the
published resume point until atomic commit. Source, objectives, caps and endpoint
selection are unchanged. Proof: `validation/replay-step100-audit.json` under the
coverage-scaling root.

Checkpoint100 subsequently committed and training resumed beyond100. A separate
bounded metadata audit verifies its sidecar/manifest identity, all1,388 shard
lengths (82.51GB), all8.25B moment shapes/steps, schedule, exposure and rounding
count. It does not rehash tensor payloads or execute an8B restore. Free disk is
131.10GB at this check. Proof: `validation/replay-recovery100-metadata-audit.json`.

## Coverage scaling: first50 replay updates — 2026-12-09

Replay completed50/1,000 optimizer updates; the broader arm is pending. All50
sealed draw lists, record hashes/training membership, true label/EOS counts,
scheduler rates, charged work, finite losses/full-backbone gradient norms and32
finite gate gradients per update are audited. Actual exposure is2,514 supervised
positions (976 short/1,538 long),165 EOS anchors and400 native views. Label-weighted
text CE is0.000139198, latent loss0.563637 and objective0.0565041. This replay bank
was already fit at initialization; low CE is not evidence of new generalization.
The first new development evaluation remains scheduled at250.

All1,664 frozen target tensors/59,878 positions and384 initial evaluation cases
have independent audits. Initial native8 scores221/256 fresh long and94/128 short,
with genuine EOS on384/384; these are a new cohort/uncached-BF16 execution contract,
not pooled with the completed FP32 diagnostic. The step10 full8B recovery writes
82,508,452,341 bytes in1,388 verified shards, with all8,250,600,480 parameter moments,
schedule/RNG/exposure metadata checked. An actual8B restore remains untested.

The first step50 CPU verifier incorrectly assumed a timing estimate exists before
update10. That failure/script are retained. The second verifier accepts the
specified pending state and verifies the exact ten-step refresh schedule, within
the original two-attempt/128MiB aggregate artifact-read allowance. No training
source, outcome, model call or sealed plan changed. Proofs are under
`runs/block8_coverage_scaling/20261209-coverage512-r1/validation`, notably
`replay-step50-audit.json` and `replay-recovery10-audit.json`.

## Completed four-mode FP32 diagnostic — 2026-12-09

| Cohort | Native8 | Physical8/commit1 | Adapted AR | Original AR | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-in long | 128 | 128 | 128 | 127 | 128 |
| Fresh canonical long | 220 | 247 | 247 | 253 | 256 |
| Paired new wording | 217 | 245 | 244 | 239 | 256 |
| Fresh short | 99 | 112 | 115 | 99 | 128 |

All modes have genuine EOS throughout. Native8 loses27 canonical long cases to
both same-weight controls, with no gains. Its fresh sorting is0/32 despite16/16
held-in sorting. Native correct-prefix sorting accuracy declines from100% in
slot1 to82.81% in slot8; all36 strict canonical failures already have an oracle
error. These measurements favor full-block generalization as the next target.
Adapted AR's canonical comparison with original is−2.34pp[−4.69,+0.39]; this
neither proves equivalence nor supports broad backbone collapse. Native1 also
changes prefix refresh and work. The two long wording cohorts are paired256
problems, not512 independent ones; case intervals exclude seed uncertainty.

The [full report](block8_commitment_diagnostic_results_2026-12-09.md) retains
all outcomes, family/slot observations, numerical admission and closed budgets.
The [selected next pilot](block8_coverage_scaling_pilot.md) tests fourfold unique
problem coverage under the same eight-token/all32 objective. It is now implemented, fully tested and launched;
see the current status above. Historical interim snapshots
below describe earlier states and do not override this completed result.

## Frozen FP32 diagnostic: three completed modes, interim

| Cohort | Native8 correct | Native physical8/commit1 correct | Original Qwen AR correct | Cases |
| --- | ---: | ---: | ---: | ---: |
| Held-in long | 128 | 128 | 127 | 128 |
| Fresh long, canonical wording | 220 | 247 | 253 | 256 |
| Paired fresh long, new wording | 217 | 245 | 239 | 256 |
| Fresh short | 99 | 112 | 99 | 128 |

All three modes reach genuine EOS on all768 answers. Native8's complete held-in fit
coexists with fresh-instance errors; this is evidence of fit on the actual128
long training cases, not broad generalization. Different backbone weights and
decoding paths still confound its original-AR contrast. Native1 retains physical8
and all32 updates while improving fresh canonical/new-wording counts by27/28.
Its prefix refresh and additional proposal work change together; this does not
isolate a mechanism or establish speed. Fresh canonical sorting is0/32 at native8
and23/32 at commit1, despite16/16 held-in sorting at both policies. The same
adapted backbone's causal AR remains required before choosing an intervention.
Paired wording reuses256 problems; the768 rows are512 logical groups, not768
independent problems. Preserve strict format, functional-test and EOS criteria.

Independent completed-mode checks verify all case contracts, token decoding,
source/execution fingerprints, strict score logic, reference labels, true tails,
native proposal geometry, all32-update runtime guards and exact-oracle/rollout
implication. Stored isolated test outcomes are checked without re-executing code.
Evidence under `runs/block8_commitment_diagnostic/20261208-four-mode-fp32-r3/validation`:
`completed-original-ar-audit.json`, `completed-native8-audit.json`,
`completed-native1-audit.json` and
`all96-fp32-parity-audit.json`. The registered primary native8-minus-adapted-AR
contrast and grouped bootstrap remain pending; do not choose a recipe from this
interim control comparison.

### Conditional next experiment, before the final control — 2026-12-09

Leading candidate: a matched continuation from the fixed expanded export, keeping
physical8/all32 and the same family mixture, comparing a broader bank of unique
problems against replay under equal supervised-token and optimizer budgets.
Sorting and clamp/boundary failures are diagnostic priorities; preserve short-task
retention and independent unseen values/wording. This is a provisional direction,
not a selected or launched training contract. Existing seed replications support
the value of coverage, while perfect held-in fit and fresh sorting failures make
generalization a more specific target than extending replay on its training loss.

The final same-backbone AR and registered correct-prefix/slot measurements can
change this priority. Strong adapted AR with native errors already on correct
prefixes favors a controlled block-objective/teacher-supervision ablation; weak
adapted AR relative to original favors a backbone-preservation ablation. Strong
correct-prefix native prediction followed by rollout failures favors a narrowly
controlled generated-prefix intervention, with regenerated valid targets and the
earlier harmful on-policy result retained. Wording errors shared across controls
favor template/input coverage. Isolate one factor in the selected pilot, retain
the hierarchy, and use fresh confirmation groups after selection; the current
diagnostic cohorts become development evidence. No choice until full registered
four-mode analysis. Related external evidence: [Blockwise SFT](https://arxiv.org/abs/2508.19529)
studies matching blockwise training/inference in diffusion models; it motivates
careful supervision controls but does not validate this hierarchy or prove that
its existing training alignment is defective.

## Seed replication: first completed pair

Historical snapshot after the first additional pair; the current status above
records the completed study. Pending/running statements below describe that
earlier point in the experiment.

[Full completed-pair report](block8_seed20261207_results_2026-12-07.md).
All ten jobs and independent panel/export/recovery/source/budget audits pass.
The same already observed256-conversation frozen replication test gives:

| Pair | Replay /256 | Expanded /256 | Difference |
| --- | ---: | ---: | ---: |
| Reference20261206/1729 | 210 | 224 | +5.47pp |
| New20261207/1730 | 203 | 223 | +7.81pp |
| New20261208/1731 | Pending | Pending | Pending |

New expanded gains20 and loses0, case interval[5.08,10.94]pp; its common650
retention guard passes. The larger paired effect accompanies a weaker replay
count, while expanded itself is one below the reference. Sorting remains1/32
versus original AR30/32; the native gap is29 sorting cases plus2 clamp cases.
Every test answer reaches genuine EOS. On separate dev cases, expanded commit1
scores251/256 versus225 at commit8, sorting27/32 versus3/32. This still computes
physical8/all32, changes prefix refresh and proposal work together, and is not a
causal mechanism or speed comparison. The final sampled CE does not resolve
complete-answer errors. Exact draw-bank exposure matches at46843 labels/4313EOS/
8000nativeviews per arm. Both final exports are verified; successful optimizer
retirement preserves parameter warm-start, not exact optimizer continuation.
Seed20261208 is running automatically. Complete it before the registered mean/
range/gate assessment; never pool reused conversations into independent cases.

## Second seed: weaker replay250

[Audited report and posthoc invariant investigation](block8_seed20261208_replay250_results_2026-12-07.md).
Seed20261208 replay250 scores184/256 long,107/128 code and88/128 short versus
reference209/124/91 and first additional seed207/121/90. All384 reach genuine EOS.
Compared with seed20261207, clamp loses11 net family successes, chain3 and copy9;
other long family totals match. Three short functions pass tests but duplicate the
closing fence and remain strictly incorrect. Every actual draw/exposure/scheduler
step/32 finite gradients and live recovery200 metadata/length checks pass; target
positions and all starting outputs match exactly. Clamp has896 label visits and
all115 unique training positions, so it was not absent from this prefix. Different
orders/global/private RNGs and interim draw prefixes co-vary; no isolated cause or
endpoint recovery is established. Preserve the result and fixed endpoint. This
secondary CPU-only check changes no training or scoring and adds no model run.

### Second replay500 recovery

[Audited halfway report](block8_seed20261208_replay500_results_2026-12-07.md).
The unchanged run reaches205/256 long,123/128 code and89/128 short, from184/107/88
at250. Twenty-four long gains and three losses yield+21; clamp rises17→29,
chain29→32 and copying21→26. Three short code-format failures and three short sort
cases improve; five arithmetic losses leave short net+1. Long sorting stays0/32,
and already incorrect JSON47 now repeats to the128-token cap, leaving383 EOS.
All cases and strict aggregates pass auditing. Preserve both the weaker earlier
snapshot and subsequent improvement; continue the fixed endpoint and last pair.

### Second replay750 plateau

[Audited750 report](block8_seed20261208_replay750_results_2026-12-07.md).
Long205/256 and code123/128 are unchanged since500: list27 improves while clamp48
regresses. Short89→90 combines three gains and two losses. Sorting remains0/32;
correct-length/ascending outputs fall19→18 and7→1, with no preserved multiset.
JSON47 remains censored, with383/384 genuine EOS. All case/aggregate/change audits
pass. Keep both the earlier recovery184→205 and this plateau; finish the fixed
endpoint and expanded arm before final paired/three-seed interpretation.

### Second replay fixed endpoint

[Completed third-arm report](block8_seed20261208_replay1000_results_2026-12-08.md).
Seed20261208 replay1000 scores208/256 long,124/128 code,0/32 sorting and91/128
short at commit8; physical8/commit1 reaches231/128/7/110. The other replay final
long scores are207/210 at commit8 and233/230 at commit1. The weaker184 at250 is
retained; full-bank development endpoints narrow to a3-case range after a25-case
intermediate spread. Final quarter gains copying41, JSON28 and clamp48 with no
long losses; JSON47 stays capped. All final cases, complete draws,32 finite gate
gradients, live full-state metadata/lengths, independent export integrity and
successful-arm closure pass. Optimizer payloads retire as registered; parameter
warm-start is preserved. Final expanded training has started from common650 with
fresh optimizer/1731. Complete its frozen paired test before the three-pair gate
or next-intervention selection; current comparisons are development, not that test.

## Seed replication: first interim result

[Full replay250 report](block8_seed20261207_replay250_results_2026-12-06.md).
All conditions below use the same dev/retention groups and physical eight-slot,
commit-eight inference. Starting targets and inference cases matched exactly.

| Snapshot | Long dev /256 | Code /128 | Sorting /32 | Short /128 |
| --- | ---: | ---: | ---: | ---: |
| Common650 initialization | 191 | 100 | 0 | 44 |
| Reference seed20261206, replay250 | 209 | 124 | 0 | 91 |
| New seed20261207, replay250 | 207 | 121 | 0 | 90 |

The new seed recovers much of the same narrow-task performance, with recurring
sorting, JSON item-count, code syntax and numerical-constant errors. Perfect EOS
and sampled text CE0.0000453 coexist with these content failures. Its short score
remains six below the original step20,000 prior's96. New/old250 prefixes have
11,703/11,752 labels; complete draw-bank equality holds at1,000, not these interim
looks. All384 new cases and stored isolated-test outcomes passed independent
hash/contract/roster/token/EOS/geometry/aggregate checks. Continue the registered
runs; this result neither measures expanded-data repeatability nor selects a new
recipe, seed or checkpoint.

### Halfway replay500

[Audited report and exact case changes](block8_seed20261207_replay500_results_2026-12-06.md).
New replay500 scores208/256 long,125/128 code and91/128 short, versus its250
scores207/121/90 and reference-seed500 at207/124/87. Four code fixes are offset
by two copy regressions and one JSON regression. Sorting remains0/32, with only
11 correct item counts and no preserved reference multiset; two code syntax
errors and the803-versus813 threshold error persist. All384 cases reach genuine
EOS. This limited net gain despite tiny sampled loss supports completing the
registered endpoints and assessing their coverage contrasts before choosing a
further intervention; it does not justify a longer run or best-checkpoint choice.

### Replay750

[Audited report and case changes](block8_seed20261207_replay750_results_2026-12-06.md).
The new seed reaches209/256 long,125/128 code and92/128 short, versus500 at
208/125/91. One copy case improves; short gains on linear/sorting are offset by
one division loss. Long sorting remains0/32. An already incorrect JSON case now
repeats subsequences to the128-token cap, reducing genuine EOS to383/384. The
same three code syntax/threshold errors persist. All cases and strict aggregates
pass auditing; the capped output remains preserved and incorrect. Continue the
registered endpoints; these small interim gains do not choose a best checkpoint
or establish the effect of expanded coverage.

### First replay endpoint

[Final replay report and policy comparison](block8_seed20261207_replay1000_results_2026-12-07.md).
At1,000, new commit8 scores210/256 long,125/128 code,0/32 sorting and94/128 short;
the reference seed scores207/125/0/90. Commit1 reaches230/128/6/108 versus the
reference233/128/9/109. Both still compute physical8/all32 updates. Frequent
feedback gains20 long cases in the new seed, but sorting remains poor and the
policy changes both prefix refresh and proposal work. Sampled final-window CE
is0.000038735; it does not predict complete-answer correctness. One capped JSON
case persists. Complete-case, sealed exposure, export and successful-arm closure
audits pass, with final live recovery descriptors/lengths checked before prescribed
optimizer retirement. Expanded has started; the primary paired coverage contrast
and remaining seed pair are outstanding. Continue the fixed protocol.

### First paired expanded250

[Audited paired development report](block8_seed20261207_expanded250_results_2026-12-07.md).
Expanded250 scores219/256 long,126/128 code and92/128 short versus same-seed
replay250 at207/121/90. Fifteen gains and three losses yield+4.69pp long;
the repeated-look case interval is[1.56,7.81]pp, not a training-seed interval.
Both arms reach genuine EOS on384/384 cases and sorting remains0/32. Expanded
sorting preserves no reference multiset and no output is ascending; copying/JSON
and five code cases account for gains. The branch syntax and803-versus813 clamp
errors persist. Actual label/EOS/view prefixes match exactly. Continue the fixed
endpoints and remaining seed pair; neither broader reliability nor a longer-run
benefit follows from this interim result.

### First paired expanded500

[Audited halfway report](block8_seed20261207_expanded500_results_2026-12-07.md).
Expanded500 scores223/256 long,126/128 code,1/32 sorting and96/128 short versus
paired replay208/125/0/91. Fifteen long gains and no losses yield+5.86pp,
descriptive case interval[3.52,8.59]pp. Expanded gains one copying, two JSON and
one sorting case since250, with no long losses. All copying/JSON/fields cases
now pass; sorting improves to28 correct lengths, two preserved multisets and eight
ascending outputs but only one complete success. The branch syntax and wrong
clamp threshold persist. Short96 matches the original prior's total with five
case gains and five losses. All384 answers stop at EOS. Actual paired exposure
and all500 draws/32 finite gradients pass auditing. Continue registered endpoints;
these reused development looks do not establish seed robustness or select a recipe.

### First paired expanded750

[Audited750 report](block8_seed20261207_expanded750_results_2026-12-07.md).
Expanded750 scores224/256 long,126/128 code,2/32 sorting and96/128 short versus
paired replay209/125/0/92. Its15 long gains and0 losses give+5.86pp,
descriptive case interval[3.52,8.59]pp. Since500, two sorting gains and one loss
produce just one net long gain; short retention stays96 through two gains and two
losses. Sorting still has only three preserved multisets and two complete answers.
Copying/JSON/fields remain perfect on this cohort; the two branch/clamp errors
persist. Expanded reaches384 EOS versus replay383. All cases,750 sealed draws,
32 finite gradients per update and equal paired exposure pass auditing. Continue
the frozen endpoints and remaining seed pair before a primary decision or new recipe.

## Architecture and starting point

The proposed generator uses pinned Qwen3-8B, four initial queries, latent width 384,
all 36 backbone layers and 32 native hierarchy updates per eight-slot proposal.
Reference labels, lengths/masks, teacher states and codec targets remain outside
the native forward API. Committing one/two/four tokens still computes the full
eight-slot hierarchy; it is an inference diagnostic, not an AR correction model.

The original generator export is step 20,000. Its frozen codec was selected at
step 10,000. Full-model BF16 training, sharded recovery and inference have been
observed on the Spark/GB10 for recorded configurations. These observations do not
establish broad quality, architectural novelty, semantic concepts or a speedup
against a quality-matched AR implementation.

The original codec's final update recorded reconstruction loss 0.387522, dev
selection loss 0.385279 and gradient norm 0.513420. The original generator's final
update 20,000 recorded text CE 1.635639, latent loss 0.772171 and causal CE
0.549675; dev selection loss was 2.169862. These are the recorded final-minibatch
and dev-selection measurements, not broad task accuracy or evidence of a speedup.
Their source metrics remain under the original experiment's codec attempt
`20261111T214821Z-8af92d00eb` and generator attempt
`20261118T150832Z-bde20b224e`, respectively. Subsequent rollout studies below
establish why loss reduction alone was insufficient to select further training.

## Completed studies

| Study | Main measured result | Interpretation and next decision |
| --- | --- | --- |
| Initial inference diagnostics, Nov 30 (`docs/block8_inference_observations_2026-11-30.json`, local artifact) | Twelve diagnostic conversations: 5 EOS stops, 7 capped. Across 44 complete reference blocks, slot accuracy fell from 68.2% at slot 1 to 27.3% at slot 8. Paired reference-prefix CE was 3.11 versus 6.04 on generated prefixes. Cached/uncached outputs matched on 7/12, with 7 capped in each condition. | Later-slot and generated-history errors deserve investigation. Cache differences exist, but removing caching did not resolve the observed failure. Twelve is the diagnostic sample count, not a description of training-corpus size. |
| Hierarchy ablations, Nov 30 (`docs/block8_hierarchy_ablation_observations_2026-11-30.json`, local artifact) | Forty-eight groups, four interventions. Intact/late-bridge-off/late-compact-off reference CE: 2.75920/2.76005/2.76070; long-run cases: 20/21/22. Early-bridge-off CE: 2.78497. | Small fixed-prefix contribution effects did not cure rollout problems. This does not establish that late levels are dispensable, or predict the result of retraining without them. Keep the hierarchy while testing training mechanisms. |
| [Original versus distilled answers, +500 each, Dec 1](block8_two_arm_pilot_results_2026-12-01.md) | On 64 groups, original/control/distilled long-run counts were 30/27/44; EOS counts 25/25/13; scalar-reference agreement 0/15 and syntax passes 0/8 throughout. Terminal-anchor exposure differed between arms. | Distillation reduced training loss without improving these generation proxies. Match EOS/anchor exposure and test learnability before larger continuation. |
| [Block overfit gate, then offline/on-policy +500 each, Dec 2](block8_opd_results_2026-12-02.md) | Held-in block gate passed at updates 100/125; all 185 positions across 32 blocks were exact at 125. On 64 dev groups, original/offline/on-policy long runs: 30/35/42; EOS: 25/26/12. Neither adaptation produced scalar/syntax gains. | Block memorization did not establish complete-answer learning. This particular lagged on-policy recipe regressed operationally; it is not evidence that every on-policy method fails. Preserve its results and diagnose mechanisms. |
| [Expanded frozen-export comparison, Dec 3](block8_expanded_eval_results_2026-12-03.md) | On 768 groups, original/offline/on-policy long runs: 463/406/554; EOS: 188/275/137. Eligible scalar-reference matches: 0/1/3 of 207; syntax passes: 2/5/3 of 174. | Offline improved stopping/repetition on the larger cohort, while on-policy worsened. Useful task performance remained poor. Reference agreement and syntax are proxies, not independently established semantic or functional correctness. |
| [Conditioning and one/eight-token feedback, Dec 3](block8_mechanism_results_2026-12-03.md) | On 64 groups per export, committing one instead of eight reduced long-run cases from 30/35/41 to zero for all three exports. One-token syntax was 7/8 each. Teacher conditional variation was about 1.1 nats, alongside larger residual mixture mismatch. | Feedback frequency matters strongly for these exports. Teacher variation is not a universal architecture loss floor; mixed student-minus-teacher signs do not justify blanket damping. Test intermediate commit widths and stronger task checks. |
| [Two/four-token commitment, Dec 3](block8_commitment_probe_results_2026-12-03.md) | Original/offline long runs at widths 1/2/4/8: 0/1/7/30 and 0/1/11/35. Syntax fell from 7/8 at width 1 to 2/8 at width 2 and zero at widths 4/8. Independent math coverage was two prompts; only the prior one-token cipher functions passed eight isolated tests. | Reduced repetition alone is insufficient. Invalid code and wrong answers persist at smaller widths. Test complete-answer learnability with independent gold before another broad training attempt. |

These studies generally have one trained seed per recipe. Conversation-level
intervals do not measure training-seed variation. The 64-group and 768-group
results are distinct observations, not revisions of one another. Historical
native-canvas/source workflows and their software validation are indexed in
[implementation status](implementation_status.md) and [the decision log](decision_log.md);
do not promote their fixture receipts into research outcomes.

## Complete-answer gate and block curriculum

[Frozen protocol and commands](block8_curriculum.md),
data audit (`docs/block8_curriculum_data_audit_2026-12-03.json`, local artifact),
recovery record (`docs/block8_curriculum_recovery_2026-12-04.json`, local artifact),
[final report](block8_curriculum_results_2026-12-04.md),
final audit (`docs/block8_curriculum_final_audit_2026-12-04.json`, local artifact).
Root: `runs/block8_curriculum/20261203-complete-answer`.

The corpus contains 512 train and 128 dev instances across sixteen synthetic
arithmetic, function and format/sequence families. Whole semantic groups are
disjoint. Families are shared; math/format dev suffix wording also differs.
This measures narrow parameter/instance generalization, not broad language quality.
Gold answers are independently constructed; generated functions run only in
the pinned resource-limited namespace. Unadmitted code is reported explicitly.

The two-token held-in gate passed at updates 75 and 100: 16/16 complete correct
answers with genuine EOS and all four functions passing eight tests each.
Earlier complete-correct counts at updates 0/25/50 were 5/13/14. This establishes
small-set complete-answer learnability, not held-out quality.

The direct arm uses eight-token supervision for 500 updates. The curriculum arm
uses two tokens through update 200, four through 350, then eight through 500.
Both start fresh from the original step-20,000 weights, not the gate export.
Each receives exactly the same 8,842 gold token-position visits and 1,652 terminal
anchors; native computation differs and is logged. All slots/updates stay physical.
Primary final contrasts are curriculum minus direct at widths 2/4/8, with paired
family-stratified intervals and Holm adjustment. Width 1 remains a quality anchor.

### Baseline: all 128 dev instances

| Commit width | Complete correct | Functional code passes |
| --- | ---: | ---: |
| 1 | 57/128 | 0/32 |
| 2 | 40/128 | 0/32 |
| 4 | 36/128 | 0/32 |
| 8 | 34/128 | 0/32 |

### Direct arm: interim fixed 32-case dev subset

| Update | Width 1 correct | Width 2 correct | Width 4 correct | Width 8 correct | Width 8 code |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 16/32 | 10/32 | 10/32 | 9/32 | 0/8 |
| 125 | 28/32 | 23/32 | 22/32 | 19/32 | 7/8 |
| 250 | 30/32 | 26/32 | 25/32 | 22/32 | 7/8 |
| 375 | 29/32 | 24/32 | 22/32 | 20/32 | 7/8 |
| 500, all 128 | 115/128 | 103/128 | 99/128 | 96/128 | 32/32 |

The direct arm has completed its fixed 500 updates and final evaluation. Its
width-eight complete correctness rose from 34/128 to 96/128 on the same dev
instances; all 32 generated functions passed, every answer stopped with genuine
EOS, and none had a 32-token repetition run. Width one remained stronger at
115/128. These are shared-family synthetic outcomes, not broad quality evidence.
The intermediate subset
has 32 cases, so its raw counts must not be compared directly to the final 128.

### Curriculum arm: interim fixed 32-case dev subset

| Update | Training commitment | Width 1 correct | Width 2 correct | Width 4 correct | Width 8 correct | Width 8 code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Initial weights | 16/32 | 10/32 | 10/32 | 9/32 | 0/8 |
| 125 | 2 tokens | 27/32 | 23/32 | 22/32 | 11/32 | 0/8 |
| 250 | 4 tokens | 27/32 | 25/32 | 24/32 | 16/32 | 4/8 |
| 375 | 8 tokens | 30/32 | 23/32 | 22/32 | 19/32 | 8/8 |
| 500, all 128 | 8 tokens | 114/128 | 101/128 | 94/128 | 91/128 | 32/32 |

Both fixed 500-update arms and the paired comparison are complete. Initial weights
and initial dev outputs matched exactly; all 500 draw lists, label positions and
EOS exposure matched, including the prespecified phase boundaries. Direct used
2,000 native training views versus curriculum's 3,402, so matching labels did not
match computation.

The primary eight-token curriculum-minus-direct difference was -3.91 percentage
points, with a 98.333% family-stratified interval of [-8.59, 0.00] and Holm-adjusted
McNemar p=0.375. There is no demonstrated curriculum advantage, practical
equivalence, or statistically confirmed direct advantage. Both arms passed all
32 code tasks at every width and stopped with genuine EOS on all 128 cases,
without 32-token runs/short-period repetitions. Direct/curriculum width-one
correctness remained higher at 115/114 versus width-eight 96/91.

Inclusive sums and character reversal remained weak even at width one; multiply,
area and sorting deteriorated with larger commitment. The next selected study
therefore tests new instances and longer answers with a frozen original-Qwen AR
control and correct-prefix/native-rollout diagnostics. It will keep the hierarchy
and codec unchanged. No subsequent training recipe is selected from these narrow
results alone; seed replication and broader confirmation remain necessary.

### Operational recovery, kept separate from quality

The first gate attempt failed after update 99 because an atomic ledger filename
vanished between `is_file()` and `stat()`. The corrected scanner uses one stat and
tolerates vanished names while retaining other I/O failures and all budget guards.
An immutable source revision preserved the scientific configuration and artifacts.
All 49 replayed updates 51–99 matched their original recorded fields exactly;
the full parameter fingerprint at update 75 matched too. The failed step-50
checkpoint remains preserved. The correction passed 790 software tests (3 skipped)
and Ruff; those tests are not evidence of answer quality.

Successful stages retain parameter exports and retire their optimizer recovery
shards according to the frozen retention policy. A future continuation from such
an export is a weight warm start with a fresh optimizer, unless a full recovery
state is explicitly available and validated. Do not describe the two as equivalent.

## Latest completed study: frozen transfer and prefix diagnostic

[Protocol](block8_transfer.md),
authored-data audit (`docs/block8_transfer_data_audit_2026-12-05.json`, local artifact),
source compatibility audit (`docs/block8_transfer_compatibility_audit_2026-12-05.json`, local artifact),
[final report](block8_transfer_results_2026-12-05.md),
final artifact/interpretation audit (`docs/block8_transfer_final_audit_2026-12-05.json`, local artifact).
Implemented 512 new shared-family instances and 128 longer/compositional tasks,
with original/direct/curriculum native exports and an original-Qwen AR capability
control. Reference and generated-prefix logits are measured separately; future
labels only score returned outputs. The three primary paired contrasts and all
work/storage/write/memory/retry caps are frozen in the protocol. No optimizer is
updated and no correction model is attached to the hierarchy.

Nine focused software tests and all 640 authored gold checks passed, including
192 functions/1,536 isolated tests. Final regression passed 802 tests (three
skipped), and Ruff passed. Five initial legacy-inventory failures were corrected
and preserved, with ten focused compatibility/tamper checks passing. Real model
evaluation completed from the sealed source at
`runs/block8_transfer/20261204-prefix-transfer` without a failed model attempt.
The audit verified 2,560 cases and 3,840 generated answers. Software/gold checks
remain distinct from the following actual model measurements.

| Model | New512, width 1 | New512, width 8 | Longer128, width 1 | Longer128, width 8 |
| --- | ---: | ---: | ---: | ---: |
| Original native | Not run | 131 | Not run | 14 |
| Direct +500 | 437 | 374 | 105 | 8 |
| Curriculum +500 | 450 | 374 | 109 | 6 |
| Original Qwen AR | 398 | — | 125 | — |

The primary curriculum8-minus-direct8 contrast was 0.00 percentage points, with
98.333% interval [-2.73,+2.73] and Holm p=1.0; twenty cases were newly correct and
twenty lost. Case intervals do not capture training-seed variance. Both adapted
exports showed substantial one/eight-token gaps on new instances, and the
long-answer eight-token failure was much larger. Both passed all 128 new short
function tasks at either width. On longer functions, one-token behavior passed
48/64 for each; eight-token behavior passed 0/64, predominantly syntax/fence
failures. Original AR passed 64/64. Both adapted one-token models systematically
misplaced modulo precedence on all sixteen operation-chain functions.

On the same 448 complete eight-position non-code reference blocks, correct-prefix
slot1/slot8 accuracy was 99.78%/78.57% for direct and 99.78%/75.67% for curriculum.
For 320 answers fitting in one block, direct scored 199 at width eight versus 247
at width one, and curriculum 201 versus 259. Thus history mismatch alone is
insufficient: errors also occur within proposals on correct prefixes. Subsequent
generated-prefix NLL deterioration is measured, but does not explain the first
mistake or establish an architectural floor. Matching-prefix cached NLL and
predictions agreed exactly; initial one/eight-token predictions agreed on all
640 cases per adapted export. No cache/observer defect explains this result.

The transfer results motivated an eight-token complete-answer learnability gate
on new longer tasks, initialized from direct +500 with a fresh optimizer and the
unchanged hierarchy/codec. The earlier two-token, shorter-answer gate did not test
this property. If it passes, broaden coherent block-eight training coverage with
proper controls and fresh confirmation data; if it fails, inspect supervision,
per-block correctness and inference geometry before scaling. That gate has since
completed; its measured outcome follows.

## Completed: full-eight-token long-answer learnability

The original gate passed at650 updates, after qualifying checks600 and650.
Final complete-correct answers are16/16 held-in and14/16 dev, with all8 functions
correct and genuine EOS on every case in both splits. Only separate dev sorting
fails (0/2). Every other family passes2/2 in each split. This demonstrates narrow
full8 long-answer learnability and limited separate-parameter transfer. Broad
instruction quality, seed robustness, architecture superiority and quality-
matched speed remain unmeasured. [Final analysis](block8_long8_results_2026-12-05.md),
closure audit (`docs/block8_long8_final_audit_2026-12-05.json`, local artifact).

The16 train/16 dev tasks exclude all1280 older algorithmic groups. References
span37–96 positions, including true EOS. Training used direct+500 parameters with
fresh optimizer, the unchanged native hierarchy, original frozen teacher/codec
and all32 updates/16 losses. It required at least15/16 held-in complete answers,
including ALL8 functional code cases, at two consecutive scheduled checks. Dev
never selected the checkpoint. The800-update maximum was not extended.

| Update | Train correct/16 | Dev correct/16 | Train complete code/8 | Dev complete code/8 | EOS train/dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 0 | 0 | 15 / 16 |
| 50 | 2 | 2 | 2 | 2 | 8 / 7 |
| 100 | 5 | 1 | 3 | 0 | 16 / 15 |
| 150 | 0 | 3 | 0 | 0 | 16 / 14 |
| 200 | 5 | 4 | 3 | 2 | 14 / 14 |
| 250 | 10 | 8 | 4 | 4 | 15 / 15 |
| 300 | 11 | 8 | 8 | 6 | 16 / 16 |
| 350 | 9 | 10 | 7 | 6 | 16 / 16 |
| 400 | 12 | 11 | 6 | 6 | 16 / 15 |
| 450 | 12 | 11 | 6 | 6 | 16 / 16 |
| 500 | 14 | 12 | 6 | 6 | 16 / 16 |
| 550 | 15 | 12 | 7 | 6 | 16 / 16 |
| 600 | 16 | 14 | 8 | 8 | 16 / 16 |
| 650 | 16 | 14 | 8 | 8 | 16 / 16 |

Early results were unstable: at300 held-in code reached8/8, then fell to6/8 at
400–500. Clamp syntax/numerical failures later resolved. At550,15/16 held-in
answers still failed the all8-code requirement;600 was only the first qualifying
check. These observations justify preserving the original consecutive rule
rather than accepting an isolated high score or low minibatch CE.

All five held-in failures at300 first differed in slots6–8, with two copy errors
in the initial block. At500, remaining clamp error blocks had10/9 supervised
visits. These snapshots did not establish a software defect or universal cause.
By650, the last50 label-weighted reference-prefix text CE was1.76094e-5; the
individual last update was1.45435e-6. Complete greedy outcomes remained the actual
gate. First-error snapshot (`docs/block8_long8_step300_errors_2026-12-05.json`, local artifact),
clamp exposure (`docs/block8_long8_step500_clamp_exposure_2026-12-05.json`, local artifact),
clamp errors (`docs/block8_long8_step500_clamp_errors_2026-12-05.json`, local artifact).

An initial startup failed before update0 because generic admission reserved
three recoveries/three exports (297GB) against200GB. Preserve that failed source,
plan and receipt. The corrected immutable retry retained identical science and
budgets, admitted its actual two-recovery/one-export retention (181.58GB), and
kept the50GB reserve. All1705 frozen target positions matched exactly. Corrected
validation passed811 tests with3 optional CUDA skips and clean Ruff; separate
real GPU execution supplied empirical full8B evidence. Validation (`docs/block8_long8_retry_validation_2026-12-05.json`, local artifact),
startup audit (`docs/block8_long8_startup_recovery_audit_2026-12-05.json`, local artifact).

All650 draws/exposures, finite recorded losses/gradients,448 raw case identities,
EOS and score aggregates were audited. The final329 weight shards and tokenizer
were independently rehashed; all jobs and finite ledgers closed. The retained650
parameter export supports warm starts with a fresh optimizer. Successful optimizer
payloads were retired only after verified export, as declared before launch;
failed runs remain intact. The legacy `selection_loss=0.0` field is a format
placeholder, not measured validation loss. Full update/export audit (`docs/block8_long8_step650_observation_2026-12-05.json`, local artifact).

![Full8 learnability history](figures/block8_long_gate_2026-12-05.png)

## Running: controlled long-task coverage

[Frozen protocol](block8_coverage_pilot.md); launched December5 at14:06 UTC after
821 passing CPU tests,3 optional CUDA skips and clean Ruff. Authored-reference QA
passed1296 answers and488 functions/3904 isolated tests; all1296 frozen target
artifacts are complete. Their40333 positions, contracts/hashes, FP32 shape,
finiteness/detachment and unchanged16 scales were audited. Baselines are complete;
replay training is running and final-arm quality remains pending. From the same successful650 parameter export, with fresh optimizer
in both arms, compare128 new long training examples against replay of the16
learnability examples. Both receive the same512 short training examples as
rehearsal. Use1000 updates per arm and8 block views/update, pairing valid labels,
EOS and block geometry; measure new dev256, untouched confirmation256 and old-short
retention128. Keep the full hierarchy, teacher/codec and objective fixed. This
tests parameter coverage while measuring retention of prior skills. One seed per arm will
still require replication before a major recipe conclusion. The standing goal
continues; completion of this gate does not establish a reliable general model.
The phase has finite work/write/storage/retry budgets and a50GB free reserve;
full sharded recovery protects active progress. A scientific negative remains a
negative outcome and does not trigger an unreviewed horizon extension.

Completed pre-training baselines, both at full8 with128-token caps:

| Export | New long dev /256 | Long functions /128 | Short retention /128 | Short functions /32 |
| --- | ---: | ---: | ---: | ---: |
| Prior direct+500 | 14 | 0 | 96 | 32 |
| Common650 initialization | 191 | 100 | 44 | 3 |

All768 raw cases were audited. The650 parameters transfer beyond the sixteen
learnability examples, while substantially regressing older short tasks. Long
sorting remains0/32 and clamp13/32. The650 short-code failures are29 syntax
errors; long code has22 syntax errors and6 functional failures. Functional passes
include six valid non-reference code alternatives. The current comparison stays
fixed. Its retention guard is relative to common650; passing it would not prove
recovery of the prior96/128 short score. Evaluate both reference points before
promoting a follow-up. [Baseline report](block8_coverage_baseline_2026-12-05.md),
raw-case audit (`docs/block8_coverage_baseline_audit_2026-12-05.json`, local artifact).

Replay training has started from the exact common650 fingerprint. Full training
admission passed with all8250600480 parameters and120729350144 effective memory
capacity bytes. Ten completed updates passed draw/exposure and finite-loss/32-gate
gradient checks. The first full-state recovery committed at10 with1388 shards;
metadata, parameter/optimizer names, FP32 moments and shard byte lengths were
audited. No full-8B restore or final coverage-arm quality is claimed from this
operational check. Step10 record (`docs/block8_coverage_replay_step10_2026-12-05.json`, local artifact).

At the50-update milestone, all sealed draws,2353 valid labels,216 EOS anchors and
32 finite gate gradients per update passed auditing. The last minibatch text CE
was0.120699; the first50 label-weighted text CE was0.247996, with median step CE
0.059939. These describe sampled teacher-forced training views. No scheduled
development check has run yet, and the expanded arm remains queued. Recovery is
step10. The measured update-time estimate is38.27 seconds/step, about10 hours to
this arm's remaining updates; pending evaluations and the second arm have separate
costs. Step50 record (`docs/block8_coverage_replay_step50_2026-12-05.json`, local artifact).

Replay reached100/1000 and committed its step100 full recovery, then continued
training. All100 sealed draws,4688 labels,432 EOS anchors and32 finite gate
gradients/update passed auditing. The100th minibatch text CE was0.000301; the
51–100 label-weighted window was0.056851, versus0.247996 for1–50. Latent loss
over51–100 was0.656428. These are training-view measurements; first dev remains
scheduled at250 and the expanded arm is queued. The1388-shard step100 recovery
contains all8250600480 parameters and matching FP32 optimizer moments, with
metadata/byte lengths checked; no full-8B restore was performed.
Step100 record (`docs/block8_coverage_replay_step100_2026-12-05.json`, local artifact).

Replay150/1000 remains live with recovery100. All150 draws,7035 labels and646
EOS anchors passed auditing, with32 finite gate gradients/update. For101–150,
label-weighted text CE is0.110200 and median step CE0.003723; the weighted mean
is higher than51–100 despite the lower median. The150th minibatch is0.0000565.
Preserve the full distribution and sampled-view scope; full-answer quality awaits
the250-update dev check. Expanded remains queued.
Step150 record (`docs/block8_coverage_replay_step150_2026-12-05.json`, local artifact).

Replay200/1000 committed recovery200 and continued. All200 sealed draws,9401
valid labels,855 EOS anchors and32 finite gate gradients/update passed auditing.
The151–200 label-weighted text CE is0.053189 (median0.004633), latent0.613818;
the200th minibatch text CE is0.004967. These remain sampled training measurements.
First dev is scheduled250 and expanded remains queued.
Step200 record (`docs/block8_coverage_replay_step200_2026-12-05.json`, local artifact).

The first scheduled250-update full-answer check completed and training resumed:

| Export/checkpoint | Long dev /256 | Long functions /128 | Short retention /128 | Short functions /32 |
| --- | ---: | ---: | ---: | ---: |
| Common650 initialization | 191 | 100 | 44 | 3 |
| Replay +250 | 209 | 124 | 91 | 32 |

All384 current cases and both baselines passed contract/hash, decoded-token,
identity, EOS, physical-geometry and aggregate auditing. Long gains26/losses8
and short gains48/losses1 yield18/47 net improvements over the common start.
The short score remains five cases below prior direct+500 (96). Code syntax
recovers strongly, while copying29/32 and JSON24/32 decline from31/32 and28/32.
Sorting remains0/32: all32 outputs parse as integer lists, none preserves the
required multiset and22 have an incorrect item count. These are content failures
rather than cosmetic whitespace. The remaining four long-code errors comprise
two syntax and two functional failures. The expanded arm has not started, so
the parameter-diversity question is unanswered. Keep both1000 endpoints and
locked confirmation unchanged. Interim paired case intervals are descriptive
and exclude training-seed variance. [Step250 report](block8_coverage_replay250_results_2026-12-05.md),
evaluation audit (`docs/block8_coverage_replay_eval250_2026-12-05.json`, local artifact),
content diagnostics (`docs/block8_coverage_replay250_errors_2026-12-05.json`, local artifact).

Replay300/1000 committed recovery300 and resumed. All300 draws,14102 valid
labels,1284 EOS anchors and32 finite gate gradients/update passed auditing.
Window251–300 text CE is0.021596 (median0.000653), latent0.592117; the300th
minibatch text CE is0.000100. Last measured full-answer quality remains the250
check above; next evaluation is500 and expanded remains queued.
Step300 record (`docs/block8_coverage_replay_step300_2026-12-05.json`, local artifact).

Replay350/1000 remains live with recovery300. All350 draws,16409 labels,1505
EOS anchors and32 finite gate gradients/update passed auditing. Window301–350
text CE is0.041233 (median0.000159), latent0.587954; next full-answer evaluation
remains500 and expanded is queued.
Step350 record (`docs/block8_coverage_replay_step350_2026-12-05.json`, local artifact).

Replay400/1000 committed recovery400 and resumed. All400 draws,18777 labels,
1714 EOS anchors and32 finite gate gradients/update passed auditing. Window351–400
text CE is0.014746 (median0.000155), latent0.582114. Full-answer measurements
remain209/256 long and91/128 short at250; next evaluation500 and expanded queued.
Step400 record (`docs/block8_coverage_replay_step400_2026-12-05.json`, local artifact).

Replay450/1000 remains live with recovery400. All450 draws,21101 labels,1935
EOS anchors and32 finite gate gradients/update passed auditing. Window401–450
text CE is0.019780 (median0.000114), latent0.575334. Last complete-answer check
remains250; next500 and expanded queued.
Step450 record (`docs/block8_coverage_replay_step450_2026-12-05.json`, local artifact).

The500-update check completed and full recovery500 committed; training resumed:

| Replay check | Long dev /256 | Long functions /128 | Short retention /128 | Short functions /32 |
| --- | ---: | ---: | ---: | ---: |
| 250 | 209 | 124 | 91 | 32 |
| 500 | 207 | 124 | 87 | 32 |

All384 current cases and baselines passed full contract/hash, decoded-token,
identity, EOS, geometry and aggregate checks. Versus250, long gains1/loses3 and
short gains2/loses6; loss keeps falling without an observed answer-quality gain
at this look. Long sorting0/32, copy29/32 and JSON22/32 remain weak; two syntax
and two functional code failures persist. One JSON case is capped. Short code
stays32/32, while total short retention is nine cases below prior direct+500.
Window451–500 text CE is0.006460 and latent0.559826; all500 draws/23413 labels/
2157 anchors and32 finite gate gradients/update passed auditing. Keep both1000
endpoints and locked confirmation unchanged; expanded has not started.
[Half-run report and figure](block8_coverage_replay500_results_2026-12-05.md),
evaluation audit (`docs/block8_coverage_replay_eval500_2026-12-05.json`, local artifact),
case changes (`docs/block8_coverage_replay500_changes_2026-12-05.json`, local artifact).

Replay reached 550/1000 updates with recovery 500 retained. All 550 draws,
25,741 supervised labels, 2,377 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 501–550 label-weighted text CE is 0.019116 and
latent loss 0.560016. These are sampled training losses; the latest full-answer
check remains step 500 above. The next evaluation is at 750; expanded remains
queued. Step 550 record (`docs/block8_coverage_replay_step550_2026-12-05.json`, local artifact).

Replay reached 600/1000 updates and full recovery 600 committed. All 600 draws,
28,113 supervised labels, 2,587 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 551–600 label-weighted text CE is 0.013834 and
latent loss 0.558312. The 1,388-shard recovery metadata, model/optimizer names,
FP32 moments and file lengths passed checks; payload rehashing and a real full-8B
restore were not performed. The initial milestone snapshot before checkpoint
commit is preserved alongside the updated report. Full-answer evidence remains
the step-500 check; the next is 750, and expanded remains queued.
Step 600 record (`docs/block8_coverage_replay_step600_2026-12-05.json`, local artifact).

Replay reached 650/1000 updates with full recovery 600 retained. All 650 draws,
30,469 supervised labels, 2,802 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 601–650 label-weighted text CE is 0.003330 and
latent loss 0.559865. Complete-answer evidence remains the step-500 check;
the next evaluation is 750, and expanded remains queued.
Step 650 record (`docs/block8_coverage_replay_step650_2026-12-05.json`, local artifact).

Replay reached 700/1000 updates and full recovery 700 committed. All 700 draws,
32,819 supervised labels, 3,015 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 651–700 label-weighted text CE is 0.003929 and
latent loss 0.547097. Complete-answer quality is still last measured at 500;
the next evaluation is 750 and expanded remains queued. The recovery's model,
FP32 optimizer moments, scheduler/RNG metadata and 1,388 shard lengths passed
checks; this did not rehash payloads or test a full-8B restore.
Step 700 record (`docs/block8_coverage_replay_step700_2026-12-05.json`, local artifact).

The replay 750 evaluation completed with 207/256 long, 125/128 long code,
88/128 short and 32/32 short code. Versus 500, one branch-function recovery is
offset by a copying regression; short sorting gains two cases and loses one.
EOS is 255/256 long and 128/128 short. Sorting remains 0/32 with no correct
multisets, copy is 28/32 and JSON 22/32; two code syntax errors and one incorrect
clamp bound persist. Short retention remains eight cases below prior direct+500.
All 384 current and 768 baseline cases passed contract/hash, decoding, EOS,
geometry, identity and aggregate checks. All 750 draws, 35,126 labels, 3,236 EOS
anchors and 32 finite gate gradients per update also passed auditing; recovery
700 remains available. Window 701–750 text CE is 0.000869 and latent loss 0.545897.
The observed full-answer plateau despite improved training fit gives no reason
to extend replay solely on its loss. Complete both fixed 1,000-update endpoints
and the pending confirmation comparison before choosing a new recipe.
[Step 750 report and figure](block8_coverage_replay750_results_2026-12-05.md),
case changes (`docs/block8_coverage_replay750_changes_2026-12-05.json`, local artifact),
content diagnostics (`docs/block8_coverage_replay750_errors_2026-12-05.json`, local artifact).

Replay reached 800/1000 updates and full recovery 800 committed. All 800 draws,
37,497 supervised labels, 3,447 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 751–800 label-weighted text CE is 0.003220 and
latent loss 0.542732. The recovery's model/moment names, scheduler/RNG metadata,
manifest hash and 1,388 shard lengths passed checks; payload rehashing and a real
full-8B restore were not performed. Complete-answer evidence remains the 750
check above; the next evaluation is at the fixed 1,000-update endpoint, followed
by expanded-data training. Step 800 record (`docs/block8_coverage_replay_step800_2026-12-05.json`, local artifact).

Replay reached 850/1000 updates with full recovery 800 retained. All 850 draws,
39,839 supervised labels, 3,662 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 801–850 label-weighted text CE is 0.000999 and
latent loss 0.542154. Complete-answer evidence remains the 750 evaluation;
both fixed endpoints and locked confirmation are unchanged, with expanded queued.
Step 850 record (`docs/block8_coverage_replay_step850_2026-12-05.json`, local artifact).

Replay reached 900/1000 updates and full recovery 900 committed. All 900 draws,
42,175 supervised labels, 3,878 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 851–900 label-weighted text CE is 0.001250 and
latent loss 0.544420. The recovery manifest hash, model/moment names,
scheduler/RNG metadata and 1,388 shard lengths passed checks; no payload rehash
or real full-8B restore was performed. Complete-answer evidence remains the
750 check, with final width-eight and physical-eight/commit-one evaluation at
1,000 before export. Expanded remains queued; no endpoint or recipe changed.
Step 900 record (`docs/block8_coverage_replay_step900_2026-12-05.json`, local artifact).

Replay reached 950/1000 updates with full recovery 900 retained. All 950 draws,
44,486 supervised labels, 4,100 EOS anchors and 32 finite gate gradients per
update passed auditing. Window 901–950 label-weighted text CE is 0.000129 and
latent loss 0.539686. Complete-answer evidence remains the 750 check; final
width-one/eight evaluation, final export and expanded-data training remain
pending. The fixed endpoints and locked confirmation are unchanged.
Step 950 record (`docs/block8_coverage_replay_step950_2026-12-05.json`, local artifact).

Replay completed all 1,000 optimizer updates. All 1,000 draws, 46,843 supervised
labels (17,654 short / 29,189 long), 4,313 EOS anchors and 8,000 native views
match the sealed schedule; all 32 gate gradients per update are finite.
Window 951–1000 label-weighted text CE is 0.005346 and latent loss 0.536242.
The final 768-case physical-eight/commit-one and commit-eight evaluation is
running; final quality, export and expanded-data training remain pending.
Recovery 900 remains the latest full state during evaluation. No interim score
selects an endpoint. Completed-update audit (`docs/block8_coverage_replay_step1000_2026-12-05.json`, local artifact).

A read-only numerical-policy audit also checked the actual recovery 900:
FP32 moments and private-RNG stochastic BF16 write-back are already active,
with 7,425,540,432,000 rounding draws, exactly 900 times the trainable parameter
count. Frozen optimizer, precision and checkpoint source files match the working
implementation. This checks policy conformance, not the cause of the development
plateau or successful restoration of the full model. No optimizer change was made.

Replay completed its fixed endpoint, final evaluation and verified export. Both
policies below retain physical eight-position canvases and all 32 hierarchy
updates; committing one token refreshes history and recomputes the hierarchy more
often and serves as a diagnostic on the same weights.

| Replay 1000 policy | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Commit 1 | 233 | 128 | 109 | 32 |
| Commit 8 | 207 | 125 | 90 | 32 |

All 768 final cases and 768 baseline cases passed hash, decoding, EOS, geometry
and aggregate auditing. Eight-token long correctness is unchanged since 750;
short gains three cases and loses one. Relative to 250, the final eight-token
score is two long cases and one short case lower. Sorting stays 0/32 at eight
commits and only 9/32 at one commit; copying and JSON are 28/32 and 22/32 at
eight, versus 32/32 each at one. Two syntax errors, one wrong clamp bound and one
capped JSON output persist at eight. The smaller commit policy improves 26 long
cases without losses, and gains 21/loses two short cases. This does not isolate a
particular mechanism or establish a speed advantage. The final short score is
six cases below prior direct+500; its descriptive case interval allows losses
greater than five percentage points, so earlier-skill preservation is unresolved.

The final full state was audited before its prescribed retirement. All 329 export
shard/tokenizer hashes and a streamed model fingerprint match the final evaluated
weights. All 135 frozen source hashes still match. Replay completed without a
failed attempt in 38,151.51 seconds, with 924,226,129,002 logical write bytes and
16,542,713,754 retained attempt bytes; arm work/write/storage caps passed. The
parameter export remains available for a warm start; successful optimizer
payloads were retired, and no real full-8B restore is claimed. Expanded training
launched at 01:05:51 UTC on December 6 from the same common650 parameters with a
fresh optimizer and fixed 1,000 updates. Both final endpoints still precede
untouched confirmation. No new recipe was chosen from these development scores.
[Replay final report and figure](block8_coverage_replay1000_results_2026-12-05.md),
completed-arm closure (`docs/block8_coverage_replay_final_audit_2026-12-06.json`, local artifact).

Expanded training committed its first full recovery at update 10. All 10 draw
records, 476 labels (183 short / 293 long), 43 EOS anchors and 32 finite gate
gradients per update passed auditing; actual exposure matches the replay prefix.
The 1,388-shard model/FP32-moment/scheduler/RNG metadata and file lengths passed,
including the private stochastic-rounding RNG. No payload rehash or real full-8B
restore was performed. This is operational evidence; expanded complete-answer
quality is first measured at 250. First expanded recovery (`docs/block8_coverage_expanded_step10_2026-12-05.json`, local artifact).

Expanded training milestones below passed all draw/exposure, finite-loss and
32-gate-gradient checks. Text CE and latent loss use each disjoint 50-update
window, weighted by its actual valid labels; they do not establish answer quality.
The first complete-answer check at 250 is reported below.

| Update / audit | Cumulative labels | EOS anchors | Text CE | Latent loss | Full recovery at observation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50 (`docs/block8_coverage_expanded_step50_2026-12-05.json`, local artifact) | 2353 | 216 | 0.401670 | 0.703425 | 10 |
| 100 (`docs/block8_coverage_expanded_step100_2026-12-05.json`, local artifact) | 4688 | 432 | 0.142957 | 0.676930 | 100 |
| 150 (`docs/block8_coverage_expanded_step150_2026-12-05.json`, local artifact) | 7035 | 646 | 0.131619 | 0.649279 | 100 |
| 200 (`docs/block8_coverage_expanded_step200_2026-12-05.json`, local artifact) | 9401 | 855 | 0.095524 | 0.637341 | 200 |
| 250 (`docs/block8_coverage_expanded_step250_2026-12-05.json`, local artifact) | 11752 | 1071 | 0.059967 | 0.639018 | 200 |
| 300 (`docs/block8_coverage_expanded_step300_2026-12-05.json`, local artifact) | 14102 | 1284 | 0.044975 | 0.616587 | 300 |
| 350 (`docs/block8_coverage_expanded_step350_2026-12-05.json`, local artifact) | 16409 | 1505 | 0.066179 | 0.613376 | 300 |
| 400 (`docs/block8_coverage_expanded_step400_2026-12-05.json`, local artifact) | 18777 | 1714 | 0.032855 | 0.608947 | 400 |
| 450 (`docs/block8_coverage_expanded_step450_2026-12-05.json`, local artifact) | 21101 | 1935 | 0.024600 | 0.602241 | 400 |
| 500 (`docs/block8_coverage_expanded_step500_2026-12-05.json`, local artifact) | 23413 | 2157 | 0.027293 | 0.584128 | 400 |
| 550 (`docs/block8_coverage_expanded_step550_2026-12-05.json`, local artifact) | 25741 | 2377 | 0.015465 | 0.584959 | 500 |
| 600 (`docs/block8_coverage_expanded_step600_2026-12-05.json`, local artifact) | 28113 | 2587 | 0.034393 | 0.583639 | 600 |
| 650 (`docs/block8_coverage_expanded_step650_2026-12-05.json`, local artifact) | 30469 | 2802 | 0.011772 | 0.583827 | 600 |
| 700 (`docs/block8_coverage_expanded_step700_2026-12-05.json`, local artifact) | 32819 | 3015 | 0.006048 | 0.572882 | 700 |
| 750 (`docs/block8_coverage_expanded_step750_2026-12-05.json`, local artifact) | 35126 | 3236 | 0.004384 | 0.570385 | 700 |
| 800 (`docs/block8_coverage_expanded_step800_2026-12-05.json`, local artifact) | 37497 | 3447 | 0.007195 | 0.569621 | 800 |
| 850 (`docs/block8_coverage_expanded_step850_2026-12-05.json`, local artifact) | 39839 | 3662 | 0.004014 | 0.565982 | 800 |
| 900 (`docs/block8_coverage_expanded_step900_2026-12-05.json`, local artifact) | 42175 | 3878 | 0.004572 | 0.571120 | 900 |
| 950 (`docs/block8_coverage_expanded_step950_2026-12-05.json`, local artifact) | 44486 | 4100 | 0.000175 | 0.564300 | 900 |
| 1000 (`docs/block8_coverage_expanded_step1000_2026-12-05.json`, local artifact) | 46843 | 4313 | 0.000157 | 0.561232 | 900 |

Actual first-50 short draws are identical to replay; long family/start/length,
label/EOS and native-view exposure also match. At 50 the label split is
888 short / 1,465 long; at 100 it is 1,770 / 2,918, and at 150 it is 2,658 /
4,377; at 200 it is 3,565 / 5,836. Cumulative exposure matches replay through
1000 (4,457 short / 7,295 long at 250, 5,344 / 8,758 at 300, 6,193 /
10,216 at 350, 7,102 / 11,675 at 400, 7,968 / 13,133 at 450,
8,819 / 14,594 at 500, 9,691 / 16,050 at 550, 10,601 / 17,512 at 600,
11,497 / 18,972 at 650, 12,394 / 20,425 at 700, 13,237 / 21,889 at 750,
14,147 / 23,350 at 800, 15,029 / 24,810 at 850, 15,910 / 26,265 at 900,
16,762 / 27,724 at 950, and 17,654 / 29,189 at 1000).
Recovery 400's 1,388 shard lengths, model/FP32 moments,
scheduler and RNG metadata passed checking while present. No payload rehash or
real full-8B restore is claimed.
Full recovery 500 subsequently committed at 06:00 UTC, passed the same
manifest/metadata/shard-length checks and training continued. The table preserves
the original step-500 observation with recovery 400; the later
recovery-500 audit (`docs/block8_coverage_expanded_recovery500_2026-12-06.json`, local artifact)
records its replacement without rewriting that snapshot.
Recovery 600 committed at 06:53 UTC and passed the same manifest, model/FP32
moment, scheduler/private-RNG and 1,388 shard-length checks. These are metadata
and byte-length audits, not payload rehashes or real full-8B restores. The
600-update exposure remains paired with replay; latest answer quality remains 500.
Recovery 700 committed at 07:47 UTC and passed the same checks. All 700 actual
draws and 32 finite gate gradients per update passed auditing; cumulative
exposure matches replay. Complete-answer quality is next measured at 750.
Recovery 800 committed at 08:49 UTC and passed the same manifest, parameter/
FP32-moment, scheduler/private-RNG and shard-length checks. All 800 actual
draws, exposures and 32 finite gate gradients per update passed auditing;
latest complete-answer evidence is the 750 check, with the endpoint unchanged.
Recovery 900 committed at 09:43 UTC and passed the same checks while present.
All 900 actual draws and 32 finite gate gradients per update passed auditing,
with exposure paired to replay. These sampled training losses do not update
the latest full-answer evidence at 750; the fixed endpoint remains 1,000.
Expanded completed all 1,000 updates at 10:28 UTC. All actual draws, 46,843
labels, 4,313 EOS anchors, 8,000 native views and 32 finite gate gradients per
update passed auditing and match replay exposure. The 768-case endpoint panel
tests physical-eight/commit-one and commit-eight. Its final quality, recovery
1,000, export and locked confirmation are pending; no horizon was extended.
The full 768-case endpoint evaluation subsequently completed. Full recovery
1,000 committed at 11:38 UTC and passed manifest/metadata/all 1,388 shard-length
checks before verified export retirement. Its independent
full-state snapshot (`docs/block8_coverage_expanded_recovery1000_2026-12-06.json`, local artifact)
preserves that observation, while the step table retains the earlier backup900
snapshot. Both successful optimizer payloads are now retired as prescribed;
verified parameter warm starts remain available, without exact optimizer resume.

The first expanded complete-answer check and matched comparison are audited:

| Additional updates / arm | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| 250 replay | 209 | 124 | 91 | 32 |
| 250 expanded | 220 | 125 | 94 | 32 |

Expanded gains 11 long cases without losses: copying three, JSON seven and
clamp code one. Its descriptive case difference is +4.30pp [1.95, 6.64]. Short
retention gains five/loses two, +2.34pp [−0.78, 6.25]. These repeated development
intervals exclude training-seed variation and do not replace final confirmation.
Copying reaches 32/32 and JSON 31/32; sorting remains 0/32 with no correct
multisets. One syntax error, two functional code errors and one omitted final
JSON value remain. All expanded cases have genuine EOS. Short code is 32/32,
while reverse/sum remain 0/8. The expanded short score is still two below prior
direct+500 (96), with preservation of earlier skills unresolved.

All 384 expanded cases and 768 baselines passed full raw-output and aggregate
auditing; replay cases were rechecked for the paired contrast. Both actual
250-update prefixes match 11,752 labels, 1,071 anchors and 2,000 native views.
No model/data/optimizer/scorer/horizon or selection rule changed. Continue the
registered expanded endpoint; these early value-copying gains do not establish
a winning recipe or resolve sorting. [First paired report and figure](block8_coverage_expanded250_results_2026-12-06.md),
paired effects (`docs/block8_coverage_paired_dev250_2026-12-06.json`, local artifact),
content audit (`docs/block8_coverage_expanded250_errors_2026-12-05.json`, local artifact).

The completed 500-update check gives:

| Matched additional updates | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| 500 replay | 207 | 124 | 87 | 32 |
| 500 expanded | 221 | 126 | 93 | 32 |

Expanded gains 14 long cases without losses versus replay, +5.47pp with a
descriptive case interval [3.12, 8.20]. Short retention gains eight/loses two,
+4.69pp [0.00, 9.38]. This remains repeated development evidence, not the locked
primary comparison or checkpoint selection. Against its own 250 check, expanded
gains two/loses one long case and gains four/loses five short cases. Copying
remains 32/32, JSON 31/32 and long code improves to 126/128. The old JSON
omission and list function are fixed; a different JSON value is now 77 instead
of 72. The repeated-variable syntax error and 803/813 clamp substitution remain.
Sorting stays 0/32 with no correct multisets, despite six ascending outputs.
All cases have genuine EOS. Short reverse/sum remain 0/8, multiplication 2/8,
area 3/8 and sorting 4/8. The 93 short correct remain three below prior direct+500;
preservation of earlier skills is not proven.

All 384 expanded cases and 768 baselines passed auditing, as did the matched
replay comparison. Both arms have 23,413 labels, 2,157 EOS anchors and 4,000
native views. No model, dataset, scorer, optimizer or horizon changed. Finish
the fixed endpoint and untouched confirmation before selecting the next
experiment. [Matched 500 report/figure](block8_coverage_expanded500_results_2026-12-06.md),
paired effects (`docs/block8_coverage_paired_dev500_2026-12-06.json`, local artifact),
content audit (`docs/block8_coverage_expanded500_errors_2026-12-05.json`, local artifact).

The 750-update check completed and passed auditing:

| Matched additional updates | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| 750 replay | 207 | 125 | 88 | 32 |
| 750 expanded | 222 | 125 | 95 | 32 |

Expanded gains 16 long/loses one versus replay, +5.86pp with a descriptive
case interval [3.12, 8.59]; short gains ten/loses three, +5.47pp [0.78, 10.16].
These remain single-seed repeated development looks, not confirmation. Copying
and JSON reach 32/32 each; sorting reaches 1/32, with two correct multisets and
eight ascending outputs. Relative to expanded 500, JSON and one sort become
correct, but a chain function regresses by subtracting 68 instead of 688.
The repeated-variable syntax error and 803/813 clamp substitution persist.
Short gains two sorting cases without losses; reverse/sum remain 0/8,
multiplication 2/8 and area 3/8. All cases have genuine EOS. Short retention
remains one below prior direct+500, with preservation of individual skills
unproven. All 384 current and 768 baseline cases, matched comparisons and
35,126-label training exposure passed checks. The read-only trajectory helper
reproduces published replay case changes. No scientific settings changed;
continue the fixed endpoint and locked confirmation.
[Matched 750 report and figure](block8_coverage_expanded750_results_2026-12-06.md),
paired effects (`docs/block8_coverage_paired_dev750_2026-12-06.json`, local artifact),
changes since 500 (`docs/block8_coverage_expanded750_changes_2026-12-06.json`, local artifact).

The fixed endpoint evaluation and expanded arm closure are complete:

| Fixed 1,000-update arm / commit tokens | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Replay /8 | 207 | 125 | 90 | 32 |
| Expanded /8 | 221 | 124 | 95 | 32 |
| Replay /1 | 233 | 128 | 109 | 32 |
| Expanded /1 | 247 | 126 | 110 | 32 |

Expanded commit8 gains 15 long/loses one versus replay: +5.47pp, descriptive
case interval [2.73, 8.20]; short gains seven/loses two, +3.91pp [0.00, 7.81].
Copying and JSON are 32/32, sorting 1/32 and long code 124/128. From 750,
one sort improves while another sort and the list function regress; the short
correct set is unchanged. Full-answer quality has changed little since 250.
The fixed1000 parameter export is retained regardless of those development
looks. These single-seed repeated development intervals do not replace the
locked confirmation comparison.

With the same expanded weights, committing one token improves long by 27 gains/
one loss and short by 17 gains/two losses. Sorting becomes 25/32; one chain
case is lost. Prefix refresh and work both change, so this does not isolate
an architectural component or a quality-matched speed advantage. Actual complete
training draws confirm 6,808 expanded long positions visited two–eight times,
versus 851 replay positions visited 17–63 times, with identical shared draws
and paired long views at every update. This establishes declared exposure,
not broad semantic coverage.

All 768 endpoint cases/768 baselines, paired effects, source/export lineage,
135 frozen source files and work/write/storage caps passed auditing. Expanded
elapsed 10h33m56s including evaluation/saves/export, wrote 924.226GB logically
and retained 16.543GB in its completed attempt, with no failed attempts.
Both fixed exports are verified; locked confirmation and the original Qwen AR
control remain to close the study. Finish those before selecting a follow-up.
[Endpoint report and figure](block8_coverage_expanded1000_results_2026-12-06.md),
completed-arm audit (`docs/block8_coverage_expanded_final_audit_2026-12-06.json`, local artifact),
paired policies (`docs/block8_coverage_endpoint_policies_2026-12-06.json`, local artifact),
actual position coverage (`docs/block8_coverage_actual_positions_2026-12-06.json`, local artifact).

The locked confirmation and original AR control then completed, closing all ten
jobs without a failed model attempt:

| Confirmation model /256 | Complete correct | Long code /128 | Sorting /32 |
| --- | ---: | ---: | ---: |
| Replay commit8 | 210 | 122 | 0 |
| Expanded commit8 | 224 | 126 | 2 |
| Original Qwen AR | 254 | 128 | 30 |

Expanded gains14/loses0: one copying, seven JSON, two chain, two clamp and two
sorting cases. The registered effect is+5.47pp, case interval[3.12,8.20]. Its
common650 short-retention guard also passes:95/128 versus44/128, +39.84pp
[35.16,44.53], with51 gains/no losses. All cases emit genuine EOS. The registered
conclusion is promising for seed replication, with no automatic winner. These
case intervals exclude seed variability; the original AR has different weights
and is a capability control. Native remaining failures are30 sorting/two clamp
cases; the same native endpoint's commit1 development sorting25/32 indicates a
persistent block-policy weakness.

All768 confirmation/control cases and the primary effect were audited. Aggregate
work is192,819 units/16,392,683 source/704,763 answer/592,397 canvas positions;
logical writes1.848525TB<2.5TB, observed retained bytes33.214GB<280GB. All135
frozen source hashes and ten closed job/aggregate ledgers pass. A read-only
validator's optional-field assumption was corrected and preserved; model data,
source and outcomes were unchanged. The complete study is finished, while the
standing research goal remains active.

Next, two additional paired seed replications will keep common650 initialization,
the immutable corpus, the same complete draw bank and hierarchy/objective/
optimization schedule. Shuffle paired update units and change private rounding
streams using declared seeds20261207/1730 and20261208/1731. Exact label/EOS/view
totals remain fixed, while training order and rounding vary. The existing test
panel is explicitly reused and already observed. Report each pair and the
three-pair mean/range; do not pool repeated cases or choose a best seed. Fresh
software validation and finite outer/child budgets precede launch.
[Completed confirmation report](block8_coverage_results_2026-12-06.md),
complete-study audit (`docs/block8_coverage_study_final_audit_2026-12-06.json`, local artifact),
[seed-replication protocol](block8_seed_replication.md).

## Standing experimental policy and next decision

On December 4 the user authorized an ongoing cycle: assess completed outcomes,
choose an appropriate next experiment from the full evidence, implement and test
it, launch and monitor it, and fix/retry failures without waiting for another
prompt. Keep updates brief, every fifty training steps or immediately on failure.
This authorization does not convert incomplete runs into completed evidence.

Use completed outcomes to choose a discriminating next experiment:

| Final observation | Next investigation |
| --- | --- |
| Curriculum has a credible eight-token advantage | Replicate across training seeds and test broader task families/longer answers before scaling the recipe. |
| Recipes are close, or intervals are broad | Distinguish practical equivalence from insufficient evidence; prefer simplicity only when supported, otherwise add cases/seeds. |
| Good one/two-token quality but weak eight-token quality | Compare correct-prefix slot prediction with free-running errors; isolate within-block coordination from generated-history mismatch. |
| Training fit improves but dev quality stalls | Expand data/task/template coverage and audit generalization; do not equate more memorization with useful progress. |
| Final dev quality is still improving | Consider a bounded longer continuation, with declared initialization/optimizer reset and fixed follow-up measurements. |
| Synthetic gains do not transfer | Test broader mixed training and preservation of the original model's capabilities. |

Keep the hierarchy and codec fixed until measurements identify a specific reason
to change them. Change one causal factor at a time where feasible, retain proper
controls, and report token exposure and computation separately. The current run
does not establish an external architecture baseline or a quality-matched speedup.

Each follow-up needs a frozen hypothesis, split/scorer audit, finite per-run and
aggregate work/storage/write/retry budgets, full-model memory/recovery preflight,
and step-based monitoring with four-hour inactivity checks for full Block8 jobs.
Run meaningful component/recovery tests plus the required full pytest/Ruff checks
after scientific changes. Preserve failed attempts, raw outputs, source snapshots
and resolved settings. Never execute model-produced Python on the host.

Use broader independently scored development tasks and training-seed replication
before a major recipe decision. Reserve untouched evaluation for confirmation
rather than repeatedly adapting to it. Measure actual quality/latency/memory
tradeoffs before claiming an advantage. Primary research can motivate mechanisms,
but findings from another architecture do not establish outcomes for this model;
for example, [gradual block adaptation in NBDiff](https://arxiv.org/abs/2512.06776)
motivates the current curriculum hypothesis rather than validating it here.


## Final seed expanded250 — 2026-12-08

The last expanded arm has completed its first scheduled evaluation and resumed
training. At matched250 prefixes, expanded/replay score221/184 long,126/107 code,
0/0 sorting and96/88 short; all384 answers per arm reach genuine EOS. Long
39 gains/two losses give+14.45pp, descriptive case interval[10.55,18.75]; short
nine gains/one loss give+6.25pp[2.34,10.94]. The earlier additional seed's
quarter effect was12 cases versus37 here: expanded is only two higher, while
replay is23 lower. The current replay later recovers to208 at1,000. Keep the
endpoint comparison pending rather than equating the early gap with final
repeatability.

Expanded sorting now has29/32 correct lengths but only one preserved multiset,
zero ascending answers and0/32 complete correctness. Copying32/32, fields32/32
and clamp32/32 improve; residual chain64 drops688 to68, branch47 has invalid
`x x`, and JSON43 merges/drops values. Short96 matches the old20k prior's total
with four gains/four losses. All cases/aggregates and both actual250 draw traces
pass independent checks:11,690 labels,1,075 EOS anchors and2,000 views per arm,
with32 finite gate gradients per update. Recovery200 is committed. Continue the
unchanged1,000 endpoint/frozen tests and three-pair assessment; the diagnostic
follow-up remains conditional. [Report](block8_seed20261208_expanded250_results_2026-12-08.md).


## Final seed expanded500 — 2026-12-08

Expanded/replay at matched500 prefixes score219/205 long,126/123 code,0/0
sorting and92/89 short; EOS384/383. The long effect is15 gains/one loss,
+5.47pp descriptive case interval[2.73,8.59]; short six gains/three losses,
+2.34pp[−1.56,6.25]. The earlier37-case long gap contracts to14: replay
recovers184→205 while expanded declines221→219. Expanded short falls96→92.
Preserve these regressions and the stronger250 snapshot without endpoint
selection. Same-case expanded changes are two long gains/four losses and
two short gains/six losses.

Chain64 and JSON43 improve; clamp66 regresses813→803, copy29 drops88, copy35
changes48→38, and JSON28 changes72→77. Branch47's invalid `x x` remains.
Sorting has28/32 correct lengths, two preserved multisets and five ascending
outputs, but0/32 correct. Short remains four below the old20k prior, with
three gains/seven losses. Actual draws/exposures and32 finite gradients per
update pass for both500 prefixes:23,401 labels,2,161 EOS anchors and4,000
views each. All expanded case/aggregate/content/paired/change audits pass.
Checkpoint500 is being written at this observation;400 remains the committed
recovery. Finish1,000, final policies and frozen paired tests before choosing
the next intervention. [Report](block8_seed20261208_expanded500_results_2026-12-08.md).


## Final seed expanded750 — 2026-12-08

Expanded/replay750 score219/205 long,125/123 code,1/0 sorting and94/90 short;
EOS384/383. Long15 gains/one loss give+5.47pp, descriptive case interval
[2.73,8.20]; short seven gains/three losses give+3.125pp[−0.78,7.03].
Expanded long stays219 since500 through two gains/two losses: copying29 and
sorting42 improve while chain64 and copying33 regress. Short gains linear38
and sorting39 with no losses, recovering92→94. The250/500/750 trajectories
are221/219/219 long and96/92/94 short; retain all evaluation observations.

Chain64 again drops688→68; branch47 syntax, clamp66's803 bound and JSON28's
72→77 substitution remain. Sorting has28 correct lengths, four preserved
multisets and nine ascending answers, but only1/32 complete correctness.
All cases/aggregates/content/paired/change checks and both actual750 draw
traces pass:35,078 labels,3,236 EOS anchors and6,000 views per arm, with32
finite gate gradients each update. Recovery700 is committed. Finish the fixed
1,000 endpoint and final paired tests before choosing the next bounded
diagnostic. [Report](block8_seed20261208_expanded750_results_2026-12-08.md).


## Completed: three coverage seed pairs — 2026-12-08

| Order / rounding | Replay /256 | Expanded /256 | Difference |
| --- | ---: | ---: | ---: |
| 20261206 /1729 | 210 | 224 | +5.47pp |
| 20261207 /1730 | 203 | 223 | +7.81pp |
| 20261208 /1731 | 208 | 223 | +5.86pp |

The registered gate passes: both additional effects positive, mean+6.38pp at
least+5pp, all common650 retention guards pass. Report mean/range, not a pooled
independent768-conversation sample or seed CI. Expanded models agree strongly
on failure structure: the two added models share all256 binary correctness
decisions, and all three fail29 sorting/two clamp cases. Original AR scores
254/256. All expanded endpoints gain26 dev cases with commit1, which also changes
prefix refresh/work. The last seed's five short JSON policy losses have correct
values but violate explicit no-space formatting; strict outcomes remain intact.

All20 jobs, four actual traces/32 gradients, live recovery metadata/lengths,
export hashes/fingerprints, source and closed caps pass. New-program work385758,
source32.800958M, answer1.410038M, canvas1.185306M, logical writes3.697051TB and
retained child storage66.355422GB remain inside declared caps. One controller
process/two child invocations exited0. Optimizer payloads were retired as planned.
No failed model attempt occurred; draft/plot preparation failures are preserved
separately. [Full report](block8_seed_replication_results_2026-12-08.md).

Select the four-mode768-conversation commitment diagnostic in512 logical groups using reference expanded
20261206 weights: held-in128 long, fresh256 long canonical, paired256 long new
templates and fresh128 short. Native8/native1 preserve physical8/all32; adapted
and original causal AR are separate matched controls. Correct/generated-prefix
slot probes and cache/position checks precede interpretation. No new training
loss/hierarchy change is selected. [Protocol](block8_commitment_diagnostic.md).
Implementation/full tests/model launch are the next authorized work.

### Diagnostic implementation in progress — 2026-12-08

Grouped data preparation now deterministically authors the first eligible fresh
parameters after excluding known project algorithmic inventories, preserves the
exact held-in expanded draw-bank roster, pairs wording within logical groups and
reconstructs prompts, gold references, true token lengths and EOS during validation.
Twenty-four software data tests pass; fixtures establish software behavior only.
The preparation worker adds persistent per-attempt/aggregate work, read, write,
storage and retry caps, isolated gold-function QA and interrupted-publication
recovery. Its integration and resume-compatibility tests are running. Full
regression, model execution/parity/statistics implementation and real launch
remain outstanding; no new model-quality result exists.

Real data preparation subsequently completed:768 conversations in512 groups,
with224 gold functions passing all1,792 isolated tests. Nine frozen inventories
provide1,952 exclusion keys; prompts/reference answers fit130/96 tokens maximum.
Exact held-in IDs, group pairing, EOS and finite preparation caps pass independent
checks. Focused preparation/recovery and tiny-tensor inference/legacy-resume tests
pass; repository Ruff passes and full pytest is running. No model inference or
new training has launched. The model executor and grouped statistical analysis
still need implementation. [Current protocol and evidence](block8_commitment_diagnostic.md).

### Four-mode executor sealed; full regression pending — 2026-12-08

The complete executor and grouped analysis are now implemented and sealed at
ecebcdaa against the prepared768 conversations/512 groups. It gates3,072 complete
outcomes on96 parity checks, preserves physical8/all32 native updates, keeps one
model resident, and enforces the selected two-attempt aggregate budgets. Exact
per-case recovery, source/library contracts, strict EOS/content scoring and all16
family-stratified paired contrasts are implemented. Eleven focused CPU tests pass,
including interrupted-case replay and retained charges; Ruff passes. The full
885-test suite is running before actual Spark parity/inference launch. A preliminary
partial suite for the earlier preparation-only source was intentionally superseded
and preserved; no full pass or new model-quality result is claimed. The selected
experiment's full scope and hierarchy remain unchanged.

### GPU preflight fails numerical gate; precision controls selected — 2026-12-08

Full software validation passed882 tests/three optional CUDA skips; Ruff passed.
A CPU-hidden planning metadata mismatch was identified and preserved without
model work; a GPU-visible successor carries identical data/source/weights/scoring/
caps and prior planning charges. It loaded the expected16.5GB adapted model on
GB10. The first cached/full BF16 prefix passed geometry/finite/36-layer/all32
checks but failed the original raw-logit tolerance: max0.3125, RMS0.0458422,
relative L2 0.0158586,2.56358% outside and0/8 argmax disagreements. No full answers
were evaluated; three forwards/one model attempt were consumed. The failure and
charges remain unchanged. This is not a model-quality or confirmed cache-bug result.

Select three fixed prefixes and four numerical controls: default BF16, math BF16,
math BF16 with reduced GEMM accumulation disabled, and math FP32 without TF32.
Add causal-cache and repeat controls; inspect logits/distributions/layer states
while retaining all32 native updates. This bounded calibration is not yet run;
it must precede interpreting the full four-mode study or selecting new training.
[Measured preflight and evidence](block8_gpu_preflight_2026-12-08.md).

## Completed coverage scaling and objective diagnosis — 2026-12-10

| Fixed comparison | Replay128 | Broader512 |
| --- | ---: | ---: |
| Fresh native8 long /256 | 222 | 232 |
| Same-backbone causal long /256 | 254 | 256 |
| Native8 sorting /32 | 1 | 13 |
| Native8 code /128 | 125 | 123 |
| Reused native8 short /128 | 95 | 94 |

The +3.91pp paired long effect has descriptive95% case interval[1.56,6.25]pp,
but fails the registered5pp practical gate. One seed per arm does not measure
seed uncertainty. Causal and commit1 controls show a remaining native8 gap;
no architectural ceiling or speed conclusion follows. Full independent closure
passes. [Coverage report](block8_coverage_scaling_results_2026-12-10.md).

A subsequent fixed-weight diagnostic completed18 actual8B batches/144 first-and-
terminal views from80 existing groups with zero optimizer updates and an unchanged
full a7cb142a fingerprint. Weighted latent/native hierarchy gradient norm medians
are49.78 fitting/5.59 development/728.16 rehearsal, with weak negative cosines.
These raw gradients precede AdamW/clipping/rounding; they motivate an ablation
without proving harmful updates. Gold-prefix positions score929/930, with no
training-default/eval-Math top1 differences; middle blocks were not sampled.
Peak allocated CUDA68.66GB establishes this diagnostic's feasibility, not full
optimizer restore. Its closed audit passes. [Diagnostic report](block8_objective_diagnostic_results_2026-12-10.md).

Select matched new1,000-update latent0.1-versus0.01 arms from common a7cb weights,
all32 hierarchy updates/all16 positive losses/full8B training unchanged. Include
fresh512 long/256 short panels, common-initial and final causal controls and
all-block oracles. Implemented workflow is under focused software validation;
full pytest/Ruff, actual8B two-process recovery gate and resource admission remain
required before quality training. No new scientific result or launch is claimed.
Verified lossless local archival of three superseded completed recoveries frees
39.77GB while preserving newest states, immutable manifests and failed outcomes.
See [prospective pilot](block8_latent_weight_pilot.md).
## Provisional information priorities after current results — 2026-12-11

The user asks which next experiments would supply the most new information.
Leading conditional direction is normalized later-position token supervision
versus uniform CE under the unchanged physical8/all32 hierarchy, if the pending
all-block oracle localizes late-slot errors. Required four-suite structured metrics
remain additional to language/retention; a matched trained hierarchy ablation
would address architectural contribution. Further unique-problem scaling is a
separate alternative if generalization dominates.

A direct sealed-bank audit matters: long training views already include568 first,
2862 middle and570 terminal windows (4000 total/3584 unique windows). Short views
also include447 middle windows. The earlier diagnostic omitted middle windows;
training did not. Avoid recommending middle-block coverage as though absent.
Prior commitment-width/curriculum tests already ran. No intervention is selected
before final causal/oracle/paired closure, and the live study is unchanged.
[Detailed conditional priorities](block8_next_directions_2026-12-11.md).
