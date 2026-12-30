# Base Qwen evaluation baseline

## Current matched control

All 1,642 original-Qwen contracts are complete and independently audited.
The shorter-goal study reused 1,194 earlier measurements and completed its
448 new questions. EDR-0013 carries forward all 1,642 identical contracts.
Each result retains its checkpoint, data, decoding and scoring contract.
[Machine-readable tracking baseline](base_qwen_tracking_baseline.json),
[audited comparison](block8_short_goal_results_2026-12-29.md).

| Measurement | Original Qwen causal, reused |
| --- | ---: |
| Sudoku, legacy complete roots | 0/8 |
| Graph search, legacy complete roots | 2/8 |
| Maze planning, legacy complete roots | 0/8 |
| ConceptARC, legacy complete roots | 0/4 |
| Sorting, sequence pairs | 55/64 |
| Independent movement, sequence pairs | 11/32 |
| Doubled movement, sequence pairs | 10/32 |
| Pooled sequence pairs | 76/128 |
| Long language answers | 63/64 |
| Functional code | 32/32 |
| Distant maze J2 pairs | 0/64 |
| Distant maze J8 pairs | 0/64 |

All 448 newer maze outputs reached the 32-token cap. Movement syntax passed
on 309/448, genuine EOS appeared on 0/448 and admission passed on 0/448.
These scores include stopping, formatting and route errors at that horizon.
J2 and J8 count both siblings correct through two and eight cell moves,
with required admission. ConceptARC requires every query within a root.
The panels provide development tracking evidence. Independent task-fine-tuned
causal controls and a trained hierarchy ablation remain publication requirements.

## Earlier-slot access comparison completed

EDR-0010 carries forward the 906 exact contracts from the closed
learned-relation study and completed 288 new causal sequence measurements.
The original model completes 55/64 sorting pairs, 21/64 movement pairs
and 76/128 pooled pairs. The movement result contains 11/32 independent
and 10/32 doubled families. This brings the matched control to 1,194
measured questions. EDR-0011 reuses that complete control.
The unchanged four-suite row remains 0/8 Sudoku, 2/8 graph, 0/8 maze
and 0/4 ConceptARC, with 31/32 legacy sorting and 32/32 functional code.
Independent task-fine-tuned causal controls remain part of the
publication-attribution requirements.
[EDR-0010](experimental_decision_records/EDR-0010-block8-prefix-scan.md).
[Audited sequence comparison](block8_prefix_scan_results_2026-12-26.md).

## Learned-relation comparison completed

EDR-0009 carries 842 exact Qwen contracts and adds 64 fresh directed-graph
switch prompts, giving 906 measured contracts. On the fresh panel Qwen
admits 36/64 answers, completes 19/64 individual queries and completes
0/32 paired families. The output contract requires a short answer and
genuine EOS. Its admission failures qualify comparisons of raw totals.
The fresh native candidate and matched predecessor each admit 60/64,
complete 30/64 and complete 0/32 paired families.

The reused legacy development results are 0/8 Sudoku, 2/8 graph search,
0/8 maze and 0/4 ConceptARC. Language remains 63/64 long and 28/32 short
answers, with 31/32 sorting, 32/32 functional code and 96/96 genuine EOS.
Carry each result forward with its identical checkpoint, data and inference
contract. The local progress index binds the complete 906-contract control.
[Audited learned-relation results](block8_learned_relations_results_2026-12-26.md).

## Spatial-input crossover

The 2026-12-25 crossover measures 422 fresh Qwen contracts and reuses
420 exact prior contracts, giving 842 measured prompt sequences.
The checkpoint remains Qwen/Qwen3-8B at revision
`b968826d9c46dd6066d109eabc6255188de91218`. The current stage-owner
supplement binds freshness independently of inherited report aliases.

On each 128-query held-out paired-goal panel, raster and table inputs
yield zero admissions, zero paired exact first eights and zero solves.
All answers hit the 96-token cap without EOS. Raster movement syntax
passes on 128 answers and table syntax on 84. All parseable answers hit
a wall by action three. The other 44 table answers fail format. These
measurements combine interface, stopping and route errors at the
frozen horizon. A different horizon needs its own evaluation contract.

The legacy results carried into both views are 0/8 Sudoku, 2/8 graph,
0/8 maze and 0/4 ConceptARC complete roots. Language retains 63/64
long, 28/32 short, 31/32 sorting, 32/32 code and 96/96 genuine EOS,
with 7/11 arithmetic. The 204 unchanged semantic rows in the logical
table legacy projection share their identical prior measurements.
The changed maze prompts and new fit/switch cases were measured once.
Architecture attribution requires a suitable task-fine-tuned causal
control and a retrained mechanism comparison.
[Audited crossover results](block8_spatial_input_results_2026-12-25.md).

## Paired-goal hierarchy-state comparison

The 2026-12-24 comparison reuses 276 matching Qwen passes and adds 144
new goal prompts, giving 420 measured prompts for the pinned causal
profile. Of these new prompts, 128 belong to 64 held-out paired-goal
families and 16 to eight exposed families. Qwen admits 0/128 held-out
answers, scores 0/64 paired exact first eights and solves 0/128 routes.
All 128 held-out strings satisfy movement syntax, hit the 96-token cap
without EOS and encounter an illegal action within three moves.
One of 16 exposed prompts is admitted, with zero solves.

Its legacy complete-root results remain 0/8 Sudoku, 2/8 graph, 0/8 maze
and 0/4 ConceptARC. The 63/64 long, 28/32 short, 31/32 sorting,
32/32 functional-code and 96/96 genuine-EOS measurements are identical
reuses. These panels use their own recorded output limits. Carry each
part forward only when its checkpoint, prompt and inference contract
match. [Audited comparison](block8_goal_state_results_2026-12-24.md).

## Ordinary-solution, concentrated-fit and joint-legality comparisons

The ordinary-solution study reused 192 exact base-Qwen3-8B passes. It added
24 ordinary queries on roots used to train the adapted models. The pinned
checkpoint used the same causal decoding, tokenizer, limits and scorer.
[Audited comparison](block8_ordinary_supervision_results_2026-12-21.md).
The concentrated-fit comparison reused all 216 base Qwen passes under that
same contract. [Concentrated-fit results](block8_concentrated_fit_results_2026-12-21.md).
The joint-legality study reused those same 216 passes and measured zero
new base Qwen passes. Base Qwen admitted zero development mazes and scored
0/64 under the added legal-prefix metric.
[Joint-legality results](block8_constraint_fit_results_2026-12-22.md).

| Suite | Held-out ordinary admitted | Held-out ordinary solved | Training-root ordinary admitted | Training-root ordinary solved |
| --- | ---: | ---: | ---: | ---: |
| Sudoku | 0/8 | 0/8 | 0/4 | 0/4 |
| Graph search | 3/8 | 2/8 | 1/4 | 1/4 |
| Maze planning | 0/8 | 0/8 | 0/4 | 0/4 |
| ConceptARC | 4/4 | 0/4 | 4/4 | 0/4 |

The 96 reused language queries yielded 63/64 complete long answers, 28/32
complete short answers, 31/32 sorting passes, 32/32 functional code passes and
96/96 genuine EOS. Keep these exact results in future comparisons that reuse
this contract.

## Paired maze-orientation comparison

The 2026-12-23 orientation study carried forward all 216 matching legacy
Qwen passes and measured 60 new maze prompts with the pinned causal
profile. The new prompts comprised 12 transposes and 24 two-wall-edit
pairs. Qwen scored 0/24 admitted paired responses, 0/24 correctly executed
prefix pairs and 0/24 pairs with both mazes solved. Its original and
transposed entrance was jointly correct on 0/8 development and 0/4
training-root pairs. Keep the fresh and reused portions labeled in future
tables. [Audited comparison](block8_maze_orientation_results_2026-12-23.md).

## Copy-supervision comparison

The copy-supervision study reused 168 matching legacy puzzle and language
passes from pinned base Qwen3-8B. It ran the 24 new held-in prompts once
under the same causal decoding contract. The held-in panel contains four
whole roots for each suite. [Matched study results](experiment_summary.md#block8-matched-copy-supervision-results).

| Suite | Exact held-in copy roots |
| --- | ---: |
| Sudoku | 0/4 |
| Graph search | 4/4 |
| Maze planning | 1/4 |
| ConceptARC | 4/4 |

## Answer serialization assay

Base Qwen3-8B completed 240 passes in the answer
serialization assay on 2026-12-19. On the ordinary development tasks its full
scores were as follows. [Assay and matched uniform-checkpoint results](experiment_summary.md#block8-answer-serialization-assay).

| Suite | Legacy solved | Compact solved | Legacy admitted | Compact admitted |
| --- | ---: | ---: | ---: | ---: |
| Sudoku | 0/8 | 0/8 | 0/8 | 3/8 |
| Graph search | 2/8 | 0/8 | 3/8 | 0/8 |
| Maze planning | 0/8 | 0/8 | 0/8 | 6/8 |
| ConceptARC | 0/4 | 0/4 | 4/4 | 0/4 |

Admission requires the requested syntax and genuine EOS. The model exactly
copied 4/4 legacy ConceptARC controls. On the assay's shared language panel it
completed 63/64 long and 28/32 short answers, including 31/32 sorting answers
and 32/32 functional code passes. This assay used development roots and its
own frozen prompt and scoring contract.

## Prior direct-answer structured panel

Base Qwen3-8B completed all 452 structured cases. It solved **0/64 Sudoku,
0/64 graph search, 0/64 maze planning, and 0/86 ConceptARC tasks** under the
registered direct-answer protocol.
ConceptARC had 13 correct individual queries out of 258. Both development
format checks failed. The other profiles' progress is reported separately.
[Current comparison](experiment_summary.md#structured-control-comparison).

| Suite | Complete tasks | Queries with genuine EOS |
| --- | ---: | ---: |
| Sudoku | 0/64 | 11/64 |
| Graph search | 0/64 | 0/64 |
| Maze planning | 0/64 | 0/64 |
| ConceptARC | 0/86 | 258/258 |
| Development format checks | 0/2 | 0/2 |

ConceptARC requires all three queries for each root to pass. The evaluation used
the original `Qwen/Qwen3-8B` weights and tokenizer at revision
`b968826d9c46dd6066d109eabc6255188de91218`, with non-thinking prompts, greedy
one-token causal decoding, BF16, uncached Math SDPA, and genuine EOS required.
The graph outputs miss the required answer format and reach the token limit.
The maze answers make illegal moves, and the completed Sudoku boards violate
constraints. These results describe the measured prompts, format and generation
limits. [Original-control audit and error breakdown](block8_structured_original_control_2026-12-13.md).

## Language and code context

On the earlier four-mode diagnostic, base Qwen scored 253/256 on fresh canonical
long answers, 239/256 on their new-wording counterparts and 99/128 on fresh short
answers. Those are historical results on a distinct panel. The current
position-loss language comparison uses an adapted common-initial reference.
The answer serialization assay measured the base model on a 96-root subset
of that language panel. [Historical language and code comparison](block8_commitment_diagnostic_results_2026-12-09.md), [position-loss language comparison](block8_position_weight_language_results_2026-12-12.md).

For publication, compare the hybrid against independently fine-tuned causal
Qwen and a retrained Block8 hierarchy ablation on matching confirmation cases.
[Publication comparison design](block8_publication_comparison.md).

## Status reports and reuse

Include the base-Qwen row in interim updates and final outcome tables, even when
its results carry over. Label carried-forward results **reused**. Reuse an
audited result when the model and tokenizer, admitted case roster and prompts,
decoding and precision, context and output limits, and scoring match. Otherwise
measure base Qwen once on the new contract. When a matching result is pending,
use that label and show any relevant historical result with its own panel name.

The [machine-readable baseline](../configs/evaluation/base_qwen_control_v1.json)
registers the earlier direct-answer panel. Use the assay results above for
the newer matched development contract. [Assay report](experiment_summary.md#block8-answer-serialization-assay).
