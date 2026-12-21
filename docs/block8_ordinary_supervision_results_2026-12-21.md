# Block8 verified ordinary-solution supervision

The matched joint model in native8 raised ordinary admission from **8/28 to
25/28** and complete solutions from **3/28 to 4/28**. The additional solve was
one binary graph-search root. Every fitted decoding profile solved zero
ordinary Sudoku, maze or ConceptARC roots. They also solved zero training-root
problems in those three suites. The registered solve and training-root gates
failed. Pinned base Qwen3-8B solved 2/28 ordinary roots, both graph search.
[Experimental decision record](experimental_decision_records/EDR-0003-block8-ordinary-supervision.md).

## Matched puzzle results

Each ordinary suite cell gives **admitted / solved** whole roots. Admission
requires the requested syntax and genuine EOS. Solving also requires the task
constraints. ConceptARC requires all three queries for the root. The training-root
ordinary panel has four roots per suite.

| Checkpoint and decoding | Easy copies exact /28 | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Training-root ordinary solved /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 14 | 0 / 0 | 3 / 2 | 0 / 0 | 4 / 0 | 1 |
| Uniform native8 | 8 | 0 / 0 | 7 / 3 | 0 / 0 | 0 / 0 | 2 |
| Uniform causal | 12 | 0 / 0 | 8 / 4 | 0 / 0 | 0 / 0 | 1 |
| Causal copy, native8 | 8 | 0 / 0 | 7 / 3 | 0 / 0 | 0 / 0 | 2 |
| Causal copy, causal | 28 | 5 / 0 | 8 / 4 | 3 / 0 | 2 / 0 | 1 |
| Joint copy, native8 | 23 | 0 / 0 | 8 / 3 | 0 / 0 | 0 / 0 | 1 |
| Joint copy, causal | 24 | 7 / 0 | 8 / 4 | 5 / 0 | 0 / 0 | 0 |
| Causal ordinary, native8 | 8 | 0 / 0 | 8 / 4 | 0 / 0 | 0 / 0 | 4 |
| Causal ordinary, causal | 22 | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |
| Joint ordinary, native8 | 16 | 7 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Joint ordinary, causal | 22 | 8 / 0 | 8 / 4 | 7 / 0 | 4 / 0 | 4 |

The joint native model gained **59.38 macro points** in ordinary admission and
**3.13 macro points** in ordinary solving over its copy predecessor. The solve
gate required at least 12.5 macro points, two net non-graph gains, and gains in
two suites. The causal-trained model under causal decoding admitted all 28
ordinary roots and all 16 training roots. Its held-out graph count stayed at
four with one gained root and one lost root. All training-root solves shown in
the table were graph search. All four ordinary profiles selected the same
options on the eight development and four training-root graph queries. The
training-root graph targets had a 3:1 option split. One seed and a small,
repeated development panel limit inference from these paired outcomes.

The joint native model's easy maze copying fell from 8/8 to 0/8 as ordinary
maze admission rose from 0/8 to 8/8. Native ConceptARC admitted both
dimension-preserving roots and zero dimension-changing roots. Both categories
had zero solved roots. Dimension category coincides with the selected training
concepts on these four roots, which limits attribution.

## Errors with correct previous blocks

The joint ordinary native model reached 168/168 at Sudoku slot one. Every one
of those positions held a formatting token. Its known clues reached 319/320,
and its missing-cell digits reached 253/328. Assembly with the reference
number of blocks admitted all eight ordinary Sudoku roots and solved zero.
The same assembly solved zero of four training-root Sudoku problems.

All eight free ordinary maze outputs contained an illegal move. Correct-prefix
maze predictions matched 35/64 tokens in first blocks and 61/124 in later
blocks. Reference-bounded assembly admitted three roots and solved zero.
Native ConceptARC value tokens matched 383/403 while free outputs still had
wrong cells and formatting errors. The causal-trained model also failed on
all three training-root suites despite perfect admission. These findings point
to incorrect values and constraint violations across both decoding paths.

## Language and code retention

| Checkpoint and decoding | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Language EOS /96 | Native late slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 63 | 28 | 31 | 32 | 96 | — |
| Uniform native8 | 43 | 26 | 12 | 32 | 96 | 1,748/1,793 |
| Joint copy, native8 | 45 | 26 | 14 | 31 | 96 | 1,753/1,793 |
| Causal ordinary, causal | 63 | 28 | 31 | 32 | 96 | — |
| Joint ordinary, native8 | 44 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Joint ordinary, causal | 63 | 28 | 31 | 32 | 96 | — |

All four ordinary-trained decoding profiles passed retention against both
matched controls. The joint-native endpoint trailed pinned base Qwen by 19
complete long answers and 17 sorting answers.
Matched fine-tuned Qwen and a retrained hierarchy control remain prerequisites
for a causal claim about architecture.

## Training, evaluation and provenance

Both 1,000-step learners started from uniform1000. They used the same 8,000
draws in the same order, 54,069 supervised positions and 2,289 EOS anchors
as the copy study. Ordinary supervision covered 249 rows and 4,345 views. All
procedural answer tokens stayed identical. The selected ConceptARC answers
kept their lengths. The study rebuilt all 1,255 frozen targets and verified
causal alignment on one case from each suite. The schedule covered every block
of the 24 ordinary training-root queries. Of their 462 unique blocks, 429
appeared once. Those queries measure fit at the registered exposure.

The causal fit took 9,750 seconds and processed 3,937,774 charged source
positions. The joint fit took 17,672 seconds and processed 7,893,479 charged
source positions. In the joint fit, label-weighted native CE fell from 0.367
over steps 1–250 to 0.123 over steps 751–1,000. Lower fitted loss coexisted
with the failed training-root solve gate. The exact recovery probes passed
at 2,329 native positions with peak CUDA allocation of 23.7 GiB for the
causal arm and 26.3 GiB for the joint arm. The guardian recorded 74,714
polls, and the run charged 306.71 GB of writes. Verified exports preceded
retirement of the successful optimizer payloads.

The audit verified 1,608 new and 1,848 exactly reused passes across 11
profiles. Base Qwen reused 192 passes and completed 24 new ordinary
training-root queries. The six evaluation jobs took 43,702 seconds under the
uncached replay policy and fixed horizons. Software validation passed 1,090 tests with six
optional skips, Ruff, and three targeted tensor tests.
[Base-Qwen evaluation register](base_qwen_baseline.md).

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan | `05bb1a393c5c49f5a4fc4b37d6d19ab39760e7eba0297601d31574f4396608c8` |
| Comparison report | `a87901298168891b68f0ed3ff7ac8da486eface19d5624f342976bfa2a0b0246` |
| Evaluation audit | `23aca575d253fc83c8ac5cc1bed62dc4101f1017d60dbacce7097429ef375f14` |
| Fitting telemetry audit | `cc14770062b19e74fe410a1f1e8d383938cd04a9fa8ab117d52a12fce2e5eb49` |
| Native prefix audit | `17c9c76bc46c66ea86007a99bf62689442305d7687c78d1cd2a95f6eacb6831c` |
| Native cell recount | `d6497a16eaae5bd20fd29dc722d90fea8773982a606fc4e12b9178d51c6372d5` |

Continue at physical Block8. Solver-verified intermediate supervision is a
candidate for the next study. It would test whether learning constraint
operations improves the training-root solve gate and transfer on ordinary
prompts. The successor decision record will bind the comparison after review.
