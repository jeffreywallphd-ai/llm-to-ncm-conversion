# Block8 maze orientation and paired wall edits

Both matched 1,000-update fits completed and passed the independent raw
evaluation audit. The crossed-orientation arm scored **0/24** paired
wall responses, compared with **1/24** for balanced exposure and **0/24**
for concentration. All three registered primary gates failed. Both new
checkpoints passed matched language retention. The crossed checkpoint
also passed its Sudoku and legacy protection guard. The balanced
checkpoint's free Sudoku digit score fell below that guard's floor.
[EDR-0006](experimental_decision_records/EDR-0006-block8-maze-orientation.md).

## Intervention and controls

Both fits started independently from the same uniform1000 export with
fresh optimizers. They retained physical8, commit8, all 32 hierarchy
updates, the ordinary native objective and the 0.1 latent and causal
anchor weights. Each trained 251 selected tensors containing 814,839,840
parameters. Every supervised token, mask and EOS anchor matched at each
update. The schedules each contained 8,000 views, 54,069 answer positions,
2,289 EOS anchors and 3,955,576 native input positions. Maximum native
input length was 2,329.

Both schedules contained 101 east and 101 south starts. Balanced exposure
kept each training topology in one orientation. Crossed exposure exchanged
80 starting views so that 40 topologies appeared in both orientations.
Each exchange preserved its canonical eight-move labels and each root's
draw count. All later views and non-maze draws matched. The shared target
overlay added 48 frozen teacher/codec rows to 1,255 existing rows, with
four actual tensor-alignment and causal-invariance checks.

The evaluation audited 1,896 new passes and 4,104 exact reuses. It retained
the legacy Sudoku, graph, maze, ConceptARC and language/code panels and
added 12 transposed prompts and 24 independent two-wall-edit pairs.
The pairs changed the required move at position one or five while keeping
the preceding route, shortest route length and tokenized prompt length
matched. Each size-by-pivot stratum contained six pairs. Whole related
maze groups stayed in their original split.

All profiles used greedy non-thinking BF16 generation, uncached Math SDPA
and genuine EOS. Native profiles committed eight tokens per hierarchy
traversal. Causal profiles generated one token per traversal. Original
Qwen used the pinned base revision. Its 216 legacy passes were reused
under the identical contract, and its 60 new maze passes were measured.

## Paired wall response

A paired response requires both answers to pass admission and emit the
two correct moves immediately after the wall intervention. Prefix execution
also requires every move through that pivot to execute correctly.

| Checkpoint and decoding | Opening pairs /12 | Later pairs /12 | All pairs /24 | Correct executed prefixes /24 | Both mazes solved /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, fresh | 0 | 0 | 0 | 0 | 0 |
| Concentrated native8, fresh | 0 | 0 | 0 | 0 | 0 |
| Concentrated causal, fresh | 0 | 0 | 0 | 0 | 0 |
| Balanced native8 | 1 | 0 | 1 | 1 | 0 |
| Balanced causal | 0 | 0 | 0 | 0 | 0 |
| Crossed native8 | 0 | 0 | 0 | 0 | 0 |
| Crossed causal | 0 | 0 | 0 | 0 | 0 |

The crossed arm required 12/24 responses, including eight opening and
three later pairs, at least four net gains against each reference and
additional executed-prefix gains. Its net paired change was −1 against
balanced and zero against concentration. Both native schedules admitted
all 48 edited prompts. Format admission therefore left a substantial
transition-prediction deficit on these inputs.

Transposed and original entrances were both correct on 1/8 development
root pairs for each new native checkpoint and 0/8 for concentration.
On four exposed root pairs, crossed native scored 1/4 and balanced and
concentrated native each scored 0/4.

The separate Astra 6.3 xhigh review independently reconstructed the new
roster and found zero individual complete maze solves across all 60 new
cases. Crossed got both first decisions correct on three opening pairs,
then failed the second move on every one. Both new native checkpoints
reached the correct four-move prefix on both members of six later pairs.
Every such pair required west on one member. No adapted profile emitted
north or west anywhere in its first 384 edited-maze moves, against 22 west
and 14 north reference moves. Forty-seven of the 48 reference eight-move
strings appeared in fitting. These diagnostics motivate distinguishing
conditional state use, directional coverage and within-block coordination.

Only 202 of 8,000 training draws began a maze, and the 80 changed views
affected the conditioning of 640 of 54,069 supervised positions. Forty-seven
crossed starting prompts had no later view in that same orientation.
Exposure adequacy and coherent state supervision therefore remain open
questions for a successor experiment. Original Qwen repeated `NESW` to the
96-token cap on all 60 new cases, with zero genuine EOS.

## Complete solutions and within-block behavior

Development cells give admitted and solved whole roots. A ConceptARC
solve requires all three queries within its root.

| Checkpoint and decoding | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Solved /28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 / 0 | 3 / 2 | 0 / 0 | 4 / 0 | 2 |
| Ordinary native8, reused | 7 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Concentrated native8, reused | 8 / 0 | 8 / 4 | 8 / 0 | 3 / 0 | 4 |
| Concentrated causal, reused | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |
| Balanced native8 | 8 / 0 | 8 / 4 | 8 / 0 | 3 / 0 | 4 |
| Balanced causal | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |
| Crossed native8 | 8 / 0 | 8 / 4 | 8 / 0 | 3 / 0 | 4 |
| Crossed causal | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |

Both new native checkpoints solved all four exposed Sudoku roots and all
four exposed graph roots, with zero exposed maze or ConceptARC solves.
Both new causal profiles solved zero exposed Sudoku, maze and ConceptARC
roots and all four graph roots. Concentration previously solved 4/4 exposed
Sudoku roots in native mode and 1/4 with causal decoding.

| Checkpoint and decoding | Legal first-eight maze moves /64 | Free Sudoku missing digits /328 | Correct-prefix Sudoku missing digits /328 |
| --- | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 0 | — |
| Ordinary native8, reused | 19 | 119 | 253 |
| Concentrated native8, reused | 18 | 127 | 241 |
| Concentrated causal, reused | 16 | 119 | — |
| Balanced native8 | 22 | 113 | 238 |
| Balanced causal | 22 | 122 | — |
| Crossed native8 | 19 | 125 | 244 |
| Crossed causal | 22 | 119 | — |

The maze score requires admission and counts consecutive legal,
non-revisiting moves, capped at eight. Crossed needed 30/64 and improvements
on at least four roots over concentration. It improved three roots and
gained one move overall. Its whole-root bootstrap interval for mean moves
gained was −0.375 to 0.625. Balanced and crossed differed by three moves
on one root. The balanced free Sudoku score of 113/328 was below the
118-digit guard floor used for the primary crossed checkpoint.

Correct-prefix replay supplies the reference history before each active
block. Of 25 development maze blocks, concentration and balanced each
produced three legal and exact tuples, while crossed produced two.
Unsupported-move block counts were 14, 16 and 17 respectively. Counts
with individually supported moves but an incompatible tuple were eight,
six and six. Correct move values totaled 93/180, 86/180 and 81/180.
Balancing and crossing this exposure therefore left early and later
transition errors under correct histories.

## Language retention

| Checkpoint and decoding | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Genuine EOS /96 | Native late slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Concentrated native8, reused | 45 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Concentrated causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Balanced native8 | 44 | 26 | 13 | 31 | 96 | 1,754/1,793 |
| Balanced causal | 63 | 28 | 31 | 32 | 96 | — |
| Crossed native8 | 45 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Crossed causal | 63 | 28 | 31 | 32 | 96 | — |

All four new profiles passed their matched language-retention gates.
Native quality still trailed the causal profiles on long answers and
sorting. The preceding auxiliary-loss study lost three sorting roots
through slot-eight errors. Balanced recovered two and crossed recovered
all three, while balanced lost another sorting case elsewhere. These
changes occurred alongside both removal of auxiliary penalties and
different maze exposure, which limits mechanism attribution.

## Training, recovery and scientific scope

| Fit | Updates | Position-weighted native CE | Position-weighted causal CE | Average seconds/update | Fit-stage seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 1,000 | 0.187958 | 0.122840 | 17.226 | 17,363.9 |
| Crossed | 1,000 | 0.187930 | 0.122747 | 17.178 | 17,318.7 |

The gradient norm exceeded the clip threshold on 898 and 897 updates.
Low fitting losses coexisted with failed paired response and zero complete
maze solves. Each fit's largest-input feasibility gate reproduced the
second and third optimizer updates exactly after a fresh-process restore.
Peak measured gate allocation was 28,228,214,784 bytes. Each final export
verified 329 shards and 16,501,813,920 bytes before successful optimizer
payload retirement. All failed preparation and validation evidence remains
preserved. The independent guardian completed successfully.

Full software validation passed 1,105 tests with seven optional skips and
three fork warnings. Ruff and four focused actual-tensor tests passed.
The closed evaluation audit verified raw outcomes, ownership, reuse and
all registered comparisons. Evaluation reserved 124,320 calls and observed
54,085 actual model calls. The two new endpoint evaluations took about
10,620 seconds each, with another 362 seconds for fresh concentration
maze passes and 916 seconds for fresh base Qwen passes.

This study used one training seed and repeated legacy development roots.
The new wall-edit pairs supply additional held-out tracking evidence.
Architectural attribution requires matched task-adapted causal training,
retrained hierarchy controls and independent confirmation. Physical16 and
fresh8 remain conditional on stronger native Block8 solving and retention.

## Immutable evidence

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan | `faf7b7850efdb228bfde9fb32016189e191028b99f24951fbec5a6c40ee43f6c` |
| Scientific implementation | `2937f0c0878cf7bc3ffd944c67fab67f7f1d303a5ec3de24c1a179ac9c463b53` |
| Evaluation report | `e5b51640d2238ff3d313268b31074378526e02c091e0721a3934baca78e9f841` |
| Independent raw audit | `dbf80f36c01c0132069f7f0d9cc75c18ff005367ed8ec72997bca698982d9f5e` |
| Astra 6.3 xhigh results review | `457355d431c48e7a2a7ee3c1de5c2ce4487b873c3ca5290aa19ea111b2419a80` |
| Balanced full-weight fingerprint | `c108edce3c18b6932b89777cf2d04bd247c11e67c8450073dc9395807b78c729` |
| Crossed full-weight fingerprint | `8fbf3ecd61ec88743bc35b47c05e2c23ba5bc5118c64df3dd61992cd3bad5101` |

Local manifests and raw model outputs remain outside the public repository.
