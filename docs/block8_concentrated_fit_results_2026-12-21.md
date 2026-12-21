# Block8 concentrated training-root exposure

Increasing exposure on four Sudoku roots produced **4/4 native training-root
solves**, up from 0/4 in the ordinary-supervision control. The same trained
weights under causal decoding solved **1/4**. Both decoding modes solved
**0/4** exposed maze roots. The joint fit gate required at least 3/4 in each
suite. The native model solved the same four graph-search roots as the matched
ordinary control and gained zero complete held-out solutions. Both decoding
modes passed the registered retention checks.
[Experimental decision record](experimental_decision_records/EDR-0004-block8-concentrated-fit.md).

## Matched puzzle results

Each development cell gives **admitted / solved** whole roots. Admission
requires syntax and genuine EOS. Solving also requires the task constraints.
ConceptARC requires all three queries within a root. The development rows and
checkpoints for baseline and ordinary supervision were reused exactly.

| Checkpoint and decoding | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Development solved /28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pinned base Qwen causal, reused | 0 / 0 | 3 / 2 | 0 / 0 | 4 / 0 | 2 |
| Joint ordinary native8, reused | 7 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Joint ordinary causal, reused | 8 / 0 | 8 / 4 | 7 / 0 | 4 / 0 | 4 |
| Joint concentrated native8 | 8 / 0 | 8 / 4 | 8 / 0 | 3 / 0 | 4 |
| Joint concentrated causal | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |

| Checkpoint and decoding | Training-root Sudoku /4 | Graph /4 | Maze /4 | ConceptARC /4 |
| --- | ---: | ---: | ---: | ---: |
| Pinned base Qwen causal, reused | 0 | 1 | 0 | 0 |
| Joint ordinary native8, reused | 0 | 4 | 0 | 0 |
| Joint ordinary causal, reused | 0 | 4 | 0 | 0 |
| Joint concentrated native8 | 4 | 4 | 0 | 0 |
| Joint concentrated causal | 1 | 4 | 0 | 0 |

Native correct-prefix replay reproduced all four exposed Sudoku boards and
zero of eight development boards. It solved zero exposed or development mazes.
All eight development and all four exposed mazes under native free generation
contained an illegal move. Causal free generation made illegal moves on seven
development and all four exposed mazes. Its remaining development path missed
the goal. Native easy-copy exactness stayed at 16/28. Ordinary admission
increased from 25/28 to 27/28 while development solve counts stayed fixed.

The post hoc cell recount used the bound roster and hashed case outcomes.
With correct previous blocks, native accuracy on missing Sudoku digits
rose from 142/169 to 169/169 on exposed roots and fell from 253/328 to
241/328 on development roots. Free native decoding got 127/328 development
missing digits correct. The correct-prefix predictions retained 318/320
given clues and all 664 formatting and EOS tokens. Incorrect values within
the block and errors carried through generated history both remain visible.

With correct previous blocks, native maze move accuracy on the four exposed
paths rose from 48/92 to 79/92. Scoring each of the 13 remaining errors at its
reference coordinate found 12 moves into walls and one reversal. The first
mistake still hit a wall on all four paths. The ordinary and concentrated
joint endpoints agreed on all 12 graph choices in both decoding modes.
They chose the larger numeric vertex on seven of eight development queries.
That pattern warrants a shortcut check on independently balanced labels.

Training-root accuracy measures fit on exact prompts that received repeated
supervision. The held-out counts use a repeated development panel, one fitting
seed, and a schedule that trades breadth of donor blocks for focal exposure.
The observed Sudoku difference between native and causal decoding comes from
the same joint checkpoint and four exposed roots. A matched task-adapted
Qwen arm and a hierarchy mechanism control are still needed for architecture
attribution.

## Retention

| Checkpoint and decoding | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Language EOS /96 | Native late slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned base Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Uniform native8, reused | 43 | 26 | 12 | 32 | 96 | 1,748/1,793 |
| Joint ordinary native8, reused | 44 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Joint concentrated native8 | 45 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Joint ordinary causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Joint concentrated causal | 63 | 28 | 31 | 32 | 96 | — |

Both concentrated profiles passed retention against the corresponding
ordinary and uniform decoders. The native endpoint completed 18 fewer long
answers and 17 fewer sorting answers than pinned base Qwen on these panels.
All 18 native sorting failures also contained a wrong token with correct
previous blocks. Sorting slot accuracy fell from 191/192 at slot one to
175/192 at slot eight.
[Base-Qwen evaluation register](base_qwen_baseline.md).

## Fit, recovery and evaluation

The two schedules share the uniform1000 initialization, 1,000 fixed updates
of eight draws, 54,069 supervised positions and 2,289 EOS anchors. The
concentrated schedule reused all 1,255 verified teacher and codec targets,
raised the exposure of 99 focal blocks to ten each, and kept every previously
visited training row and root represented. It replaced 850 draws and used 755
fewer distinct donor blocks. Joint fitting processed 7,893,673 charged source
positions and took 17,401 seconds.

Across the fitted schedules, position-weighted native training CE was 0.19906
for ordinary supervision and 0.18702 for concentration. On the 403 identical
batches it was 0.19661 and 0.19811. On the 597 batches with remapped views it
was 0.20069 and 0.17966. The comparison measures fitted loss under the schedule
assignment. The changed batches contain different mixtures of prompts and
answer blocks.

The selected-state recovery gate restored the frozen-base checkpoint and
reproduced two complete continued CUDA updates at the registered longest and
mixed batches. Maximum input length was 2,329 positions. Fresh-process peak
allocation was 26.29 GiB. The verified deployable export contains 329 shards
and 16,501,813,920 bytes. The workflow retired the successful optimizer
payload after verifying the export. It completed with 28,083 guardian polls
and 65.51 GB of charged writes.

The evaluation took 10,212 seconds under the registered decoding and replay
policy and charged 48,480 model calls. The independent recount verified all
648 new passes and 3,456 exact reuses, including all 216 pinned Qwen passes.
Software validation passed 1,093 tests with six optional skips, three targeted
tensor tests, and Ruff.

After evaluation closed, a storage pass verified 1,316 shard paths across
four completed predecessor exports. Identical shard files now share local
storage. The operation rechecked the data and ownership receipts afterward.
Measured free space rose from 47.77 GB to 91.53 GB.

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan | `ff8f6f05e38cf9f5e577054d156d9972d184e462688cbf2046e72b81dbe72592` |
| Comparison report | `6ed8d71f50e09a8672e938761907b65fc5a615953621022eda8ed04d22bdca36` |
| Evaluation audit | `6d0af15fa206c72ab6072e705401776be7e07be253f483baa30c7891f4578729` |
| Fitting telemetry | `e8dbd2a053c98d8dca1d82fd20db4465822a8a21b22dc37d247734ebd0511959` |
| Full endpoint weights fingerprint | `7ffa69d49430a9510abd71ba5ca2688db7714ff480c87b75f48cb1a7c208555c` |
