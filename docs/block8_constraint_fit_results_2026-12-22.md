# Block8 slot-wise and joint legality supervision

Joint legality yielded **21/64** legal first-eight maze moves on the eight
development roots. Slot-wise legality yielded **22/64** and the concentrated
control yielded **18/64**. The joint arm missed all three registered maze
progress targets. It gained three moves on one root over concentration and
lost one move in total against slot-wise supervision. Both new native
profiles solved zero development Sudoku, maze and ConceptARC roots. Both
missed matched language retention. [EDR-0005](experimental_decision_records/EDR-0005-block8-constraint-fit.md).

## Complete solutions and admission

Each development cell gives admitted and solved whole roots. Admission
requires syntax and genuine EOS. A ConceptARC solve requires all three
queries within its root. Earlier checkpoints use their exact same prompts,
decoding, limits and scorer. The two new checkpoints each have separate
native and same-weight causal profiles.

| Checkpoint and decoding | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Solved /28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 / 0 | 3 / 2 | 0 / 0 | 4 / 0 | 2 |
| Ordinary native8, reused | 7 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Concentrated native8, reused | 8 / 0 | 8 / 4 | 8 / 0 | 3 / 0 | 4 |
| Concentrated causal, reused | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |
| Slot-wise native8 | 8 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Slot-wise causal | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |
| Joint-legality native8 | 8 / 0 | 8 / 4 | 8 / 0 | 2 / 0 | 4 |
| Joint-legality causal | 8 / 0 | 8 / 4 | 8 / 0 | 4 / 0 | 4 |

| Checkpoint and decoding | Exposed Sudoku /4 | Graph /4 | Maze /4 | ConceptARC /4 |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 1 | 0 | 0 |
| Concentrated native8, reused | 4 | 4 | 0 | 0 |
| Concentrated causal, reused | 1 | 4 | 0 | 0 |
| Slot-wise native8 | 3 | 4 | 0 | 0 |
| Slot-wise causal | 0 | 4 | 0 | 0 |
| Joint-legality native8 | 4 | 4 | 0 | 0 |
| Joint-legality causal | 0 | 4 | 0 | 0 |

The joint native arm met the 3/4 exposed Sudoku minimum, admitted all eight
development mazes and retained the complete solve count in each suite. The
per-suite net gains were all zero. Its macro solve change was zero against
the registered 12.5-point threshold.

## What changed within a block

| Checkpoint and decoding | Legal maze prefix moves /64 | Dev Sudoku missing digits, free /328 | Dev Sudoku missing digits, correct-prefix /328 |
| --- | ---: | ---: | ---: |
| Base Qwen causal, reused | 0 | 0 | — |
| Ordinary native8, reused | 19 | 119 | 253 |
| Concentrated native8, reused | 18 | 127 | 241 |
| Concentrated causal, reused | 16 | 119 | — |
| Slot-wise native8 | 22 | 130 | 250 |
| Slot-wise causal | 24 | 115 | — |
| Joint-legality native8 | 21 | 134 | 252 |
| Joint-legality causal | 24 | 118 | — |

The maze metric gives zero when an answer fails admission. It counts
consecutive legal moves before a wall or revisit, capped at eight. No
profile reached the goal on a development maze. Both new causal profiles
produced fewer moves than the shortest solution on all eight mazes. The
joint native arm needed 30 total legal prefix moves, at least eight more
than slot-wise, and improvement on at least four roots over concentration.
The whole-root bootstrap interval for mean moves gained was 0.000 to 1.125
against concentration and −0.750 to 0.375 against slot-wise. These
intervals describe this small repeated tracking panel.

All three native checkpoints started east on all eight development mazes,
including the three south-only entrances. The fitting schedule contained
135 east starts and 67 south starts among 202 start draws. All 40 repeated
focal starts were east. Direction was correlated with exposure on this
schedule. Balancing the starts would directly test whether the model
reads the maze entrance under conflicting direction priors.

Correct-prefix replay feeds the reference blocks before the active block.
On the 25 development maze blocks containing moves, the concentrated,
slot-wise and joint native checkpoints produced respectively **3, 3 and 2**
legal tuples. Their counts of blocks containing individually unsupported
moves were 14, 12 and 13. Blocks where every move was individually supported
but the tuple was incompatible were 8, 10 and 10. On the 12 exposed maze
blocks the corresponding legal-tuple totals were 4, 5 and 3. All eight
incompatible development blocks from concentration remained incompatible
in both new arms. Joint native move accuracy on slots seven and eight
fell to 5/40, from 13/40 for concentration and 14/40 for slot-wise.

On the 154 correct-prefix development Sudoku blocks containing missing
digits, legal tuple counts moved from 102 to 113 and 115. Exact tuple counts
moved from 90 to 98 and 99. The joint arm met both registered Sudoku digit
floors at 252/328 with correct previous blocks and 134/328 in free
generation. The gap persisted alongside zero complete development Sudoku
solves. The same joint weights reproduced all 169 missing digits of the
four exposed boards with native free decoding.

## Language retention

| Checkpoint and decoding | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Language EOS /96 | Native late slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Uniform native8, reused | 43 | 26 | 12 | 32 | 96 | 1,748/1,793 |
| Ordinary native8, reused | 44 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Concentrated native8, reused | 45 | 26 | 14 | 31 | 96 | 1,755/1,793 |
| Concentrated causal, reused | 63 | 28 | 31 | 32 | 96 | — |
| Slot-wise native8 | 41 | 26 | 11 | 31 | 96 | 1,752/1,793 |
| Slot-wise causal | 63 | 28 | 31 | 32 | 96 | — |
| Joint-legality native8 | 42 | 26 | 11 | 31 | 96 | 1,753/1,793 |
| Joint-legality causal | 63 | 28 | 31 | 32 | 96 | — |

Both causal profiles passed the matched retention gate. Both native profiles
lost 3/32 sorting cases against concentration and ordinary supervision,
exceeding the allowed five percentage points. Both lost the same three
sorting roots. Each contained exactly one mistake with correct earlier
blocks, in slot eight. Slot-wise native8 also fell 4/64 on complete long
answers against concentration. Both native profiles passed the aggregate
late-slot threshold. The sealed comparison required retention across both
arms as well as the individual puzzle checks, so its shared guard failed.
[Exact base-Qwen reuse register](base_qwen_baseline.md).

## Matched fit and independent audit

Each arm used the same initialization with a fresh selected-state optimizer,
1,000 updates of eight training views, all 32 hierarchy updates,
54,069 supervised positions, 2,289 EOS anchors and 1,255 reused frozen
teacher/codec targets. The two added loss terms differed only in how they
combine the same verified legal possibilities. The forward interface and
both inference policies were unchanged.

Position-weighted native training CE over the full schedule was 0.18810
for slot-wise and 0.18825 for joint. On the last 100 updates, maze joint
NLL per total supervised position was 0.04652 and 0.04238 respectively.
The joint training penalty decreased under the joint objective. The
greedy correct-prefix maze legality and complete-solve metrics failed to
improve correspondingly.

| Arm | Fit seconds | Evaluation seconds | Evaluation model calls | Export bytes |
| --- | ---: | ---: | ---: | ---: |
| Slot-wise | 17,518 | 10,362 | 48,480 | 16,501,813,920 |
| Joint legality | 17,350 | 10,264 | 48,480 | 16,501,813,920 |

Fresh-process CUDA continuation reproduced two complete updates for each
arm with all 251 selected tensors, a 2,329-position view and 26.29 GiB peak
allocation. Both 329-shard exports passed full verification before
successful optimizer payload retirement. The independent guardian completed
56,341 polls. Software validation passed 1,098 tests, with seven optional
skips, and four targeted tensor checks plus Ruff.

The separate recount verified both owners and 1,296 new evaluation passes.
It carried forward 4,104 identical prior passes, including all 216 pinned
base-Qwen passes. Code scoring used the isolated runner. The recount issued
zero model calls and executed zero generated programs.

After both fits and the audit closed, the storage pass verified 987 shard
paths from three completed exports. Byte-identical shards now share
storage. Rechecking the payloads and owner receipts preserved every export
path and increased free space from 66.94 GB to 96.01 GB.

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan | `23956b0eb188507473b24affadde61d13c6c153f2004e78bc511d622c9d79bc3` |
| Comparison report | `5c023596de9299f4a4f7ea82d4c65add6c7924c06559d686a19b70385b4bd587` |
| Evaluation audit | `97ce27581a97e85b439daa02218e5ad8c9cee01ae2058d616d7d1ff50399bd0a` |
| Independent results review | `55b5ee19f865046cb28a7eb99cd44e1d63ffebadbd926d948b9791f537ccae29` |
| Closed export storage verification | `df7d18f169b8aba29a586df6a48f2d94e01a13a25eeaf7a552134fd2c15f176d` |
| Slot-wise endpoint weight fingerprint | `e524475e138808d5aa3cda0238ba4a183ff80e9a72136517bb40c10d668f910b` |
| Joint endpoint weight fingerprint | `cdfaddbabab5e6f22bc6848399723f2016ca3b0f243f09522b305f5f80fed1fb` |

The experiment used one update seed and repeatedly evaluated the same
development roots. The supports encode local validity conditional on
reference history. Maze supports include reversals and do not measure
distance to the goal. All 12 ordinary graph decisions agreed across the
ordinary, concentrated and new profiles under both decoders. A separate
task-adapted causal Qwen control, a retrained hierarchy control and independent
confirmation roots are needed for architecture attribution. Fresh Block8
and Block16 training are still pending. The next Block8 decision should
account for transition learning, longer-range task progress and interference
with sorting.
