# Block8 prefix-scan results — 2026-12-26

The fixed EDR-0010 experiment, raw audit and separate Astra 6.3 xhigh AI
results review are complete. The next experiment remains at Block8.

## Design and evidence

D is the local control and S is the strict-prefix arm. Both independently
continued P, the table-input step-1,500 checkpoint, for 768 updates with
fresh optimizer state and the same initialization, schedule and ordered
training views. Both retained all 36 original backbone blocks, 32 hierarchy
refinements and 16 codec losses. Each added the same 128-channel affine
module before final normalization. Their registered difference controls
access to earlier answer states in that module.

Each arm saw 6,144 views, 42,940 valid labels and 1,728 genuine terminal
anchors. The shared package included 256 complete sorting roots, 256
movement-copy roots and prior puzzle/language rehearsal. Training selected
72 Q/V, 179 hierarchy and 11 added tensors, totaling about 817 million
active parameters in an 8.25-billion-parameter model.

The audit verified 8,316 fresh outcome passes, 2,560 source-intervention
canvases and 3,624 exact current-control reuses. Original Qwen supplied
288 fresh sequence passes and 906 reused contracts. P supplied 864 fresh
sequence passes and 2,718 reused contracts. These comparisons use one
training seed and development tracking panels. The 16,284 historical
context entries overlap existing comparisons.

## Complete sequence execution

A pair succeeds when both members produce the complete required sequence
and genuine EOS. Each task has 64 held-out pairs. Native decoding commits
eight tokens per original-backbone traversal. Causal decoding uses the
same checkpoint with one-token feedback. Original Qwen uses its pinned
causal contract.

| Profile | Sorting pairs /64 | Movement-copy pairs /64 |
| --- | ---: | ---: |
| Original Qwen causal | 55 | 21 |
| P native | 17 | 0 |
| P causal | 60 | 15 |
| D native | 33 | 38 |
| D causal | 62 | 62 |
| S native | 35 | 43 |
| S causal | 62 | 61 |

S gains seven families and loses zero against D, giving +5.47 percentage
points with a nominal whole-family 95% interval of +2.34 to +9.38.
The registered minimum was twelve families overall and six on sorting.
Observed gains are seven overall, two on sorting and five on movement.
The primary gate fails. Six gains occur in unchanged-eighth families.
Their movement examples also use independently drawn actions, while the
changed-eighth movement examples repeat each action twice.

Both native arms admit all 128 held-out prompts per bank. S completes
13/16 exposed answers in each bank and passes both acquisition gates.
D completes 11/16 exposed sorts and 13/16 exposed move copies, missing
sorting acquisition by one free answer. Shared practice, continued Q/V
and hierarchy adaptation, and added capacity vary together against P.
The matched D/S contrast measures the incremental route choice at this seed.

D and S have identical paired first-eight counts of 62/64 on sorting and
64/64 on movement. All seven incremental S pair wins occur after the first
canvas. Independent movement remains difficult, with D at 9/32 and S at
13/32 pairs, versus their causal modes at 30/32 each. Exploratory first-error
inspection finds neighboring reference actions at the initial divergence
of all 39 D and 36 S failed move strings. Repeated actions and the small
alphabet limit the specificity of that observation.

## Late slots and measured source use

With correct earlier blocks, D and S make 67 and 65 errors among 4,096
sorting digits. Slots seven and eight account for 31 and 30 errors.
The reduction misses both the registered eight-error and 25% minima.
S makes 51 of its 55 movement replay errors on independent strings, with
42 in slots seven or eight.

The first-canvas signed source-exchange effect averages 0.00635, with a
nominal 95% interval from −0.00342 to 0.01660. Ten of 64 changed families
have positive signed effects, and there are zero greedy donor-direction
switches across 128 changed directions. Intact S and its same-weight local
reroute each achieve 126/128 paired first eights with zero discordance.
The signed and intact-use gates fail. The unchanged-eighth exchange check
records zero gains and zero losses. These measurements cover the first
canvas. Later-canvas influence remains an open mechanism question.

## Puzzle solving and genuine choices

The legacy development panel requires complete solutions and genuine EOS.
ConceptARC success requires all three grids in a task.

| Profile | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen causal, reused | 0 | 2 | 0 | 0 |
| P native, reused | 0 | 4 | 0 | 0 |
| D native, fresh | 0 | 4 | 0 | 0 |
| S native, fresh | 0 | 4 | 0 | 0 |

Both new native arms copy 8/8 supplied movement routes, compared with
P at 0/8. Their Sudoku copy completion falls from P's 3/8 to 1/8, with
4/8 admitted. Native directed graph pairs remain at 0/32. ConceptARC
content errors persist after format admission improves to 3/4 roots.

| Native table-goal profile | Correct first /128 | Correct first two /128 | Paired exact eight /64 | Complete routes /128 |
| --- | ---: | ---: | ---: | ---: |
| P | 99 | 86 | 0 | 3 |
| D | 87 | 82 | 0 | 1 |
| S | 86 | 83 | 0 | 2 |

At genuine opening forks, paired first actions decline from P's 15/32
to 6/32 in each fitted arm. Legacy table legal progress is P 48/64,
D 46/64 and S 44/64. The frozen report's progress gains of 28 and 26 use
the older concentrated reference at 18/64. Its passed transfer criterion
therefore requires that historical comparator when interpreted.

## Language, code and retention

| Profile | Long /64 | Short /32 | Legacy sorting /32 | Functional code /32 | EOS /96 | Arithmetic /11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | 7 |
| P native, reused | 43 | 26 | 12 | 31 | 96 | 6 |
| D native, fresh | 53 | 26 | 22 | 31 | 96 | 6 |
| S native, fresh | 53 | 26 | 22 | 31 | 96 | 6 |
| D and S causal, fresh | 64 | 28 | 32 | 32 | 96 | 8 |

The ten additional long-panel successes are the ten sorting gains in
that panel. Native late correct-history accuracy is D 1,772/1,793 and
S 1,773/1,793. Both pass the registered protected-quality conjunction.
The eleven-case native-versus-causal long gap remains material.

## Qualifications and operating observations

The audit supplement checks the proposal's net unchanged-eighth losses,
historical resampling seeds and prior-L retention independently of the
frozen report's candidate aliases. All three qualifications preserve the
failed registered component decision. Subgroup and exploratory intervals
remain development evidence at one training seed.

Both full-size selected-state continuation proofs reproduced updates two
and three exactly at 2,329 positions across 262 tensors and three optimizer
groups. Restore peaks were 26.31 GiB allocated and 26.72 GiB reserved.
The qualified scientific source passed 1,242 tests with 21 skips, eighteen
actual tiny-Qwen tensor checks and Ruff. Three existing fork warnings
remain recorded.

The first gate stopped at an inherited corpus-reader bound before model
loading. Its scoped repair used the registered 16 MiB allowance and
retained all 2,199 reverified target tensors. A later original-Qwen load
failed before scoring. Read-only clean file-cache release for closed model
files raised CUDA-visible free memory from 7.4 GB to 56.8 GB. The pinned
base fingerprint then verified and all 288 remaining passes completed.
The 56 GiB CUDA ceiling, 36/40 GiB cgroup high/max, disabled worker swap
and 16/12/8 GiB host thresholds remained in force. The final guardian
closed successfully.

## Recipe decision

Keep complete sequence practice and rehearsal provisional. Preserve
whole-family separation, acquisition checks, strict multiset/sequence/EOS
scoring, original Qwen and same-weight causal comparisons. Track genuine
maze choices and Sudoku copying alongside sequence gains. The prefix
module's component gate failed. Fresh8 and fresh16 training remain tied
to the Block8 transition evidence and the next Experimental Decision Record.

Plan SHA-256 is `caedc1c71894d6be320e32c745002801dca6d39091e66d2ccf358178d3d42764`.
Raw-audit SHA-256 is `580142d836e79e7d5965e3c0a915e3e5197508791af815a08b9cc80aa7d0241f`.
Independent AI-review SHA-256 is `0e61e2b3047a20f9bfb3a2e28a1a19e4967922dd1d9de4dd3859c755d171281d`.
[EDR-0010](experimental_decision_records/EDR-0010-block8-prefix-scan.md).
