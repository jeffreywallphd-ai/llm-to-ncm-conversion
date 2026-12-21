# EDR-0003 — Matched Block8 ordinary-solution supervision

- **Status** Completed on 2026-12-21
- **Date** 2026-12-20 UTC
- **Scale** 8 tokens
- **Predecessor** [Matched copy-supervision results](../experiment_summary.md#block8-matched-copy-supervision-results)
- **Outcome** [Audited ordinary-solution comparison](../block8_ordinary_supervision_results_2026-12-21.md)

Independent results review and next-experiment planning used separate Astra
6.3 xhigh agents. The copy study changed easy-copy accuracy and ordinary
admission. Every fitted decoder matched its uniform control on ordinary
solved roots. Joint native8 still failed every non-graph ordinary format
check. Correct previous blocks exposed an early deficit in maze and ARC.
Even Sudoku's improved prefix-controlled token accuracy produced zero
fully admitted ordinary roots.

| Candidate | Scientific question | Decision |
| --- | --- | --- |
| Matched verified ordinary solutions | Can direct problem-to-answer exposure improve complete solves within the same draw schedule? | Selected. Procedural target tokens stay identical while conditioning on the actual problem. |
| Solver steps as intermediate supervision | Does an explicit search or deduction trajectory teach constraints that a final answer alone fails to teach? | Reserve for a direct-supervision failure. Solver-trajectory training helped Sudoku and Zebra on a separate synthetic benchmark. [Shah et al.](https://papers.nips.cc/paper_files/paper/2024/hash/67b31ca159553d5593e62d7b998d63ea-Abstract-Conference.html). |
| Joint within-block consistency objective | Can coupling the eight decisions repair an ordinary gap that persists with correct previous blocks? | Prioritize if verified solutions improve the matched causal arm and leave the native gap. Sequence-level supervision has improved a different non-autoregressive translation setting. [Shao et al.](https://aclanthology.org/2021.cl-4.29/). |

## Fixed paired treatment

Start both learners separately from uniform1000 with fresh optimizer state.
Use the completed copy learners as the matched exposure controls. Keep the
same 72 causal and 251 joint trainable tensors, objectives and deterministic
CUDA policy. Joint training keeps native CE, frozen-code weight 0.1 and
causal anchor weight 0.1. Native inference physically commits eight tokens,
uses all 32 hierarchy updates and traverses the original backbone once.

Use the copy study's 1,000 draws of eight views, label slots and EOS anchors.
Retain 1,500 short and 1,500 long rehearsal views. Replace copy prompts with
ordinary prompts for the 64 Sudoku, 60 graph and 62 maze roots. Their target
token sequences, including EOS, are identical. Use ordinary targets for
the 21 ConceptARC roots whose three answer lengths match their copy controls.
Retain all three copy queries on the ten remaining ARC roots. The treatment
changes 249 rows and 4,345 views. It retains 655 ARC copy views. Both arms
receive 54,069 supervised positions and 2,289 EOS anchors. Report the change
in source-token work separately. The static tokenizer admission found a
maximum native input of 2,329 positions.

Reverify source identity, training-only membership, complete ARC roots,
prompt separation, legacy serialization and EOS. Check Sudoku with bounded
MRV uniqueness search, graph and maze with BFS, and ARC against its pinned
full output grids. Recompute the frozen teacher and codec targets for all
1,255 rows under the new corpus contract and audit their absolute causal
positions. Keep reference tokens and target codes outside the prompt-only
generator. Exercise deterministic save/restore through two matched continued
updates at both the longest and a declared mixed geometry.

## Measurement and decision

Keep the original 192 evaluation queries and add 24 ordinary training-root
queries, with distinct case IDs, from the same 16 selected roots. Complete
native free, native correct-prefix and causal passes for the adapted
checkpoints. Reuse only the exact measured contracts. Backfill the uniform
checkpoint on its missing copy queries and measure the new queries on
uniform and both copy-trained endpoints. Pinned base Qwen adds the 24 new
ordinary queries. The complete comparison requires 1,608 new and 1,848
reused passes. Report both held-in panels separately from the ordinary
development outcomes. On ARC, report the two dimension-preserving and two
dimension-changing ordinary roots separately. Dimension category and
training concept exposure coincide on these four roots.

The primary gate requires joint-native ordinary solve lift of at least
12.5 macro points over joint-copy native8, at least two net non-graph gains,
gains on two suites and graph non-regression. Use strict whole-root syntax,
genuine EOS and task legality. Report matched causal change and the
difference in improvement. Keep language, code and EOS within five points
of both matched decoding controls, and late native language slots within
one point. Report easy-copy exactness and ordinary admission at the prior
6/8 procedural and 3/4 ARC floors. The held-in fit check requires 3/4 per
suite and 4/4 graph, whose selected targets are 3:1. Paired intervals reflect
this one-seed development roster.

| Outcome | Next choice |
| --- | --- |
| Both paths improve and retain capability | Evaluate independently generated roots and matched seeds, then compare with separately fine-tuned base Qwen. |
| Causal gains and native remains weak under correct prefixes | Test a single joint block objective or communication change with a matched unchanged joint control. |
| Both fit and transfer remains weak | Increase solver-verified diversity and test difficulty transfer. |
| Both fail to fit, or gain syntax alone | Inspect value supervision and assess training-only solver trajectories. |
| Retention or guarded feasibility fails | Diagnose the measured trade-off before further training. |

## Guarded budget

Use the 56 GiB CUDA ceiling, 36/40 GiB cgroup controls, zero swap, and
independent 16/12/8 GiB warning and stop thresholds. Preserve four-hour
durable-progress inactivity checks and verify the trusted isolated code
fixture in the actual worker. Require 98 GB free at admission, keep a
30 GB reserve and cap concurrent retained run storage at 68 GB. Archive
only verified successful recovery payloads. Preserve exports, failed
attempts, manifests and hashes. The first new fitted optimizer payload
retires after verified export and before the second arm begins.

Allow one diagnosed resume, 1,250 charged updates per arm including replay,
420 GiB writes, 4 TiB asset reads, 300,000 model/work calls, 1.2 billion
source positions, 1,800 charged evaluation passes and seven loads. Bind
finite per-stage and aggregate work, checkpoint, scoring and proof allowances
to the immutable plan. Continue physical8 research while the ordinary
quality gate remains open. The recipe remains provisional at this width.
[Scaling plan](../block_size_scaling_plan_2026-12-11.md).
