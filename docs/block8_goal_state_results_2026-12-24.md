# Block8 paired-goal and hierarchy-state results

## Decision

Both fixed 1,500-update fits completed. The raw audit passed and the independent
results review completed. Neither checkpoint meets the registered execution,
solving, transfer or protected-quality gates. The additional state loss
produced no extra held-out goal solve or paired first-eight success over
matched exposure. Continue investigating physical8 and commit8.

Both fits learned north and west actions alongside east and south.
They solved the same two short, non-detour routes. Their common failure
combines weak spatial decisions with inconsistent adjacent native emissions.
The evidence does not support promoting either endpoint into the recipe.
[Accepted EDR](experimental_decision_records/EDR-0007-block8-goal-state-supervision.md).

## Matched intervention and measurement

Exposure and State independently start from the same uniform1000 export
with fresh optimizers. Each receives 12,000 scheduled views, 1,500 updates,
79,669 supervised positions and 3,889 genuine terminal anchors. The common
schedule retains 8,000 crossed-study views and adds 4,000 coherent views
from 192 paired-goal training maze families. Sixty-four held-out families
provide 128 goal prompts. Eight exposed families provide 16 focal prompts.
Whole D4 families remain grouped.

Both fits select 72 Q/V matrices and 179 hierarchy tensors, totaling
814,839,840 trainable parameters. They retain physical8, commit8, all
32 hierarchy updates, all 16 codec losses and the causal anchor. Both
compute the same loss-only state graph. Exposure uses coefficient zero
and State uses 0.05. Fixed DCT readouts follow updates 6, 20 and 32.
Reference answers, masks, lengths and state labels remain outside the
prompt-only forward API.

The closed experiment contains 3,096 fresh outcome passes, 6,000 explicitly
reused historical passes and 2,048 first-canvas diagnostics. Each new
checkpoint receives 420 prompts in native free, native correct-prefix
replay and same-weight causal free modes. The original Qwen3-8B profile
contains 276 identical-contract reuses and 144 fresh goal measurements.
Its pinned revision is b968826d9c46dd6066d109eabc6255188de91218.
All four required suites and language, sorting, functional-code, arithmetic
and stopping checks are present.

## New paired goals

J8 requires admission and eight exact reference actions and token IDs on
both members of a goal family. Complete individual solves and paired solves
are separate endpoints. All observed complete goal solves are optimal.

| Free profile | Admissions /128 | Individual exact eight /128 | J8 /64 | Both correct through opening turn /32 | Both correct through later turn /32 | Mean paired prefix | Solves /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0 |
| Crossed native8 | 128 | 1 | 0 | 0 | 0 | 0.1094 | 0 |
| Crossed causal | 114 | 0 | 0 | 0 | 0 | 0.1719 | 0 |
| Exposure native8 | 128 | 4 | 0 | 0 | 1 | 0.4219 | 2 |
| Exposure causal | 128 | 3 | 0 | 4 | 1 | 0.6875 | 1 |
| State native8 | 128 | 4 | 0 | 0 | 1 | 0.4219 | 2 |
| State causal | 128 | 4 | 0 | 5 | 1 | 0.7500 | 2 |

Every profile has zero paired complete solves. Both native fits solve the
same two members, at distances 10 and 12. Neither solves a long route or a
detour route. State and Exposure share the same four individual exact
first blocks. The main gate requires eight successful families and a net
gain of six against both concurrent Exposure and historical Crossed.
The complete-solving gate requires eight individual solves, six net gains,
two paired solves and long-route and detour coverage. These thresholds
remain unmet.

Base Qwen's held-out goal strings satisfy the movement syntax. All 128
reach the 96-token cap without a genuine EOS and encounter an illegal
action within the first three moves. Its score combines stopping and
route errors under this contract. The adapted models' 128 admissions
per native arm establish interface improvement within this experiment.
Architecture attribution still requires matched trained controls.

State minus Exposure has a mean paired-prefix difference of zero, with
a nominal whole-family 95% interval from -0.03125 to +0.03125 moves.
Both gain 0.3125 moves over Crossed, below the one-move progress threshold.
Nineteen of the twenty net moves gained over Crossed occur before or within
the later-pivot stratum. The historical comparison also changes exposure,
data mixture and update count.

## Spatial decisions and within-block coordination

| Free profile | Correct first move when toward goal /84 | Correct first move when away /44 | Predicted toward /128 | First move enters wall /128 | First two exactly correct /128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crossed native8 | 18 | 8 | 56 | 73 | 11 |
| Exposure native8 | 48 | 7 | 108 | 46 | 39 |
| State native8 | 51 | 7 | 112 | 41 | 40 |
| Exposure causal | 52 | 7 | 119 | 48 | 59 |
| State causal | 54 | 7 | 119 | 46 | 61 |

The new opening gains occur in the toward subset. Both native fits still
choose only seven of 44 away moves correctly. Many predicted toward moves
enter walls. Each arm's 126 unsolved responses ultimately encounters a wall.
This pattern supports coarse goal direction as a competing account of the
improvement.

Every room transition in the first eight reference slots repeats a direction
twice. Exposure and State repeat 442 and 440 of 512 transitions.
The same weights with causal decoding repeat 507 of 512 and all 128 opening
transitions. Correct causal first moves always survive the second token.
Native fits lose sixteen and eighteen correct first moves at that second
position. The causal condition receives previous-token feedback and uses
more traversals. It helps localize an emission-coordination weakness.

Both native fits predict the two locally correct later-turn moves in
10/32 families. Each executes the shared approach through move four in
only 3/32 and the turn through move six in 1/32. Nine of those ten local
hits follow an incorrect approach on at least one member. Gold-prefix
replay has identical first-canvas IDs to free decoding. Correct earlier
blocks can help later canvases and stopping.

Training fit also remains weak. Across 800 paired first-canvas training
occurrences per arm, neither produces a simultaneous exact first eight.
At the fourth ordinary exposure, each executes both members through the
turn on 2/184 families. The focal examples also fail joint exact fitting.

## Required structured suites and transfer

These ordinary development denominators are eight Sudoku, eight graph,
eight maze and four three-query ConceptARC roots. Original Qwen and the
historical controls reuse their identical legacy measurements.

| Profile | Complete Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 | Exposed Sudoku /4 | Prefix / free Sudoku digits /328 | Legacy maze P8 /64 | Wall through /24 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Base Qwen causal | 0 | 2 | 0 | 0 | 0 | — / 0 | 0 | 0 |
| Concentration native8 | 0 | 4 | 0 | 0 | 4 | 241 / 127 | 18 | 0 |
| Crossed native8 | 0 | 4 | 0 | 0 | 4 | 244 / 125 | 19 | 0 |
| Exposure native8 | 0 | 3 | 0 | 0 | 4 | 239 / 109 | 15 | 3 |
| Exposure causal | 0 | 4 | 0 | 0 | 0 | — / 109 | 16 | 5 |
| State native8 | 0 | 4 | 0 | 0 | 3 | 243 / 107 | 21 | 2 |
| State causal | 0 | 4 | 0 | 0 | 0 | — / 114 | 16 | 5 |

P8 measures legal, non-revisiting progress in the first eight moves on the
eight legacy mazes. State improves three moves over Concentration across
four improved roots, below the 30/64 threshold. All native legacy mazes and
all eight development maze copy controls fail through illegal movement.
Same-weight causal copying is exact on 5/8 and 6/8.

All strict wall-transfer successes occur at opening edits. Both native
arms miss the six-pair total and two later-pair requirements. No edited
route is solved. Exposure loses a graph admission and solve. Free Sudoku
digits fall nine and eleven below the protected floor of 118. State loses
one exposed Sudoku solve. Both native fits admit two of four ConceptARC
roots and solve none. Both fail the registered four-suite improvement gate.

The report's comparison-compromised flag records the failed Exposure
protection guard. The raw audit passed. The matched numerical comparison
remains interpretable at this seed.

## Language and retention

| Profile | Long /64 | Short /32 | Sorting /32 | Functional code /32 | Genuine EOS /96 | Arithmetic /11 | Late language /1,793 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | 7 | — |
| Uniform native8, reused | 43 | 26 | 12 | 32 | 96 | 6 | 1,748 |
| Ordinary native8, reused | 44 | 26 | 14 | 31 | 96 | 6 | 1,755 |
| Concentration native8, reused | 45 | 26 | 14 | 31 | 96 | 6 | 1,755 |
| Crossed native8, reused | 45 | 26 | 14 | 31 | 96 | 6 | 1,755 |
| Exposure native8 | 42 | 26 | 12 | 31 | 96 | 6 | 1,752 |
| State native8 | 43 | 26 | 12 | 31 | 96 | 6 | 1,753 |
| Each new same-weight causal profile | 63 | 28 | 31 | 32 | 96 | 8 | — |

Both native fits lose two sorting cases against Ordinary, Concentration
and Crossed, a 6.25-point decline outside the five-point margin. The other
registered language margins pass. Both causal retention checks pass.
State passes relative retention against Exposure. Slots seven and eight
contain 26 of 38 sorting errors even under correct-prefix replay.
The gap to base Qwen and to same-weight causal decoding remains substantial.

## Hierarchy diagnostics and limitations

Both arms have 352 intact canvases and three bridge omissions for 224
nontraining prompts, giving 1,024 diagnostics per arm. All 32 physical
updates execute in every omission condition. Early, middle and late bridge
omissions change predictions with mixed effects on correctness. These
out-of-distribution perturbations measure sensitivity to the bridge.

Late true-label first-move ridge scores are 50/128 and 52/128, against
28/128 and 30/128 under whole-pair label permutation and a majority count
of 36. The small difference between arms supplies no execution evidence.
First-canvas distance scores reach 127/128 in each arm. Maze size predicts
128/128 before any model is evaluated. Old wall alternative counts have
one supported class. The scheduled Sudoku domain changes after propagation
in 335/1,437 eligible views. Fixed readouts and ridge accuracy do not
establish a transferable internal planning state.

The nominal intervals use 5,000 whole-family bootstrap resamples with seed
20261224. One training seed, repeated tracking panels, four families per
new size/distance/pivot/detour cell and multiple unadjusted comparisons
limit inference. Independent confirmation, seed replication and matched
trained architecture controls remain outstanding.

## Software, recovery and resource closure

Software validation passed 1,126 tests with eight skipped, five separate
actual tiny-Qwen tensor tests and Ruff. Both full-size restore gates
reproduced continuation exactly for the 251 selected tensors at actual
geometry 2,329. Restore peaks were 28,228,289,024 allocated and
28,712,108,032 reserved CUDA bytes per arm. These peaks cover restoration.
Each verified endpoint has 329 shards and 16,501,813,920 bytes.

The independent guardian closed successfully after 76,790 polls. Its
policy used a 56 GiB CUDA ceiling, 36/40 GiB cgroup limits, zero worker
swap, 16/12/8 GiB host thresholds and four-hour inactivity checks.
The selective fits took 22,521.16 and 22,470.91 observed seconds.
Evaluation used 71,418 model traversals. Diagnostics and audit work are
accounted separately. Different trajectories, outputs and stopping rules
prevent a throughput conclusion.

Preserved metadata-reader failures preceded optimizer updates. The repaired
root adopted 384 verified cached targets and repeated all eight alignment
witnesses, with prior work and storage charges carried forward. Existing
AST-admitted sandbox scoring and its trusted worker fixture passed.
Automatic approval review rejected an additional host namespace diagnostic.
That diagnostic was unexecuted, and its direct kernel identifiers remain
unmeasured.

After closure, verified byte-identical immutable shard sharing recovered
29,068,070,912 bytes. The operation checked all 987 paths before and after
578 atomic links. Subsequent experiments still require their own measured
work, memory and storage admission.

## Evidence register

All digests are SHA-256. The local run name is
20261223-goal-state-r3. The original frozen decision remains authoritative.

| Artifact | Digest |
| --- | --- |
| Frozen plan | 11790580804e81024cfdda69fac6e3de8beeda53fde445bf8eaba60a5a500746 |
| Frozen decision | cd860d0f0800a75a7f719d28631fa044b8fac97322f5883397f266612db174b3 |
| Scientific executor | 3853f6624c9153c85e1c64172a4d78ec9c8245aba9fcc134ca860b4c860129ab |
| Closed report | d8e6a5d955d6deb15b88fccc4d0ef113aa7e9fddb7f3c77a939cc850484afc0d |
| Raw audit | f32bb6ce007cca023f5ddc5a0183b4a1d3f2dc1dd8c1e2d4fb52bb31777f3da1 |
| Independent results review | 6293ab19b845f5a2149a74819a25f24ce0ed40d393b6e521919a2e0f2d78c8c5 |
| Closed storage verification | 46a58e9d7aaa1910e4ffc96188a234cf78c58e7ff5ed0c1d40fb8b7c4e318afc |

The next Experimental Decision Record should distinguish input grounding
from adjacent emission coordination and test its selected mechanism against
these fixed endpoints. Keep all four suites and the pinned base comparison.
[Recipe learning](training_recipe_ledger.md).
