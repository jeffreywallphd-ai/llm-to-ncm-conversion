# Coverage pilot: fixed endpoints and inference-policy diagnostics

Expanded coverage finishes at 221/256 complete long answers and 95/128 short,
versus replay's 207/256 and 90/128 at the same fixed 1,000 updates. Copying and
JSON benefit, while sorting remains 1/32 with eight-token commits. The same
expanded weights reach 25/32 sorting with one-token commits. This persistent
policy gap and code regressions warrant targeted diagnosis. Both final exports
are verified; locked confirmation is running and the original Qwen AR control
follows. No primary success or winning recipe is declared from development.

Both arms start from identical common650 parameters with fresh optimizers.
Replay trains on 16 original long examples; expanded uses 128 fresh long
examples, while both rehearse 512 identical short examples. All actual short
draws and long family/start/length views are paired. The hierarchy, teacher,
codec, loss, optimizer, schedule and inference settings remain fixed. The
comparison measures the declared data policies, including freshness and breadth;
it does not isolate a pure dataset-size effect.

## Fixed endpoint results

Every policy below uses physical eight-slot proposals, all 32 hierarchy updates,
greedy output, a 128-token cap and genuine EOS for complete correctness.

| Arm / committed tokens per proposal | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Replay / 8 | 207 | 125 | 90 | 32 |
| Expanded / 8 | 221 | 124 | 95 | 32 |
| Replay / 1 | 233 | 128 | 109 | 32 |
| Expanded / 1 | 247 | 126 | 110 | 32 |

At commit8, expanded gains 15 long cases and loses one versus replay: four
copying, ten JSON and one sorting gain, with one chained-function loss. The
net difference is +5.47 percentage points, descriptive paired 95% case interval
[2.73, 8.20]. Short retention gains seven/loses two, +3.91 points [0.00, 7.81].
These family-stratified bootstrap intervals condition on the sampled families,
exclude training-seed variation and describe repeated development looks. They
do not replace the registered confirmation effect or select a checkpoint.
Matched endpoint effects (`docs/block8_coverage_paired_dev1000_2026-12-06.json`, local artifact).

Long families each contain 32 conversations:

| Family | Replay commit8 | Expanded commit8 | Expanded commit1 |
| --- | ---: | ---: | ---: |
| Sort 16 integers | 0 | 1 | 25 |
| Copy 32 integers | 28 | 32 | 32 |
| JSON with 16 values | 22 | 32 | 32 |
| Eight named fields | 32 | 32 | 32 |
| Chained arithmetic function | 32 | 31 | 30 |
| Branch function | 31 | 31 | 32 |
| List function | 31 | 31 | 32 |
| Clamp function | 31 | 31 | 32 |

Committing one token recomputes the complete native hierarchy with a refreshed
prefix at every output token. Within expanded, it gains 27 long cases and loses
one relative to commit8: 24 sorting gains and one each branch/list/clamp gain,
with one chain loss. Short gains 17/loses two. Thus commit1 helps substantially
but does not dominate every case. Between the arms at commit1, expanded gains
17 sorting cases and loses one sorting/two chain cases: +14 long net, and only
+1 short net. Prefix refresh, generated history and work all change with the
commit policy; these observations do not isolate a layer-level cause or establish
a quality-matched speed advantage.
All paired policy changes (`docs/block8_coverage_endpoint_policies_2026-12-06.json`, local artifact).

## Remaining errors and training trajectory

Expanded commit8 has two syntax failures: the persistent repeated variable in
`7 * x x + 603`, and a regressed list function containing `x * 322, % 6,,`.
The chain function still subtracts 68 instead of 688 and passes zero/eight
functional tests; the clamp upper bound remains 803 instead of 813 and passes
six/eight. These outcomes were scored by the pinned isolated evaluator. The
analysis reads stored results and never executes generated Python on the host.

All sorting outputs parse as integer sequences. Of 32, 28 have the required
length, eight are ascending and three preserve the reference multiset, but only
one is fully correct. Short reverse and sum remain 0/8 each, multiplication 2/8,
area 3/8 and sorting 6/8 under commit8. Every expanded policy/panel emits genuine
EOS; censoring and missing termination do not explain these failures.
Content diagnostics (`docs/block8_coverage_expanded1000_errors_2026-12-05.json`, local artifact).

| Additional updates / arm | Replay long / short | Expanded long / short |
| --- | ---: | ---: |
| 250 | 209 / 91 | 220 / 94 |
| 500 | 207 / 87 | 221 / 93 |
| 750 | 207 / 88 | 222 / 95 |
| 1000 | 207 / 90 | 221 / 95 |

From expanded 750 to 1000, one sorting case becomes correct, another sorting
case and the list function become incorrect; the short correct set is unchanged.
The fixed final export is retained regardless of these development changes.
Expanded window 951–1000 label-weighted text CE is 0.000157 and latent loss
0.561232. Replay's corresponding means are 0.005346 and 0.536242. Lower training
loss does not establish better full-answer quality, and the modest development
changes since 250 do not justify an unbounded continuation or an architectural
floor claim.
Changes since 750 (`docs/block8_coverage_expanded1000_changes_2026-12-06.json`, local artifact).

Expanded commit8 gains 30 long cases net and 51 short cases versus common650.
Its 95 short correct remain one below the earlier direct+500 reference (96),
with four gains/five losses and a descriptive difference of −0.78 points
[−4.71, 3.12]. This does not establish equivalence or preservation of every
earlier skill. The registered retention guard remains against common650.

![Matched complete training trajectories](figures/block8_coverage_paired1000_2026-12-06.png)

SVG figure (`docs/figures/block8_coverage_paired1000_2026-12-06.svg`, local artifact). Faint curves show
individual updates; bold curves use disjoint 50-update means weighted by actual
valid labels. Complete-answer points are measured only at initialization and
scheduled checks, using commit8. Connecting lines guide the eye. Frozen prefixes,
artifact hashes and visual inspection accompany the figure. There is one training
seed, with confirmation still pending and the report environment separate from
the unchanged model environment.

## Exposure, recovery and export integrity

Each arm completed exactly 1,000 updates, 8,000 native views, 46,843 labels
(17,654 short / 29,189 long), 4,313 EOS anchors and finite gradients at all 32
hierarchy gates per update. Direct checking of all actual draws confirms identical
short draws and paired long family/start/length views. Every shared training
position was visited: 4,339 unique positions, one–eight visits each. Replay's
851 long positions received 17–63 visits; expanded's 6,808 received two–eight.
This confirms the declared coverage schedule, not broad semantic coverage.
Actual position audit (`docs/block8_coverage_actual_positions_2026-12-06.json`, local artifact).

All 768 expanded endpoint cases and 768 baseline cases passed contract/hash,
roster, decoded-token, EOS, recorded canvas/update/commit geometry and aggregate checks.
Replay cases were rechecked for paired analyses; the trajectory helper reproduced
previously published replay changes before use. Original scores, failed outputs
and frozen settings are preserved.

Full recovery 1,000 committed at 11:38 UTC. Before retirement, its manifest hash,
all 1,388 shard lengths, 8,250,600,480 BF16 parameters, FP32-moment names/shapes,
scheduler and private stochastic-rounding RNG metadata passed checking. This is
a metadata/length audit, without payload rehashing or a real full-8B restoration.
The original step-1000 observation with recovery900 remains separate.
Final full-state snapshot (`docs/block8_coverage_expanded_recovery1000_2026-12-06.json`, local artifact).

The final parameter export independently passes all 329 weight-shard and tokenizer
hash checks. Streaming the parameter tiles reconstructs the exact live evaluation
fingerprint `ef098441579bfdcd27f3db156f1722e52e659a3d07edc24acdd6c34474e89d9d`.
All 135 frozen source-file hashes, final-step/null-selection-loss lineage,
completed receipt, work/write caps and successful optimizer retirement pass
closure checks. Expanded finishes with no failed attempts: elapsed 10h33m56s
including evaluation/saves/export, 924.226 GB cumulative logical writes and
16.543 GB retained in its attempt. These are operational measurements, not a
quality-matched speed comparison.
Export integrity (`docs/block8_coverage_expanded_export1000_2026-12-06.json`, local artifact),
completed-arm audit (`docs/block8_coverage_expanded_final_audit_2026-12-06.json`, local artifact).

As prescribed, verified successful exports retire optimizer payloads, while their
manifests and retirement markers remain. Parameter warm starts are available;
exact optimizer continuation from these retired successful states is unavailable.
This arm closure does not close the overall study.

Finish the locked confirmation and original Qwen AR control, audit the complete
study, then choose the follow-up from all evidence. The development plateau and
commit-policy gap support a controlled investigation of ordering, numerical
fidelity and block coordination. Any training intervention needs fresh evaluation
protection, a frozen hypothesis and finite work/storage/retry budgets. These
shared-family results do not establish broad generalization, architectural novelty,
semantic latent concepts or a speed advantage.

[Frozen protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
