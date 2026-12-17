# Coverage pilot: matched 500-update development check

Expanded coverage reaches 221/256 complete long answers, versus replay's
207/256 at the same 500 updates. Short retention is 93/128 versus 87/128.
The expanded arm changes little from its own 250-update check (220 long,
94 short); sorting remains 0/32. Continue the frozen 1,000-update endpoint and
untouched confirmation. This interim result does not select a winner or justify
extending training.

Both arms start from identical common650 parameters with fresh optimizers.
Replay uses 16 original long training examples; expanded uses 128 new long
examples. Both rehearse the same 512 short training examples. Actual short
draws and long family/start/length, valid-label and EOS exposure are paired.
The hierarchy, teacher, codec, loss, optimizer and inference policy are fixed.
This compares the declared data policies, including breadth and fresh parameter
instances, rather than isolating dataset size alone.

| Parameters / additional updates | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Common650, before either arm | 191 | 100 | 44 | 3 |
| Replay 250 | 209 | 124 | 91 | 32 |
| Expanded 250 | 220 | 125 | 94 | 32 |
| Replay 500 | 207 | 124 | 87 | 32 |
| Expanded 500 | 221 | 126 | 93 | 32 |

Expanded minus matched replay gains 14 long cases without losing any:
three copying, nine JSON, one branch-function and one list-function case.
The difference is +5.47 percentage points, with a descriptive paired 95% case
interval [3.12, 8.20]. Short retention gains eight and loses two, +4.69 points
[0.00, 9.38]. Gains are one add, one area, two linear, one multiplication and
three short sorting cases; losses are one divide and one linear case.
These family-stratified bootstrap intervals describe repeated development
looks, exclude training-seed variability and are not the registered primary
confirmation contrast. Meeting a numerical threshold on development does not
pass the final confirmation rule.
Matched case changes and effects (`docs/block8_coverage_paired_dev500_2026-12-06.json`, local artifact).

Long families each contain 32 conversations:

| Family | Replay 500 | Expanded 500 |
| --- | ---: | ---: |
| Sort 16 integers | 0 | 0 |
| Copy 32 integers | 29 | 32 |
| JSON with 16 values | 22 | 31 |
| Eight named fields | 32 | 32 |
| Chained arithmetic function | 32 | 32 |
| Branch function | 30 | 31 |
| List function | 31 | 32 |
| Clamp function | 31 | 31 |

Relative to expanded 250, the omitted final JSON value and incorrect list
function are fixed, while a different JSON case now copies 72 as 77. This is
two gains and one loss, not uniform improvement. The remaining branch failure
repeats `x` in `7 * x x + 603`, causing syntax rejection. The clamp function
still copies 813 as 803 in its upper bound and passes only six of eight
functional tests. All 32 JSON outputs now contain 16 integers, but one has
incorrect content. Formatting and EOS alone do not explain the remaining errors.

All 32 sorting outputs parse as integer sequences; 21 have the required length
and six are ascending. None preserves the reference multiset, so none is
correct even after ignoring cosmetic whitespace. Improved ordering indicators
do not establish successful sorting. Short reverse and sum remain 0/8 each;
multiplication is 2/8, area 3/8 and sorting 4/8. Short code remains 32/32.
All expanded long and short answers terminate with genuine EOS.
Content diagnostics and examples (`docs/block8_coverage_expanded500_errors_2026-12-05.json`, local artifact).

Expanded short retention changes by four gains and five losses from 250,
despite its total falling by only one. Relative to common650 it gains 49
without losses, but it remains three below the older direct+500 reference
(96/128): −2.34 points, descriptive interval [−6.25, 1.56]. This does not prove
equivalence or preservation of earlier short skills. The registered retention
guard still uses common650; the older reference is an additional practical
comparison, not a changed criterion.

Each arm has completed 500 updates, 4,000 native views, 23,413 valid labels
(8,819 short / 14,594 long) and 2,157 EOS anchors. All actual draws, exposure
counters and 32 finite gate gradients per update passed auditing. Expanded
window 451–500 label-weighted text CE is 0.027293 and latent loss 0.584128;
replay's matched window is 0.006460 and 0.559826. The lower replay training
loss does not predict better full-answer development quality. The expanded
quality plateau also cautions against assuming further loss reduction will
resolve sorting or preserve every short skill.

![Matched first 500 updates](figures/block8_coverage_paired500_2026-12-06.png)

SVG figure (`docs/figures/block8_coverage_paired500_2026-12-06.svg`, local artifact). Faint curves show
individual training updates and bold curves disjoint 50-update label-weighted
means. Quality is measured only at the shared initialization and scheduled
250/500 checks; connecting lines guide the eye. Both curves stop at 500, and
the shared initial weights are not two independent samples. Frozen prefixes,
artifact/source hashes and visual inspection accompany the figure. Rendering
uses a separate report environment; the training environment is unchanged.

All 384 expanded cases and 768 baseline cases passed contract/hash, decoded
token, roster, EOS, geometry and aggregate checks. Replay cases were rechecked
for the paired contrast. These analyses read stored isolated functional
outcomes; no generated Python was executed on the host. Original strict scores,
source snapshots, data, optimizer, selection rule and horizons remain unchanged.

The step-500 training audit observed full recovery 400, checking its manifest
hash, model/FP32-moment/scheduler/private-RNG metadata and 1,388 shard lengths.
Full recovery 500 subsequently committed at 06:00 UTC and passed the same
metadata, manifest and shard-length checks; training continued. The original
step snapshot is preserved alongside this
recovery-500 audit (`docs/block8_coverage_expanded_recovery500_2026-12-06.json`, local artifact).
No full payload rehash or real full-8B restoration is claimed.

Finish both fixed endpoints and score the locked confirmation comparison
before choosing the next experiment. Current evidence supports a limited
copying/serialization benefit from expanded coverage, with unresolved sorting,
numerical substitution and short-task stability. It does not establish broad
generalization, architectural superiority or a quality-matched speed advantage.

Evaluation audit (`docs/block8_coverage_expanded_eval500_2026-12-05.json`, local artifact),
training/recovery snapshot (`docs/block8_coverage_expanded_step500_2026-12-05.json`, local artifact),
[frozen protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
