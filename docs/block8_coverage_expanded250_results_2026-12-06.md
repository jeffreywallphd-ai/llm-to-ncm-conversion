# Coverage pilot: matched 250-update development check

Expanded training improves held-out copying and JSON at the first scheduled
check. On the same conversations at the same optimizer-update count, it gains
11 long answers without losing any and gains five/loses two short answers.
Sorting remains 0/32. These are interim development results from one training
seed; both fixed 1,000-update endpoints and untouched confirmation remain pending.

Both arms start from the identical common650 parameter export with fresh
optimizers. Replay trains on the 16 original long examples; expanded uses 128
new long examples, with both rehearsing the same 512 short training examples.
Short draws and long family, block start, actual label length and EOS exposure
are paired. The hierarchy, frozen teacher/codec, optimizer, schedule, objective
and eight-token inference policy are unchanged. This compares the declared
data policies; the larger pool also contains fresh parameter instances.

| Parameters / additional updates | Long correct /256 | Long code /128 | Short correct /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Common650, before either arm | 191 | 100 | 44 | 3 |
| Replay 250 | 209 | 124 | 91 | 32 |
| Expanded 250 | 220 | 125 | 94 | 32 |

Expanded minus replay is +4.30 percentage points on long development, with a
descriptive paired 95% case interval [1.95, 6.64]. Its 11 gains are three copying,
seven JSON and one clamp-function case. Short retention is +2.34 points
[−0.78, 6.25]: gains are one linear, one multiplication and three sorting cases;
losses are one divide and one subtract case. These family-stratified bootstrap
intervals describe these conversations across repeated development looks and
exclude training-seed variability. They are not the registered primary
confirmation contrast and do not select a winner or checkpoint.
Paired case changes and effects (`docs/block8_coverage_paired_dev250_2026-12-06.json`, local artifact).

Long families each contain 32 cases:

| Family | Replay 250 | Expanded 250 |
| --- | ---: | ---: |
| Sort 16 integers | 0 | 0 |
| Copy 32 integers | 29 | 32 |
| JSON with 16 values | 24 | 31 |
| Eight named fields | 32 | 32 |
| Chained arithmetic function | 32 | 32 |
| Branch function | 31 | 31 |
| List function | 31 | 31 |
| Clamp function | 30 | 31 |

The improvement is concentrated in numerical copying/serialization and one code
case. All expanded sorting outputs parse as integer sequences, but none has the
reference multiset; 20 contain the required 16 values and only one is ascending.
The single remaining JSON failure omits the final value and emits genuine EOS.
The three long-code failures are one syntax error (a repeated variable), one
list-function error substituting `3` for `x`, and one copied clamp bound of 803
instead of 813. The list case is now syntactically valid but still fails all
eight functional tests. Correct formatting alone would not fix these results.
Content diagnostics and examples (`docs/block8_coverage_expanded250_errors_2026-12-05.json`, local artifact).

Expanded emits genuine EOS on all 256 long and 128 short cases. Short code is
32/32, while reverse and sum remain 0/8 each. Multiplication and area are 4/8
each and sorting 3/8. The headline score therefore does not establish broad
arithmetic or sequence-manipulation reliability.

Compared with common650, expanded gains 29 long and 50 short cases without
losses. It remains two short cases below the earlier direct+500 reference
(96/128): −1.56 points with a descriptive interval [−5.47, 2.34]. This does not
establish equivalence or preservation of all earlier short skills. The registered
retention guard uses common650; the older reference is an additional practical
comparison, not a changed success criterion.

Both arms have completed 250 updates, 2,000 native training views, 11,752 valid
labels (4,457 short / 7,295 long) and 1,071 EOS anchors. Actual draws and all
32 gate gradients per update passed checks. Expanded window 201–250
label-weighted text CE is 0.059967 and latent loss 0.639018, versus replay's
0.048437 and 0.616421. Replay revisits its already learned long examples while
expanded sees the larger fresh pool; lower sampled training loss does not
substitute for the held-out full-answer comparison.

![Matched replay and expanded prefixes](figures/block8_coverage_paired250_2026-12-06.png)

SVG figure (`docs/figures/block8_coverage_paired250_2026-12-06.svg`, local artifact). Both curves show
only the first 250 updates. Faint lines are individual training updates; bold
curves use disjoint 50-update label-weighted means. Full-answer quality is
measured only at the shared initialization and scheduled check; connecting lines
guide the eye. The shared starting point is not two independent model samples.
No training-seed uncertainty or confirmation result is shown. Frozen metric
prefixes, source and artifact hashes accompany the figure, rendered in a separate
report environment.

All 384 current expanded cases and 768 common/prior baseline cases passed hash,
contract, roster, decoded-token, EOS, geometry and aggregate checks. The replay
250 cases were separately audited and rechecked for the paired comparison.
Generated Python was executed only by the pinned isolated evaluator; these
analyses read its stored outcomes. The arm-aware content parser reproduced the
earlier replay endpoint's analysis before use here. No model, data, optimizer,
scorer, checkpoint-selection rule, training horizon or model environment changed.

Recovery 200 remains the latest full training state; step 250 saves evaluation
records. Its model/FP32-moment/scheduler/RNG metadata and 1,388 shard lengths
passed checking; no payload rehash or real full-8B restore is claimed.

Continue the fixed expanded run. The early gain supports investigating broader
parameter coverage, while persistent sorting and arithmetic failures remain open.
It does not justify scaling this recipe, extending training or replacing the
hierarchy before the fixed endpoints and confirmation results are available.

Expanded evaluation audit (`docs/block8_coverage_expanded_eval250_2026-12-05.json`, local artifact),
training/recovery audit (`docs/block8_coverage_expanded_step250_2026-12-05.json`, local artifact),
[protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
