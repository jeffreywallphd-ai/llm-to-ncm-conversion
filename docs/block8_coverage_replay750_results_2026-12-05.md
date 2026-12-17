# Replay control: step 750 evaluation

The replay control has not improved complete-answer quality beyond its step-250
check despite substantially lower sampled training loss. This is an interim
development observation from one training seed. The expanded-data arm and locked
confirmation comparison remain pending; both fixed 1,000-update endpoints remain
unchanged.

All rows below use the same 256 long development conversations and 128 short
retention conversations, physical eight-token canvases, eight committed tokens,
greedy generation, a 128-token cap and genuine EOS for complete correctness.

| Parameters / replay updates | Long correct /256 | Long code /128 | Short correct /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Prior direct+500 | 14 | 0 | 96 | 32 |
| Common650, before replay | 191 | 100 | 44 | 3 |
| Replay 250 | 209 | 124 | 91 | 32 |
| Replay 500 | 207 | 124 | 87 | 32 |
| Replay 750 | 207 | 125 | 88 | 32 |

Versus step 500, one branch-function case becomes correct and one copying case
becomes incorrect, leaving the long total unchanged. Short sorting gains two
cases and loses one. Versus step 250, the long panel gains one case and loses
three; short retention gains three and loses six. These are paired case changes,
not independent samples. Case changes (`docs/block8_coverage_replay750_changes_2026-12-05.json`, local artifact)
retain the outputs and identities.

Long results by family, with 32 cases per family:

| Family | Step 250 | Step 500 | Step 750 |
| --- | ---: | ---: | ---: |
| Sort 16 integers | 0 | 0 | 0 |
| Copy 32 integers | 29 | 29 | 28 |
| JSON with 16 values | 24 | 22 | 22 |
| Eight named fields | 32 | 32 | 32 |
| Chained arithmetic function | 32 | 32 | 32 |
| Branch function | 31 | 30 | 31 |
| List function | 31 | 31 | 31 |
| Clamp function | 30 | 31 | 31 |

Numerical fidelity remains a major weakness. All sorting outputs parse as
integer sequences, but none has the reference multiset; only 13 contain the
required 16 values, and three are ascending. All copying outputs contain 32
values, but four have incorrect content. Of the JSON outputs, 31 parse: five
contain 15 rather than 16 values, and four other parseable outputs have incorrect
values. The remaining JSON case reaches the output cap. These diagnostics
preserve the strict original scores and do not execute generated Python.
Content audit (`docs/block8_coverage_replay750_errors_2026-12-05.json`, local artifact).

Long code has two syntax failures (a repeated variable and a doubled comma) and
one functional failure (a copied clamp bound is 803 instead of 813). Genuine EOS
is 255/256 long and 128/128 short. The previously failing branch coefficient is
now correct. These changes do not establish a general mechanism or architectural
limit.

Relative to common650, long development is +6.25 percentage points, with a
descriptive paired 95% case interval [2.34, 9.77]; short retention is +34.38
points [28.91, 39.84]. Short retention remains eight cases below prior direct+500,
or −6.25 points [−10.94, −2.34]. These repeated development intervals condition
on these sampled task families and exclude training-seed variability. The
prespecified retention guard uses common650, so passing it would not establish
recovery of all earlier short-task capabilities. The primary expanded-versus-
replay effect requires untouched confirmation after both final exports.

Window 701–750 label-weighted text CE is 0.000869 and latent loss 0.545897;
median update CE is 0.000023. All 750 draw records, 35,126 supervised labels,
3,236 EOS anchors and 32 finite hierarchy-gate gradients per update passed
auditing. Recovery 700 remains the latest full training state; step 750 saves
the scheduled evaluation records. Recovery metadata,
parameter/moment names and shard lengths were checked; no payload rehash or
real full-8B restore is claimed.

![Replay training and evaluation through 750 updates](figures/block8_coverage_replay750_2026-12-05.png)

SVG figure (`docs/figures/block8_coverage_replay750_2026-12-05.svg`, local artifact). Individual training
updates and disjoint 50-update label-weighted means are shown separately. The
full-answer points use fixed cohorts; connecting lines guide the eye and do not
represent seed uncertainty. The figure uses a frozen copy of the first 750
metric rows and a separate report environment; the model environment is unchanged.

All 384 current cases and 768 baseline cases passed contract/hash, roster,
decoded-token, EOS, geometry and aggregate verification. The standalone content
parser reproduced all earlier step-250 numeric diagnostics before use here. No
confirmation result was scored by these analyses.

Continue the frozen control and expanded-data comparison. This trajectory gives
no measured reason to extend this replay recipe simply because training loss is
lower. The pending data intervention can test whether broader parameter coverage
improves these failures. A negative replay trajectory alone cannot distinguish
insufficient coverage, generated-history mismatch and within-block coordination,
and does not establish that further training can never help.

Evaluation audit (`docs/block8_coverage_replay_eval750_2026-12-05.json`, local artifact),
training/recovery audit (`docs/block8_coverage_replay_step750_2026-12-05.json`, local artifact),
[protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
