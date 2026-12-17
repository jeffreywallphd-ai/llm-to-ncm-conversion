# Replay control: fixed 1,000-update endpoint

Training and the final evaluation completed on December 6. Eight-token quality
remained near the step-250 result. The same final weights perform better when
committing one token at a time, while sorting remains weak even under that
policy. Expanded-data training is running; untouched confirmation remains pending.
This report does not select a winning recipe. The final parameter export is saved
and independently verified.

Both policies below keep the physical eight-position canvas, all 32 hierarchy
updates per proposal, greedy generation and a 128-token cap. Complete correctness
requires genuine EOS. One-token commits recompute the hierarchy and refresh the
generated prefix more often; they are a diagnostic on this model, not an
independently trained autoregressive baseline.

| Committed tokens | Long correct /256 | Long code /128 | Short correct /128 | Short code /32 | Long EOS /256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 233 | 128 | 109 | 32 | 256 |
| 8 | 207 | 125 | 90 | 32 | 255 |

Both policies emit genuine EOS on all 128 short cases. Committing one token
recovers 26 long cases with no losses. Short retention gains 21 and loses two
JSON cases, for a net gain of 19. This comparison changes the commit policy and
number of traversals together; it does not isolate a particular layer or establish
a quality-matched speed advantage.

The eight-token trajectory on the same fixed cohorts:

| Parameters / additional updates | Long /256 | Short /128 |
| --- | ---: | ---: |
| Prior direct+500 | 14 | 96 |
| Common650, before replay | 191 | 44 |
| Replay 250 | 209 | 91 |
| Replay 500 | 207 | 87 |
| Replay 750 | 207 | 88 |
| Replay 1000, fixed endpoint | 207 | 90 |

No long cases change correctness between 750 and 1000. Short retention gains
one area case and two sorting cases while losing one sorting case. Relative to
250, long gains one case and loses three; short gains four and loses five. These
are paired changes, not independent evaluation samples. The endpoint remains
1,000 regardless of the earlier scores. Case changes and policy discordances (`docs/block8_coverage_replay1000_changes_2026-12-05.json`, local artifact).

Each long family has 32 cases:

| Family | Commit 1 | Commit 8 |
| --- | ---: | ---: |
| Sort 16 integers | 9 | 0 |
| Copy 32 integers | 32 | 28 |
| JSON with 16 values | 32 | 22 |
| Eight named fields | 32 | 32 |
| Chained arithmetic function | 32 | 32 |
| Branch function | 32 | 31 |
| List function | 32 | 31 |
| Clamp function | 32 | 31 |

At eight-token commits, sorting is a content failure: all outputs parse as integer
sequences, but none has the reference multiset. Seventeen have the required
length and only one is ascending. Copying has four value errors despite all
outputs having 32 values. Of 31 parseable JSON outputs, five contain 15 values
and four other outputs contain incorrect values. The remaining JSON case reaches
the output cap. Long code retains two syntax failures (a repeated variable and
a doubled comma) and one wrong clamp bound (803 in place of 813).
Content audit and examples (`docs/block8_coverage_replay1000_errors_2026-12-05.json`, local artifact).

Short code remains perfect on these tests, while short reverse and sum each score
0/8, multiplication 1/8, area 3/8 and sorting 3/8 at eight-token commits. Aggregate
results therefore hide substantial family-specific weaknesses. Sorting is still
only 9/32 with one-token commits, so reducing the commit size does not resolve
all of its errors. These observations do not establish an architectural ceiling.

Relative to common650, the eight-token long score is +6.25 percentage points
with a descriptive paired 95% case interval [2.34, 9.77]; short retention is
+35.94 points [30.47, 41.41]. Relative to prior direct+500, short retention is
six cases lower, or −4.69 points [−10.16, 0.78]. The latter interval does not
establish equivalence or preservation of the earlier model's short capabilities.
These repeated development intervals condition on these task families and exclude
training-seed variability. The registered retention guard uses common650; the
primary expanded-versus-replay contrast still requires untouched confirmation.

All 1,000 draw records, 46,843 labels (17,654 short / 29,189 long), 4,313 EOS
anchors and 8,000 native views match the frozen plan. All 32 gate gradients per
update are finite. Window 951–1000 label-weighted text CE is 0.005346 and latent
loss 0.536242; median update CE is 0.000024. Late CE windows fluctuate, including
a rise in the final window, so the sampled loss curve is not monotonic.

![Replay training and final commit-policy diagnostic](figures/block8_coverage_replay1000_2026-12-05.png)

SVG figure (`docs/figures/block8_coverage_replay1000_2026-12-05.svg`, local artifact). Gray training
curves show individual updates; colored curves show disjoint 50-update
label-weighted means. Quality curves use eight-token commits on fixed cohorts.
Hollow diamonds show one-token commits only at the final endpoint, with the same
weights. Lines guide the eye; they do not represent training-seed uncertainty.
The figure uses a frozen 1,000-row metric copy and a separate report environment.

All 768 final cases and 768 baseline cases passed contract/hash, roster, decoded-
token, EOS, physical-update geometry and aggregate checks. Generated Python was
executed only by the pinned isolated evaluator; these analyses inspect stored
outcomes. The actual recovery's optimizer already uses FP32 moments, private-RNG
stochastic BF16 write-back and saved rounding state. No optimizer, model, data,
scorer or training-horizon change was made during this run. The prelaunch full
suite passed 821 tests with three optional CUDA skips, and Ruff passed.

The replay worker completed in 38,151.51 seconds (10h 35m 52s), with no failed
attempt. All 135 frozen source files still match their hashes. Its closed work
ledger records 72,098 work units, 6,469,236 source positions, 275,230 answer
positions and 245,544 canvas positions. Cumulative logical writes are
924,226,129,002 bytes; retained attempt files occupy 16,542,713,754 bytes. Arm work,
write and storage caps passed checks; the overall study is still running.

The final 1,388-shard full recovery was audited while present. Following the
prespecified retention policy, optimizer payloads were retired after verified
export; metadata and retirement markers remain. The 329 exported weight shards
and tokenizer hashes passed independent checking, and a streamed parameter
fingerprint exactly matches the weights used for this final evaluation. The
parameter export supports a future warm start. Exact optimizer continuation
after retirement is unavailable; no real full-8B restore test is claimed.
Completed-arm closure (`docs/block8_coverage_replay_final_audit_2026-12-06.json`, local artifact),
export integrity (`docs/block8_coverage_replay_export1000_2026-12-05.json`, local artifact),
captured full-state audit (`docs/block8_coverage_replay_recovery1000_2026-12-05.json`, local artifact).

Continue the paired expanded-data arm, launched at 01:05:51 UTC on December 6
from the same common650 parameters and a fresh optimizer. That intervention tests whether broader parameter coverage
helps these remaining failures while measuring short-task retention. This control
trajectory gives no measured reason to extend replay solely on its training
loss. Broader data, generated-history mismatch and within-block coordination
remain candidate explanations to discriminate after the fixed comparison;
none is established by this control alone.

Evaluation audit (`docs/block8_coverage_replay_eval1000_2026-12-05.json`, local artifact),
completed-update audit (`docs/block8_coverage_replay_step1000_2026-12-05.json`, local artifact),
[protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
