# Replay control at500 updates

The second scheduled full-answer check completed. Both1000-update endpoints
remain fixed; the expanded arm and locked confirmation are pending. All384
current cases and both frozen baselines passed the
evaluation audit (`docs/block8_coverage_replay_eval500_2026-12-05.json`, local artifact), including
contract/hash, decoded-token, identity, EOS, physical32-update geometry and
independent aggregate checks. Every rollout commits eight physical prediction
slots with a128-token cap.

| Model/check | Long dev complete /256 | Long functions /128 | Short retention /128 | Short functions /32 |
| --- | ---: | ---: | ---: | ---: |
| Prior direct+500 | 14 | 0 | 96 | 32 |
| Common650 initialization | 191 | 100 | 44 | 3 |
| Replay250 | 209 | 124 | 91 | 32 |
| Replay500 | 207 | 124 | 87 | 32 |

Training-view loss continues falling while this full-answer check is slightly
below250. Long dev gains1 case and loses3; short retention gains2 and loses6.
The additional clamp success is offset by one branch and two JSON losses. Short
function performance remains32/32; the retention changes are arithmetic/sequence
cases. These are repeated looks at fixed panels from one trained seed. They show
no observed quality gain between250 and500 and do not establish a mechanism or
an optimal stopping point. Preserve the fixed endpoint comparison.

| Long family,32 cases each | Common650 | Replay250 | Replay500 |
| --- | ---: | ---: | ---: |
| Sorting16 | 0 | 0 | 0 |
| Copy32 | 31 | 29 | 29 |
| JSON16 | 28 | 24 | 22 |
| Fields8 | 32 | 32 | 32 |
| Operation chain | 32 | 32 | 32 |
| Branch | 28 | 31 | 30 |
| List operations | 27 | 31 | 31 |
| Clamp | 13 | 30 | 31 |

The same duplicated-variable and doubled-comma syntax failures persist. One
branch function copies an incorrect coefficient, and one clamp function still
copies an incorrect bound. Long code therefore has two syntax and two functional
failures. One JSON case reaches the output cap: genuine EOS is255/256 long and
128/128 short. Case changes and error examples (`docs/block8_coverage_replay500_changes_2026-12-05.json`, local artifact)
preserve the raw outputs without executing generated code in the analysis.

Compared with common650, long dev has26 newly correct/10 lost cases, for+6.25pp
with a descriptive paired95% case interval [2.34,10.16]. Short retention has46
newly correct/3 lost, for+33.59pp [28.12,39.06]. It remains9 cases below the prior
direct+500 score (−7.03pp [−12.50,−1.56]). These intervals condition on the sampled
families and exclude training-seed variation; repeated dev looks do not replace
the prespecified untouched confirmation contrast. The active retention guard is
relative to common650, so passing it would not prove recovery of prior short skills.

Window451–500 label-weighted text CE is0.006460 and latent loss0.559826;
median step CE is0.000095. These sampled teacher-forced losses do not substitute
for the complete-answer measurements. All500 draws,23413 labels,2157 EOS anchors
and32 finite gate gradients/update passed auditing. Recovery500 committed after
the evaluation and training resumed. Its1388-shard full-state metadata, parameter/
optimizer names, FP32 moments and shard byte lengths passed auditing. No full-8B
restore test is claimed.

![Replay training and evaluation history](figures/block8_coverage_replay500_2026-12-05.png)

SVG figure (`docs/figures/block8_coverage_replay500_2026-12-05.svg`, local artifact). Raw training points
and disjoint50-update label-weighted means are shown separately. Full-answer
points show the same fixed cohorts; lines guide the eye and do not represent
seed uncertainty. The figure uses a frozen copy of the first500 metric rows;
the model environment was not modified to render it.

Continue the frozen comparison. In deciding the next study after both endpoints
and confirmation, consider preservation of older skills and correct numeric
content alongside code-format gains. Lower supervised loss alone is insufficient
evidence for a longer continuation. No architecture, objective, scorer, budget,
training horizon or checkpoint-selection rule changed after this check.

[Protocol](block8_coverage_pilot.md), [quarter-run report](block8_coverage_replay250_results_2026-12-05.md),
[cumulative record](experiment_summary.md).
