# Coverage-pilot baselines

These measurements precede either1000-update coverage arm. Both exports were
frozen and evaluated on the same new256 long dev conversations and original128
short retention conversations, with128-token output caps, greedy eight-token
commitment, eight physical slots and all32 hierarchy updates per proposal. No
confirmation cases were scored. All768 raw cases passed contract/hash, identity,
EOS, geometry and independent aggregate checks in the
baseline audit (`docs/block8_coverage_baseline_audit_2026-12-05.json`, local artifact).

| Export | Long dev complete /256 | Long functions complete /128 | Long EOS /256 | Short complete /128 | Short functions complete /32 | Short EOS /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior direct+500 | 14 | 0 | 248 | 96 | 32 | 128 |
| Common650 gate initialization | 191 | 100 | 256 | 44 | 3 | 126 |

The gate weights transfer substantially beyond the sixteen held-in examples on
these shared-family long tasks, but show a large regression on the older short
panel. They gain177 long cases and lose52 short cases relative to direct+500.
This before/after trajectory changes training exposure and selection together;
it is not a matched causal ablation of one ingredient. It does not establish
broad instruction quality or architectural superiority.

| Long family,32 cases each | Prior direct+500 | Common650 |
| --- | ---: | ---: |
| Sorting16 | 0 | 0 |
| Copy32 | 14 | 31 |
| JSON16 | 0 | 28 |
| Fields8 | 0 | 32 |
| Operation chain | 0 | 32 |
| Branch | 0 | 28 |
| List operations | 0 | 27 |
| Clamp | 0 | 13 |

Sorting remains0/32, extending the preceding0/2 dev observation without pooling
the cohorts. Clamp is another weakness. Of28 failed long code cases from the650
export,22 have syntax errors and6 run but fail functional tests. On short code,
29/32 have syntax errors and the remaining3 pass; examples include the invalid
statement `return = x + 58`. This pattern is consistent with interference or
forgetting during narrow continuation, while the current measurements do not
isolate its mechanism. EOS is mostly intact, so better stopping alone would not
repair the observed correctness regression.

Complete functional correctness need not equal reference-token identity. The650
export has188 exact references versus191 complete-correct long answers, and41
versus44 on short retention. The six differences are valid code alternatives:
two add a harmless unary plus, one adds a blank line and three use an equivalent
temporary variable. Each passes the eight pinned isolated tests. Preserve these
outputs and the functional criterion; do not replace it with reference matching.

The active comparison stays fixed: both arms start from these same650 parameters,
use the same512 short training examples and matched label/EOS exposure, and differ
in long-parameter coverage. The preregistered retention guard compares each final
arm with the common650 initialization. Passing that guard would not demonstrate
recovery of the prior96/128 short score. Report both reference points and inspect
the absolute tradeoff before a follow-up scale-up or seed replication decision.
Do not change the present horizon, retention threshold or locked confirmation
based on these baseline observations.

Actual full training admission passed for replay. Its first ten updates are
finite with32 gate gradients, and a complete step10 full-state recovery has been
committed. These are operational observations, not final-arm quality results or
a measured full-8B restore test. The8B recovery payload is retained while this
arm remains active. [Protocol](block8_coverage_pilot.md),
[cumulative results](experiment_summary.md),
launch observation (`docs/block8_coverage_launch_observations_2026-12-05.json`, local artifact).
