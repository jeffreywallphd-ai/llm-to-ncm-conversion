# Replay control at250 updates

This is the first scheduled interim check of the replay control. Both1000-update
endpoints remain fixed; the expanded arm has not started and confirmation remains
locked. Greedy full8 generation uses128-token caps and the unchanged physical
eight-slot/32-update hierarchy. The
evaluation audit (`docs/block8_coverage_replay_eval250_2026-12-05.json`, local artifact) verified all384
current cases and both frozen baseline panels, including contracts/hashes, decoded
token strings, identities, EOS, physical geometry and recomputed aggregates.

| Model | Long dev complete /256 | Long functions /128 | Short retention /128 | Short functions /32 |
| --- | ---: | ---: | ---: | ---: |
| Prior direct+500 | 14 | 0 | 96 | 32 |
| Common650 initialization | 191 | 100 | 44 | 3 |
| Replay control +250 | 209 | 124 | 91 | 32 |

All256 long and128 short cases stopped with genuine EOS at250. Relative to the
common initialization, long dev gains26 cases and loses8, for18 net gains;
short retention gains48 and loses1, for47 net gains. Short function syntax has
recovered from29 failures to zero. Short total performance remains five cases
below the prior direct+500 score: one linear, one reverse and three sorting cases
are lost, with no newly correct cases relative to that prior export.

This is promising evidence for the combined rehearsal/long-replay continuation.
The before/after change does not isolate the effects of replay ratio, further
updates, optimizer reset or rate schedule. It does not establish that expanded
parameter coverage helps; that matched arm and the locked comparison are pending.

| Long family,32 cases each | Common650 | Replay250 |
| --- | ---: | ---: |
| Sorting16 | 0 | 0 |
| Copy32 | 31 | 29 |
| JSON16 | 28 | 24 |
| Fields8 | 32 | 32 |
| Operation chain | 32 | 32 |
| Branch | 28 | 31 |
| List operations | 27 | 31 |
| Clamp | 13 | 30 |

The net long gain combines stronger code with weaker copying/JSON cases. Clamp
has18 newly correct and1 newly wrong case; copy has1 gain/3 losses and JSON4
losses. The four remaining long-code failures comprise two syntax errors
(`x x` and a doubled comma) and two functional errors: a missing `x` in the
affine expression and an incorrect clamp bound. Preserve every strict score.

Content diagnostics (`docs/block8_coverage_replay250_errors_2026-12-05.json`, local artifact) show that
sorting failure is substantive. All32 outputs parse as comma-separated integer
sequences, but none preserves the required input multiset; only10 contain the
required16 items, and only2 are ascending. Copy retains32 items in every case
but has three value errors. All32 JSON outputs parse; five omit one integer and
three have other value errors. Relaxing cosmetic whitespace does not repair these
failures. Free-running differences do not isolate the first-error mechanism or
establish an architectural floor. Final physical8/commit1 diagnostics remain
scheduled for the fixed endpoint.

Descriptive family-stratified paired bootstrap intervals at this interim look:
long versus common initialization +7.03pp [3.52,10.94]; short +36.72pp
[32.03,41.41]. Short versus the prior direct+500 is−3.91pp [−7.03,−1.56].
Intervals measure case variation on fixed families, exclude training-seed
variation and accompany repeated dev looks. The short-versus-prior nominal exact
McNemar p is0.0625; do not turn the descriptive bootstrap interval into a formal
claim of either equivalence or complete recovery. The preregistered primary test
remains expanded-minus-replay on untouched confirmation after both fixed exports.

All250 training draws,11752 valid labels,1071 EOS anchors and32 finite gate
gradients/update passed the operational audit (`docs/block8_coverage_replay_step250_2026-12-05.json`, local artifact).
The201–250 label-weighted text CE is0.048437, latent loss0.616421. These are sampled
teacher-forced losses, separate from the complete-answer results above. Recovery
is200; evaluation completed and training continued. No model/source/recipe,
scoring criterion or horizon was changed in response to this check.

[Protocol](block8_coverage_pilot.md), [baseline report](block8_coverage_baseline_2026-12-05.md),
[cumulative record](experiment_summary.md).
