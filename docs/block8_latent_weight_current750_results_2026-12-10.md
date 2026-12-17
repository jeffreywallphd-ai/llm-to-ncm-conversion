# Current-latent arm: third interim development check

The current0.1 arm completes its fixed750/1000 development check and resumes
training. Low0.01 has not started. These are the same256 long/128 short reused
development conversations, not fresh confirmation or a between-arm result.

| Metric | Common initial | Current250 | Current500 | Current750 |
| --- | ---: | ---: | ---: | ---: |
| Complete long answers | 231/256 | 225/256 | 224/256 | 229/256 |
| Long sorting | 8/32 | 2/32 | 4/32 | 7/32 |
| Strict complete long code | 127/128 | 127/128 | 124/128 | 126/128 |
| Long code, isolated tests passed | 128/128 | 128/128 | 125/128 | 127/128 |
| Short retention | 94/128 | 95/128 | 94/128 | 96/128 |
| Genuine EOS, all cases | 384/384 | 384/384 | 384/384 | 384/384 |

Against common initial, long development has four gains/six losses, net−2
(−0.78125pp): sorting four gains/five losses and one new code syntax failure.
Other long-family counts are unchanged. Short retention gains one sorting and
one subtraction case, with no lost initial successes, net+2 (+1.5625pp).

Against500, long answers gain eight cases/lose three, net+5. All three code
failures from500 recover, but a different list-code case now has a syntax error:
`* * 5` replaces a valid operand/operator sequence. Thus code improves by two net
cases while error identity changes; it is not simply one persistent failure.
Sorting gains five cases/loses two, net+3. Short retention recovers two earlier
sorting failures and loses no500 successes. The prior single requested-format
failure remains separate from the isolated-test score. Candidate code is not
executed again in this analysis.

This recovery tempers the earlier control-deterioration pattern. The fixed750
aggregate is close to its starting score, with case tradeoffs; it does not show
a robust new gain or identify a loss mechanism. All cases stop at genuine EOS,
so these errors concern content. Keep the fixed1000 endpoint, low0.01 contrast,
fresh/native/causal confirmation and scheduled all-block diagnostics. Do not
select750 because it looks better than500. No active loss/data/decoding change
or addition of the future structured suites is made.

The latest50 fitting batches have mean textCE0.00142843, latent0.450495 and
causalCE0.00000546067, with exact sealed draws and finite metrics/all32 logged
gate entries. Different fitting batches are not a fixed quality curve.

Independent metadata recount passes for all768 initial/current native cases,
their manifests/references/contracts/paired rosters, physical8/all32 geometry,
EOS, stored strict scores and summaries:14,049,655 bytes/29,431 token positions.
This is successful real interim check3 in the finite12-attempt sidecar phase;
no model or generated-code execution occurs. The step700 committed checkpoint
also passes independent pointer/manifest/plan/arm/training-step and all1388
confined shard-length checks (82.508GB); no tensor reread/new restore is claimed.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/replay-step-000750-10b427304e418c0e/manifest-dev-retention-8.json`
- `validation/interim-evaluations/replay-step000750.json`
- `validation/training-observations/replay-step000750.json`
- `validation/training-observations/replay-recovery-step000700.json`

The user-directed four-suite standard applies to next/future outcome-selected
experiments alongside language/retention checks. It does not alter this already
frozen study.
