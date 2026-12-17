# Low-latent arm: third interim development check

Low0.01 completes750/1000 updates, its third development evaluation and resumes
training under the unchanged protocol. These are reused256 long/128 short cases;
the registered endpoint, fresh confirmation and causal/oracle controls remain
pending. There is one seed per arm.

| Metric | Common initial | Current0.1 at750 | Low0.01 at500 | Low0.01 at750 |
| --- | ---: | ---: | ---: | ---: |
| Complete long answers | 231/256 | 229/256 | 221/256 | 225/256 |
| Long sorting | 8/32 | 7/32 | 2/32 | 5/32 |
| Strict complete long code | 127/128 | 126/128 | 124/128 | 124/128 |
| Long code, isolated tests passed | 128/128 | 127/128 | 124/128 | 124/128 |
| Short retention | 94/128 | 96/128 | 94/128 | 94/128 |
| Genuine EOS, all cases | 384/384 | 384/384 | 384/384 | 384/384 |

Against common initial, low gains three long cases/loses nine, net−6/256
(−2.34375pp). Sorting gains three/loses six, and three initially complete code
cases fail. Short has one gain/one loss, net zero. Against matched current750,
low gains three long cases/loses seven, net−4/256 (−1.5625pp): two net branch-code
losses and two net sorting losses. Short gains none/loses two, net−2/128
(−1.5625pp).

Since low500, five long gains/one loss produce net+4. The copy error recovers,
sorting gains three cases/loses none, and one syntax-error code case recovers
while a different list-code case again substitutes55 for51. Branch constants
793/523 remain7933/5233. All four code failures now have stored functional-test
failures and no syntax rejection; this includes the initially format-incomplete
clamp case, so isolated-test and strict-complete changes need separate accounting.
The same two short cases exchange success against initial as at500; there is
no short change since500. All cases stop at genuine EOS, so the remaining errors
are content errors. No candidate code is reexecuted in this analysis.

The low arm is recovering but still below its common starting score and matched
current arm. Reducing latent weight has not shown an interim benefit. This does
not select a winner or settle the final effect: retain low1000, fresh native/
causal confirmation and all-block diagnostics. Do not change losses, inputs or
decoding or select an interim checkpoint after inspecting this panel. The next
experiment will follow completed cumulative evidence and additionally measure
Sudoku, graph search, maze planning and ConceptARC alongside existing metrics.

Exact750 logged draws/exposure and finite metrics/all32 gate-gradient entries
pass the independent milestone check. Latest50 fitting means are textCE0.00437788,
latent0.478494 and causalCE0.00000710642; changing fitting batches are not a fixed
held-out quality curve. Recovery700 remains committed and independently checked;
750 is not a scheduled100-step recovery point.

The unchanged reader passes real interim attempt6 of12:768 initial/low case
records,14051223 bytes/779 files/29429 token positions, including manifests,
references/contracts, grouped rosters, physical8/all32, EOS and stored strict
scores. The third bounded descriptive matched-count pass also succeeds and
exhausts its planned three-endpoint phase; no further interim pair run is needed.
There is no model or generated-code execution in either metadata pass, and no
new scientific source or active configuration change.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/expanded-step-000750-75766302d70a8ea7/manifest-dev-retention-8.json`
- `validation/interim-evaluations/expanded-step000750.json`
- `validation/interim-evaluations/replay-step000750.json`
- `validation/interim-paired/low-vs-current-step000750.json`
- `validation/training-observations/expanded-step000750.json`
- `validation/training-observations/expanded-recovery-step000700.json`
