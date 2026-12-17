# Low-latent arm: halfway development check

The low0.01 arm completes500/1000 updates, its second development evaluation and
committed500-step recovery. These are the same reused256 long/128 short cases;
the registered endpoint, fresh confirmation and causal/oracle controls remain
pending. The current0.1 arm has already completed its fixed1000 endpoint.

| Metric | Common initial | Current0.1 at500 | Low0.01 at250 | Low0.01 at500 |
| --- | ---: | ---: | ---: | ---: |
| Complete long answers | 231/256 | 224/256 | 221/256 | 221/256 |
| Long sorting | 8/32 | 4/32 | 1/32 | 2/32 |
| Strict complete long code | 127/128 | 124/128 | 125/128 | 124/128 |
| Long code, isolated tests passed | 128/128 | 125/128 | 126/128 | 124/128 |
| Short retention | 94/128 | 94/128 | 93/128 | 94/128 |
| Genuine EOS, all cases | 384/384 | 384/384 | 384/384 | 384/384 |

Against common initial, low500 has one long gain/eleven losses, net−10/256
(−3.90625pp). Sorting has one gain/seven losses; three formerly complete code
cases and one copy case fail. Short retention has one gain/one loss, net zero.
Against matched current500, low gains two long cases/loses five, net−3/256
(−1.171875pp): two net sorting losses and one copy loss. Code totals are equal
but the successful case identities differ. Short gains one/loses one, net zero.

The unchanged long aggregate since low250 hides three gains/three losses: one
code test recovers and two new code errors appear; sorting gains two/loses one.
Short gains two/loses one, net+1. Persistent branch and copy errors include793
becoming7933 and58 becoming50. Another branch constant523 becomes5233. A new list
expression contains invalid `x * *74`. The clamp case that already failed strict
format initially now has a properly fenced but wrong function, including a
double-negated lower comparison and wrong upper return value. It therefore
reduces isolated-test success without adding a new complete-answer loss against
initial. There are three stored test failures and one syntax rejection among
long code outputs; the syntax candidate is not executed. This is a generated
content error, not a sandbox or training-software failure. No candidate code is
reexecuted by the metadata analysis. Genuine EOS remains intact throughout.

The halfway results still offer no observed benefit from lowering the latent
coefficient. They do not settle the final comparison: current0.1 later recovered
to233/256 long and96/128 short at1000. Keep low1000 and the registered fresh,
same-backbone causal and all-block comparisons. Do not change the objective or
select an interim checkpoint after inspecting these reused panels. No new loss
mechanism, architectural superiority or broad quality claim follows.

All500 logged draws/exposure and finite metrics/all32 gate entries pass the
independent milestone check. Latest50 fitting means are textCE0.0156465,
latent0.484916 and causalCE0.0000265983; changing fitting batches and differently
weighted objectives do not supply a held-out quality curve. Checkpoint500 is
checked only after the actual commit: pointer/manifest/plan/arm/step and all1388
confined shard lengths (82508452341 bytes), with no payload reread/new restore.
The earlier current-arm premature500 observer failure remains preserved.

Real interim recount attempt5 of12 passes:768 initial/low case records,
14051430 bytes/779 files/29445 token positions. The second bounded descriptive
paired pass binds the current/low recount hashes, common baseline and exact net
counts. All source snapshots, configurations, endpoints and outcomes stay intact.
The next/future outcome-selected experiments will additionally measure the four
required structured suites; none is added to the active frozen study.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/expanded-step-000500-9be88532585f3364/manifest-dev-retention-8.json`
- `validation/interim-evaluations/expanded-step000500.json`
- `validation/interim-evaluations/replay-step000500.json`
- `validation/interim-paired/low-vs-current-step000500.json`
- `validation/training-observations/expanded-step000500.json`
- `validation/training-observations/expanded-recovery-step000500.json`
