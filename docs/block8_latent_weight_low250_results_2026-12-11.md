# Low-latent arm: first interim development check

The low0.01 arm completes250/1000 updates and its first development check. The
unchanged controller resumes training. The same256 long/128 short conversations
are reused; the registered between-arm endpoint remains1000 updates, followed by
fresh confirmation and causal/oracle controls. There is one seed per arm.

| Metric | Common initial | Current0.1 at250 | Low0.01 at250 |
| --- | ---: | ---: | ---: |
| Complete long answers | 231/256 | 225/256 | 221/256 |
| Long sorting | 8/32 | 2/32 | 1/32 |
| Strict complete long code | 127/128 | 127/128 | 125/128 |
| Long code, isolated tests passed | 128/128 | 128/128 | 126/128 |
| Short retention | 94/128 | 95/128 | 93/128 |
| Genuine EOS, all cases | 384/384 | 384/384 | 384/384 |

Against common initial, low has one long gain/eleven losses, net−10/256
(−3.90625pp). Sorting gains one case and loses eight. Two code cases acquire wrong
constants, and one copy case substitutes50 for58. The branch-code constant793
becomes7933; the list-code multiplication constant51 becomes55. Both candidates
are formatted Python but fail stored isolated tests; the original single format
failure remains separate. Short retention gains two sorting cases and loses
three, net−1/128 (−0.78125pp). All384 stop at genuine EOS, so these measured
failures concern answer content rather than missing termination.

At matched250 updates, low gains one long case and loses five against current,
net−4/256 (−1.5625pp). This is one net sorting loss, two code losses and one copy
loss. Short gains one case/loses three, net−2/128 (−1.5625pp). Paired effects are
derived from the two independently recounted change sets against the identical,
hash-bound initial panel, and match the summary-count differences exactly.

Reducing latent weight has not shown an early benefit in these reused panels.
Both matched250 arms are below their common initial. This does not settle the
final contrast: current0.1 later recovered to233/256 long and96/128 short at1000,
with changing error identities. Keep the registered low1000 endpoint, fresh
native/causal comparison and all-block diagnostics. Do not stop early, select an
interim checkpoint, remove the hierarchy or change losses to improve this result.
Raw pre-AdamW gradient ratios alone did not prove latent-loss harm; this check
does not identify a competing mechanism either.

Exact250 logged draws/exposure and finite metrics/all32 gate-gradient entries are
independently verified. The latest50 fitting batches average textCE0.0216690,
latent0.504888 and causalCE0.00137263. Changing fitting batches are not held-out
quality evidence, and total objectives with different coefficients are not a
common quality measure. Recovery200 is the latest committed checkpoint;250 is
an evaluation point, not a scheduled100-step recovery commit.

The unchanged interim reader already supports both arm labels. It passes real
phase attempt4 of12: all768 initial/low case records, manifests/references,
contracts, grouped roster, physical8/all32 geometry, EOS, stored strict scores
and summaries;14051275 bytes/779 files/29432 token positions. No model or candidate
code executes in this recount. A separate bounded descriptive-pair metadata pass
reads the two closed recounts; it adds no significance test or model execution.
The active fa source, fixed endpoint and failed historical outcomes stay intact.

Sudoku, graph search, maze planning and ConceptARC remain required additional
measurements for the next and future outcome-selected experiments, alongside
language/retention checks. Their adoption checks wait for the entire current GPU
workflow to become idle; they are not added to this frozen study.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/expanded-step-000250-003e57f92d2d5c58/manifest-dev-retention-8.json`
- `validation/interim-evaluations/expanded-step000250.json`
- `validation/interim-evaluations/replay-step000250.json`
- `validation/interim-paired/low-vs-current-step000250.json`
- `validation/training-observations/expanded-step000250.json`
- `validation/training-observations/expanded-recovery-step000200.json`
