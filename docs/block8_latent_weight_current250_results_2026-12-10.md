# Current-latent arm: first interim development evaluation

The current0.1 arm completes its fixed250-update evaluation and resumes training
toward1000. The low0.01 arm has not started. These are the same reused256 long
development and128 short-retention conversations as the common-initial check;
they are not the sealed fresh confirmation or a between-arm quality result.

| Strict complete answers / metric | Common initial | Current0.1 at250 |
| --- | ---: | ---: |
| Long development | 231/256 | 225/256 |
| Long sorting | 8/32 | 2/32 |
| Long code, including required format | 127/128 | 127/128 |
| Long code, stored isolated tests passed | 128/128 | 128/128 |
| Short retention | 94/128 | 95/128 |
| Genuine EOS, all cases | 384/384 | 384/384 |

All other long-family complete-answer counts are unchanged. Sorting loses eight
previously correct cases and gains two different cases, for a net six-answer
decline (−2.34375pp across long development). Short retention gains one divide
case and swaps one sorting success for another, net+1 (+0.78125pp). Correctness
changes concern content rather than failure to stop. Errors include duplicated,
omitted and out-of-order sorting items. The all-pass code-test count and127
strict code completions distinguish semantic test success from the unchanged
single requested-format failure.

This is a warning about control deterioration, not evidence that latent weight
causes it or that0.01 fixes it. There is no new causal-control result or training-
seed estimate. Complete both fixed1000 endpoints and the sealed paired native/
causal confirmations. If low weight later beats this control, compare it with
common initial as well before claiming improvement beyond the starting model.
Do not select an interim checkpoint, change losses, add steps or inspect the
fresh panel in response to this result.

The evaluation directory identifies fingerprint prefix `cc278ddaf08c10f2`;
the exact full fingerprint is recorded in its immutable manifest below.

Independent recount verifies the sealed plan, closed common-initial publication,
both complete manifests, all768 native case references/hashes/contracts, exact
paired group rosters, full physical8/all32 geometry, genuine EOS, stored strict
scores and family summaries. It executes neither a model nor generated Python.
Actual recount:14,049,970 metadata bytes and29,452 generated token positions in
0.352s, inside64MiB/1100-file/100k-position/60s per-attempt caps and
a12-attempt enclosing phase. Its metadata-only fixture check passes one complete
384-case synthetic panel and ten inconsistent-field rejections; these fixtures
support software behavior, not research quality. Ruff passes for both sidecar
files. The model uses unchanged sealed fa4758ae, with its prelaunch978-test full
validation; no new model source is deployed.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/replay-step-000250-cc278ddaf08c10f2/manifest-dev-retention-8.json`
- `validation/interim-evaluations/replay-step000250.json`
- `validation/training-observations/replay-step000250.json`
- `validation/training-observations/replay-recovery-step000200.json`

The last item verifies the committed1388-shard/82.508GB step200 recovery pointer,
manifest/plan/arm/training metadata and all confined shard lengths. It does not
reread tensor payloads or perform a fresh restore. Actual full-state restoration
was separately measured in the earlier recovery gate.
