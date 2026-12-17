# Current-latent arm: halfway reused-development check

The fixed current0.1 arm reaches500/1000 updates and completes its second
development evaluation. Low0.01 has not started. This reuses the same256 long
development and128 short-retention conversations; it is not fresh confirmation,
a between-arm effect or an estimate of training-seed robustness.

| Metric | Common initial | Current250 | Current500 |
| --- | ---: | ---: | ---: |
| Strict complete long answers | 231/256 | 225/256 | 224/256 |
| Long sorting | 8/32 | 2/32 | 4/32 |
| Strict complete long code | 127/128 | 127/128 | 124/128 |
| Long code, isolated tests passed | 128/128 | 128/128 | 125/128 |
| Short retention | 94/128 | 95/128 | 94/128 |
| Genuine EOS, all cases | 384/384 | 384/384 | 384/384 |

Relative to common initial, long development gains three cases and loses ten,
net−7 (−2.734375pp). Sorting accounts for three gains/seven losses, net−4; code
adds three new failures. Other long families remain unchanged. The code failures
are two syntax errors and one failed isolated test, not just formatting changes.
The prior single formatting failure remains separate from semantic test success.
Stored examples include duplicated operators/operands and a changed numerical
constant. Candidate Python is not executed again by this analysis.

Short retention gains two different cases and loses two, leaving the total
unchanged. Sorting falls5/8 to4/8 and subtraction rises7/8 to8/8. Relative to250,
long correctness has three gains/four losses: sorting improves by two net cases
while code declines by three. Hence a small sorting rebound does not restore
the initial aggregate or establish overall improvement. All outputs reach genuine
EOS, so the observed failures concern content rather than failure to terminate.

The interpretation remains a warning about continued-training control drift.
It does not identify latent supervision as the cause or show that0.01 prevents
it. The latest50 fitting batches have mean textCE0.0189127, latent0.462378 and
causalCE0.000203995, with finite logged metrics/all32 gate entries and exact
sealed draws; changing fitting batches are not a quality trend. Retain the
fixed1000 endpoints, final paired fresh tests/causal controls and scheduled
all-block oracles. Any later low-versus-current win must also be compared with
common initial. No loss, data, decoding, checkpoint-selection or endpoint change
is made in response to this interim result.

The independent metadata recount verifies the sealed plan, closed initial owner,
both complete evaluation manifests, all768 native case references/contracts/
hashes/rosters, physical8/all32 geometry, EOS, stored strict scores and summaries.
It reads14,049,757 bytes/29,438 generated token positions under the existing
64MiB/1100-file/100k-position/60s cap. This is the second successful real interim
check in the finite12-attempt sidecar phase; no model or generated-code execution
occurs. The checker previously passed a complete synthetic panel and ten negative
field tests; those are software evidence only.

Evidence under `runs/block8_latent_weight/20261210-latent001-r2/`:

- `evaluations/replay-step-000500-3ff084794216e23f/manifest-dev-retention-8.json`
- `validation/interim-evaluations/replay-step000500.json`
- `validation/training-observations/replay-step000500.json`

The frozen training loop evaluates before saving at shared250/100-step milestones.
An independent read-only observer prematurely expected checkpoint500 during
evaluation; its assertion failure/declared read allowance is preserved in
`validation/training-observations/replay-recovery-step000500-premature-check.json`.
The pointer correctly still selected400 then. This is an observer ordering
mistake, not a model/checkpoint failure, and no model restart or retry-budget
reset follows. After this evaluation closes, the same worker begins the normal
step500 atomic save. The successful step400 metadata audit remains preserved.

The separately delegated Sudoku/graph/maze/ConceptARC implementation is work for
the next experiment. It does not alter these data or outcomes; existing endpoints
are not thereby task-adapted to the new puzzle suites.
