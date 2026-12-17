# Completed full-hierarchy latent-weight comparison

Reducing latent supervision from0.1 to0.01 did not improve the registered native8
outcome. Both arms completed1000 updates, all fixed evaluations/exports and all18
workflow jobs closed, and controller66620 exited0. There is no selected winner or
reason from this study to extend the low-weight arm.

Run: `runs/block8_latent_weight/20261210-latent001-r2`.
Plan SHA256: `9d6bfb89310b79a874054862b996f566b0c8d9b9603bc74be64b01cc1ed28142`.
Executed source: `fa4758ae4c53c23afc8e5dee1a0bd421d2c615a7263c029a6d562cbf9ddde155`;
978 full software tests passed with three optional skips, plus Ruff, before launch.
The newer structured-evaluation implementation was not part of this frozen run.

## Fixed outcomes

| Strict complete-answer outcome | Common initial | Latent0.1 | Latent0.01 |
| --- | ---: | ---: | ---: |
| Fresh long, native8 |457/512|461/512|457/512|
| Fresh long, same-weights causal AR |511/512|508/512|508/512|
| Fresh short, native8 |187/240|188/240|185/240|
| Fresh short, same-weights causal AR |211/240|211/240|212/240|
| Full short, native8 |203/256|204/256|201/256|
| Fresh long sorting, native8 |13/64|17/64|16/64|
| Fresh long sorting, causal AR |63/64|60/64|60/64|
| Fresh long strict code, native8 |252/256|252/256|249/256|

The full short panel includes16 explicitly reused code_add roots; the other240
are fresh parameters in the same synthetic families. Every profile reaches
genuine EOS on all768 cases. Code results are existing outcomes from the pinned
isolated harness; this analysis never executes generated code.

The registered low-minus-current primary effect is−4/512=−0.78125 percentage
points: nine gained and13 lost complete answers. Its family-stratified paired
95% case interval is[−2.5391,+0.9766]pp; nominal exact McNemar p=0.5235.
The interval does not support the registered+5pp practical benefit on this panel.
The study's `promising_for_seed_replication` criterion is false. All registered
−5pp retention guards pass; passing retention does not supply a quality gain.

Current-minus-initial native long is+0.78125pp, interval[−0.78125,+2.34375]pp.
This is not a compelling improvement either. Current native8 trails its own
same-weights causal decoder by47/512=9.1797pp, interval[−10.7422,−7.6172]pp.
Forty-three of the net47-answer gap come from sorting and four from code.
The common initial is the adapted a7cb export, not original pretrained Qwen.
Decoding work and architecture paths differ; these are not equal-compute speed
comparisons or isolated proof of the hierarchy's causal contribution.

## Gold-prefix localization

The independently validated all-block reader checks64 reused development
conversations per checkpoint,3408 gold positions and448 block views per model.
Every reference block, including interiors and partial terminal tails, is tested.

| Gold-prefix metric | Initial | Latent0.1 | Latent0.01 |
| --- | ---: | ---: | ---: |
| Correct tokens |3388/3408|3394/3408|3390/3408|
| Slot1 |448/448|448/448|448/448|
| Slot2 |446/446|446/446|446/446|
| Slot8 |401/408|404/408|399/408|
| Conversations with every oracle block exact |55/64|56/64|56/64|
| Free outputs exactly equal to reference |55/64|56/64|56/64|
| Free complete task-correct answers |57/64|58/64|58/64|
| Same-prefix prediction mismatches |0/3222|0/3246|0/3278|

First oracle and first free divergence agree in all64 conversations for every
checkpoint. There are no all-oracle-exact/free-inexact cases. For current0.1,
seven of eight first errors occur in slots5–8; six failing reference sequences
are sorting and two are branch-code canonicalization. Task correctness can admit
nonidentical valid code, explaining the difference from exact-reference counts.

This supports a residual within-block prediction problem rather than a first
error explained solely by previously generated bad prefixes. It does not rule
out subsequent error propagation. The frozen oracle slices valid states before
the output head, while free generation projects all eight states:40 partial
terminal views have different projection row counts. No mismatch is observed,
but this is measured agreement, not a universal numerical-equivalence guarantee.
Token counts are nested within conversations; no independent-token confidence
interval or broad semantic claim follows from these slot proportions.

Actual training already samples interiors:2862 of4000 long views are middle
blocks, with568 first and570 terminal;3584 unique long record windows. The
earlier929/930 first/terminal diagnostic sampling limitation does not describe
the training draw bank. Adding supposedly missing middle training is not the
next intervention.

## Training, recovery and limitations

Both arms use identical original1664 cached records,512 long/512 short fitting
roots,8000 draw views,49747 labels,3420 EOS anchors,19311 short and30436 long
positions. Both start from a7cb with fresh identical optimizers/private rounding
RNG, all32 hierarchy updates, all16 positive latent losses and unchanged teacher/
codec targets. The coefficient is the sole scientific arm difference.
Fixed1000 endpoints are used; development never selects a checkpoint.

![Stored training losses, rolling25 completed updates](figures/block8_latent_weight_losses_2026-12-11.png)

![Gold-prefix slot accuracy and fresh complete-answer scores](figures/block8_latent_weight_diagnostics_2026-12-11.png)

Both workers verified329 export-shard hashes and tokenizer integrity before
retiring1388 optimizer-state shards each. Closed-owner audits separately verify
publication/exposure/export metadata and retirement. The earlier full8B recovery
gate proved an actual fresh-process restore and continued update; no new tensor
restore was performed to publish this report. Parameter exports remain available
for subsequent fresh-optimizer experiments.

One training seed per arm excludes seed variance from the intervals. Fresh
parameters share synthetic task families and reused development/oracle roots are
tracking diagnostics. This study does not establish broad language equivalence,
novelty, semantic concepts, structured-task superiority or speed.

## Consequence for the next experiment

The leading training test is **uniform versus normalized later-slot native CE**,
with latent0.1, physical8, all32 hierarchy updates and the rest of the recipe held
fixed. Keep EOS weight1; normalize positive content weights to sum to the same
content-token count within each block. The intervention must change allocation
across slots, not total label/EOS exposure or loss normalization. It remains a
proposed experiment, not an implemented or measured improvement.

Measure free complete answers, exact blocks and first-error slots alongside
existing retention/causal controls. Add Sudoku, graph search, maze planning and
ConceptARC, with the original Qwen AR reference and explicit task-adaptation
status. The new reference plan admits all four suites; five complete ConceptARC
roots are excluded by actual context admission, leaving86 test task roots with
all258 queries. It is a reported subset of the official160-task corpus.

If slot weighting helps, replicate the fixed endpoint with new seeds and a fresh
confirmation set. If it changes token loss without complete-answer gains, test
joint-block consistency/within-block communication. If held-in prediction remains
strong while transfer is weak, the next controlled factor is unique-problem
diversity. If structured scores are uniformly at floor, calibrate/match task
adaptation before interpreting architectural value. Previous unchanged2→4→8
curriculum, width scans and on-policy KL recipes need not be repeated.

Machine evidence: `results-compare.json`, the six files under
`validation/confirmation-evaluations/`,
`validation/oracle-analysis/completed-analysis.json`,
`validation/closed-endpoints/` and the immutable training-observation receipts in
the run above. Historical failures, source snapshots and configurations remain.
