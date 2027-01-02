# EDR-0015 · Context-specific predictive-state supervision at Block8

Accepted on 2027-01-01 for implementation and bounded qualification. Model
execution requires the software, teacher, numerical, storage and cold-recovery
gates below. The active scale is eight tokens.

## Evidence and research choice

The audited slot-query study completed both 1,280-step fits and 32,680 fresh
evaluation passes. Late native generation completed 92/128 generic sequence
pairs, early native generation 88/128 and the preceding spatial model G 81/128.
G's causal mode completed 126/128, while the late model's causal mode reached
127/128. Correct preceding blocks left substantial errors in native positions
seven and eight. The placement comparison failed its primary, mechanism and
breadth requirements. [Audited results](../block8_slot_query_results_2027-01-01.md).

Spatial use and near stopping improved, while directed text conversion,
Sudoku, ConceptARC and raster-maze solving remained weak. Earlier concentrated
practice, legality objectives, relation propagation, prefix scans, positional
changes and repeated exposure left important acquisition or execution failures.
These outcomes motivate a larger change in supervision.

The selected test asks whether the strong causal predictor's context-specific
internal states can teach the parallel generator to form useful states for each
answer position. A same-token mean control measures the contribution of the
context residual. A learned retrieval or joint-block readout is the leading
architecture alternative. Broader verified constraint and shape traces offer
the leading capability direction when acquisition remains limiting. Another
placement, learning-rate or exposure adjustment offers less information now.

A separate Astra 6.3 xhigh agent reviewed the completed results. A second Astra
6.3 xhigh agent planned the successor. The lead authenticated their inputs,
reconciled 252 result cells and accepted this scientific intervention.

## Fixed training comparison

Train two independent continuations from the same immutable G step-1,280
checkpoint. Both use the late-query geometry, a zero-initialized FP32 offset
matrix, eight physical answer histories, 32 hierarchy updates, 384 latent
channels, 184 compact cells and sixteen code taps. Inference uses one original
backbone traversal per eight-token canvas.

| Role | Supervision target | Completed optimizer steps |
| --- | --- | ---: |
| AVG, `trajavg` | Unnormalized mean of unit teacher vectors within category, slot and target-token group | 1,280 |
| CTX, `trajctx` | Context-specific unit teacher vector for the same supported training position | 1,280 |

Both runs use the exact R9 draw order, 10,240 views, 63,224 supported labels and
4,800 genuine EOS labels. The optimizer selects 205 tensors and 311,542,432
values. Q/V updates cover original layers 1–4, 17–20 and 33–36. Peak learning
rates are 2e−6 for Q/V, 2e−5 for the hierarchy and 3e−3 for the spatial
projection and offsets. Preserve AdamW, clipping at one, accumulation eight,
20 warmup steps, cosine decay, training seed 20261220 and private stochastic
rounding seed 1729. Select the fixed 1,280-step endpoints.

The completed R9 late-query endpoint Y supplies a no-additional-state-loss
reference. Its reuse requires exact zero-coefficient loss and selected-gradient
parity, plus first-update model, optimizer, RNG and buffer agreement with its
frozen executor. G remains the direct initialization and serialization authority.
R9 supplies the comparison and Y provenance.

## Teacher targets and data preparation

Use frozen G in causal mode. For prompt and correct earlier blocks p and a
supported next block y of length n, feed p followed by y through n−2. Extract
the state at `len(p)−1+i` for label i, after the original final normalization
and before the language-model head. Full causal masks and natural positions
apply. The teacher uses correct within-window history. Native model inputs
contain the prompt, prior committed blocks and public masks.

| Eligible category | Ordered views | Supported labels | Genuine EOS | Teacher source positions |
| --- | ---: | ---: | ---: | ---: |
| Movement copying | 1,536 | 11,264 | 256 | 160,256 |
| Sorting | 1,536 | 12,288 | 256 | 156,672 |
| Long language and code | 768 | 5,811 | 115 | 90,102 |
| Short retention | 768 | 3,648 | 551 | 36,071 |
| Total | 4,608 | 33,011 | 1,178 | 443,101 |

Keep all 4,759 original frozen contextual codec targets and their owners.
Requalify complete conversation trees, puzzle families, paired edits, equivalent
sequences, sorting multisets, task queries and source templates. Preserve true
answer support, censored boundaries and genuine terminals. Recovery views must
join the same authenticated training cache.

Store raw BF16 teacher rows in ordered, immutable chunks. Accumulate channel
means and population variances in CPU FP64, then store FP32 statistics. The
scale floor is one tenth of the global channel standard deviation or 1e−6,
whichever is larger. Whiten each row and normalize its L2 norm with a 1e−6 floor.

There are 544 category × physical-slot × actual-token groups. Compute each
prototype as the occurrence-weighted arithmetic mean of the reloaded unit
teacher vectors. Retain its magnitude. All 23,552 sequence labels have at least
eight contributing training roots per group. The 106 short-category labels
with single-root groups are explicitly recorded.

Add `1 − dot(unit_student, target)` at coefficient one on eligible positions.
Average the eligible sum over all supported labels in the eight-view update.
Native token CE, the 0.1 codec term and the 0.1 causal anchor continue.
Puzzle rehearsal receives the original objectives. Teacher states, target IDs,
true supports, normalization and group lookup are consumed in the loss.

At fixed student parameters, the unnormalized mean preserves the expected loss
and pre-clipping gradient of uniform within-group teacher permutations. Record
contextual and mean losses, residual energy, gradient ratios and cosine at their
declared interfaces, clipping and actual parameter updates by task and quarter.

## Qualification gates

Require complete same-source pytest and Ruff, actual tensor and sharded-recovery
checks, every supported length from one through eight, EOS-only targets, all
36 original layers, all 32 updates and all sixteen code losses. Check both
activation-checkpoint paths, frozen targets, off-selection bytes, prompt-only
state independence, same-length causal suffix isolation and shifted label
alignment. Exhaustive tiny permutation checks verify mean-control gradients.
Independent regrouping must reproduce statistics and prototypes within 2e−6.

The additional teacher must score at least 95% supported top-one accuracy in
each sequence category and 85% in each language category. Each sequence
category must have occurrence-weighted `E[||unit_teacher − prototype||²] ≥ 0.01`,
summing channels before averaging rows. Require 32 exact cold-replay windows
and 32 same-length future-suffix witnesses. Verify all ordered cache joins,
group counts, independent roots and raw offsets.

Qualify zero-coefficient output, objective, gradient and first-update parity.
Live supervision must reach selected parameters and produce distinct CTX and
AVG gradients. Restore the untouched calibration owner after its disposable
update. Each actual role must pass atomic step-one save and independent cold
steps two and three, including mixed data and 2,329-position stress geometry.
Register both role IDs and same-role normal reload in retirement verification.
Exercise complete synthetic comparison and raw-audit paths before fitting.

## Measurements and outcome rules

Preserve all five ordinary rosters, spatial-read controls and child-offset
diagnostics. Every new endpoint includes Sudoku, graph search, table and raster
maze planning, ConceptARC, language, functional code and retention.

Original Qwen contributes 1,642 reused ordinary outcomes under identical
contracts. Its 448 newer operation responses all reached cap 32 without EOS.
The new forced-state contract requires 1,536 fresh original-Qwen windows.
Capture the same 1,536 windows for G causal, Y native, AVG native and CTX native.
Causal inputs include gold within-window history. Native inputs include gold
earlier complete blocks. Retain all five profiles' raw BF16 predictive vectors.

The primary contrast is CTX minus AVG on 128 complete freely generated sequence
pairs. Require at least twelve net gains and a positive paired 95% lower bound.
A practical benefit also requires CTX at least 104/128, twelve net gains over Y
with a positive lower bound, and at least 120/128 admissions in each bank for
both fits. Report the mirrored AVG comparison.

Require CTX at least 24 independent, 29 doubled and 49 sorting pairs, with
positive independent gains in three of four lengths against Y. Require eight
fewer unequal late-pair failures, five fewer collapses, at most two extra equal
failures and at most five extra earlier-slot errors against Y. Sorting needs
seven fewer late digit errors with at most four extra earlier errors. CTX must
also reduce unequal failures against AVG with a positive paired lower bound.

Define K as the sum of student/teacher context-residual inner products divided
by teacher residual energy. Use training-only statistics and prototypes, FP32
transformed rows and CPU FP64 reductions. The principal cohort contains the
256 supported post-first independent-movement pairs at slots seven and eight.
Require `K(CTX) − K(AVG) ≥ 0.05` with a positive family-resampled lower bound
and `K(CTX) > K(Y)`. Reconstruct K independently from the retained raw vectors.

Use 5,000 stratified whole-family resamples at seed 20270101, complete-output
and EOS requirements, exact discordant sign probabilities and leave-one-family
effects. Preserve inherited tests and their original-seed observations.
Secondary intervals are descriptive and multiplicity unadjusted.

Retain all inherited language, late-replay and structured protection floors.
Preserve distant J8 at least 56/64, full optimal pairs at least 50/64, near
optimal pairs at least 48/64 and timely near EOS at least 112/128. Directed
conversion requires at least 12/32 complete pairs and 60/64 admissions, with
the original ordering, depth, donor and legacy-graph requirements. Combined
recipe adoption additionally requires structured protection and multi-suite
advancement. Within-eight and low-suite work precede fresh eight/sixteen
training under the [scaling plan](../block_size_scaling_plan_2026-12-11.md).

## Resource and recovery contract

Use one GPU owner and an independent lifetime-bound guardian. Keep 56 GiB CUDA,
40 GiB cgroup memory and zero worker swap. Warn below 16 GiB host available
memory, stop the bound worker after two one-second samples below 12 GiB or
immediately below 8 GiB. Cold admission requires 64 GiB available host memory
and 40 GiB actual free host and CUDA memory. Closed-file advice requires byte
and owner verification. Validate the actual code-scoring sandbox in its worker.

The proposed registry contains 55 stages, at most two attempts per stage,
112 total worker attempts, eight service starts and 96 model loads. Each fit
allows at most 1,536 executed updates including 256 replayed updates. Fresh
evaluation comprises 40,360 passes under ceilings of 381,590 traversals,
116,007,002 source positions, 1,171,248 answer positions and 880,816 canvas
positions. Actual unchanged-kernel reservations total 115,422,298 source
positions. Finite per-job, per-role and aggregate I/O, geometry, head, gradient,
vector, solver, bootstrap and storage counters must compile before admission.

Alignment accounting reserves four billion guarded visits per job and thirty
billion in aggregate. CPU normalization and reconstruction have separately
bounded scopes covering preparation, development, comparison, formal audits
and failures. Additional head and normalization backward work is registered.
Full workflows retain four-hour durable-progress inactivity checks and elapsed
observations. CPU qualification and audit work retains finite wall limits.

Qualify a 3.30 GB hot-state wire maximum, including interrupted writes and file
overhead. The proposed physical policy retains one failed hot and one failed
export, 0.85 GB per completed export, a 1.65 GB vector allowance, metadata,
temporary files and outside growth. It gives a 16.92 GB checkpoint peak,
17.15 GB growth ceiling, 15 GB runtime free-space floor and 32.15 GB initial
admission. Actual serializer, failure-layout and post-qualification free-space
measurements are required. A diagnosed resource repair needs a prospective,
measured policy and preserves charged work and immutable scientific inputs.

## Decisions following the result

- A contextual gain with improved K, language and spatial protection supports
  further testing of the execution component. Persistently weak puzzles direct
  the next Block8 study toward verified constraint, shape and counterfactual
  supervision.
- Comparable gains from both fits prioritize the simpler token prototypes and
  a fresh matched control. An AVG advantage motivates checking the accessibility
  and noise of the contextual target.
- Improved alignment with flat free-generation accuracy motivates a readout or
  prompt-binding intervention. Exposed-only acquisition motivates broader
  independent training families. Flat acquisition first requires loss-delivery
  and gradient-conflict diagnosis.
- R-only gains motivate a history and error-amplification study. Wide intervals
  leave the effect unresolved. Publication comparisons require independently
  fine-tuned causal Qwen, a matched retrained hierarchy ablation, multiple seeds
  and independent confirmation families.

## Provenance and recipe status

The final independent proposal has SHA-256
`6586c6b0a2a0e6a4efab09051143f9c770c7e1229d0135440924119feba70bec`.
Its verification receipt is
`754248ea4f87c022e72bf36bb55ae0e4216888e364c51ddd029badc91c7bed76`.
The completed-results review receipt is
`a66547bdb9b881bceb4d1ef13323ae99fb3814c4ec4aa93926a8a86bebff5a08`.
Lead successor acceptance is
`5c71896d129a482433cfc1df430edab855b2ba92cdd269079c778c6d35d62637`.

This is a warm-start training candidate. The [recipe ledger](../training_recipe_ledger.md)
tracks measured components and the remaining fresh-base recipe work.

## Operational qualification on 2027-01-02

The implementation passed 1,712 full-suite tests with 74 skips and three
existing fork warnings, all 525 dedicated checks and Ruff. Package identity is
`5cd2850d9ceb91d46c2d25d25e3eb09b2adcac89689985d7db1a551bddfde832`.
The experiment retains its frozen accepted decision alongside the qualified
implementation and subsequent operational receipts.

Verified lossless archives retain every completed and failed software fixture.
After retention, the filesystem had 29,417,488,384 free bytes. The prospective
physical policy reserves 12,000,000,000 runtime free bytes and requires
29,150,000,000 bytes for initial admission. It funds the complete
17,150,000,000-byte growth envelope and its declared failure footprints.
Selected hot-state and conditional-export reservations are 3.30 GB and 0.85 GB.
The measured policy records this resource adjustment and the frozen scientific
inputs. Teacher quality, numerical parity and full-size continuation gates
precede the fixed fitting runs.

## Calibration recovery on 2027-01-02

Frozen G correctly predicts all 33,011 supported training rows. The independent
cold replay and same-length suffix witnesses pass. Candidate held-out benefits
remain pending. Calibration stopped on a stale backward-phase marker entering
placement-only inference, before an optimizer update.

The repair passed 1,737 full-suite tests, 77 skips, 553 dedicated checks and
Ruff. Its package identity is
`9e28f7a722345bac2f42b10bd700cbb00ef55b2838966713922b6cef1fbcbf54`.
The original numerical executor remains the qualified `5cd2850d` package.
A declared calibration-only adapter loads the corrected placement helper from
the additional qualified source. The retry preserves the immutable plan,
teacher cache, original failure and cumulative work. An additional
instrumentation audit accompanies the original raw-outcome audit. Subsequent
stages use the original numerical executor.
