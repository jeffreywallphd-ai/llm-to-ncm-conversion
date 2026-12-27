# Experimental Decision Record 0011 — Earlier separation of the final Block8 pair

Accepted for implementation on 2026-12-26. Completed and independently reviewed on 2026-12-27. Software validation, numerical
calibration, storage admission and both full-size continuation proofs precede
either fit. The active scale remains physical8/commit8.

## Evidence and question

EDR-0010 completed two matched 768-update continuations. D and S solved
71/128 and 78/128 whole sequence families, compared with P 17/128 and
original Qwen causal 76/128. Their causal modes solved 124/128 and
123/128. S missed the primary, late-slot and source-use gates. The four
solver suites and genuine maze choices retain substantial gaps.

The separate Astra 6.3 xhigh planner verified the actual interval geometry.
Slots seven and eight share the final [6,8) cell through update 29.
They first acquire distinct original-backbone positions in block 24.
Every other initial pair splits at an earlier intermediate resolution.
Exploratory replay recounts on later independent movement canvases found
26 D and 25 S equal predictions on 198 unequal final action pairs.
The other adjacent pairs showed substantially fewer collapses. Sorting
showed a separate error pattern, with zero collapsed predictions on
242 unequal final digit pairs. These observations motivate a prospective
architectural test and retain their development status.

Test whether earlier distinct rotary positions for the persistently
shared pair reduce these errors and improve complete native sequences.
The control also measures continuation with the shared practice package
and the original trainable parameter set.

## Accepted intervention

Train tied control T and early-separation candidate E independently from
P step 1,500. Both use four original queries and the first eight original
blocks unchanged. Immediately after block 8, duplicate the last hidden
state through a differentiable gather. Keep the compact state unchanged.

In blocks 9–23, T uses relative rotary positions (6,6) for the final two
children and E uses (6,7). Each arm adds the same negative log-two key
bias on both child columns for every answer query. Prompt causality,
padding and all other rotary positions retain their existing definitions.
Both consume the same physical tensor shapes and attention work.

Updates 1–29 use the FP32 mean of the children as the final coarse hidden
row. Apply the original interval-overlap resize and the original compact
update. Add the actual final bridge to each carried child in the existing
dtype. Preserve their individual hidden states. At update 30 use the
existing eight rows and the original compact 7-to-8 resize. Updates 30–32,
blocks 24–36, final normalization and the output head retain their
existing definitions. All 16 cumulative-code targets remain active.

Both arms use 232 answer-row layer inputs and 184 compact update cells
per canvas. P uses 217 answer-row layer inputs. Both new arms retain all
36 original blocks, 32 hierarchy refinements and a single backbone
traversal. The implementation adds zero trainable parameters. Each fit
selects the original 251 tensors, totaling 814,839,840 parameters.

The inherited 2,199 rows, 768 ordered eight-view batches, tokenization,
labels, 42,940 valid positions, 1,728 EOS anchors and frozen target bytes
retain their original identities. No teacher or codec calls are required.
Use fresh tiled AdamW state, the existing two learning-rate groups,
2e-6 and 2e-5 peaks, 20 warmup updates, cosine decay to 0.1, clip 1,
native CE, 0.1 codec loss and 0.1 causal anchoring. Each arm completes
exactly 768 updates. Both full-size proofs precede either fit.

## Identification and decisions

T is the original computation in exact arithmetic. Independent FP64
attention, resize, refinement and gradient tests must verify the null.
Actual BF16 calibration measures supported greedy agreement, native CE,
gradient cosine and group norm ratios against P before optimization.
The separate proposal fixes the calibration thresholds. Numerical drift
remains part of interpreting the trained control.

The primary contrast is E minus T on 32 complete independent-movement
families. Require at least eight net gains, E at least 20/32, a positive
nominal paired lower bound, gains at three of four lengths and the
registered admission and length protections. Localization requires at
least twelve fewer wrong unequal final pairs and eight fewer collapses.
The proposal specifies unchanged-action and earlier-position controls.

Five diagnostics cover every held-out sequence canvas. They measure
intact execution, exact sham, a pre-update-30 child swap, a same-weight
rotary crossover and the original folded geometry. They retain the full
vocabulary projection and prompt-only forward API. Reference labels enter
scoring after sealed predictions. The proposal defines the signed margin,
nulls, numerical drift bounds and training-versus-deployment decisions.

All four suites, language, code, retention, genuine maze decisions,
complete constraints and original Qwen remain in the outcome matrix.
Collect 7,164 fresh T/E outcome passes and 15,360 diagnostic canvases.
Carry 11,940 identical P/D/S/Qwen contracts as explicit reuses, including
all 1,194 original-Qwen outcomes. Whole-family uncertainty uses seed
20261227. Protection, breadth, cross-task, operation and solver results
remain separate from the primary copying contrast. The next decision
must weigh all these outcomes and the accumulated experimental record.

## Resources and implementation qualification

Preserve the 56 GiB CUDA ceiling, 36/40 GiB cgroup high/max, zero worker
swap, 16/12/8 GiB host thresholds, one scientific GPU owner and its
lifetime-bound guardian. Progressing guarded phases use four-hour
inactivity checks. CPU phases retain finite wall limits. Keep the
proposal's finite work, storage, model-load, retry and validation ceilings.
The whole worker envelope is 34 GB incremental with a 30 GB free reserve.
Qualify closed R5 S shard sharing and archive only closed software scratch
before admitting that envelope. Preserve failed runs and all source bytes.

One operational budget clarification covers clean cache advice. The
proposal allows forty model loads and twelve advice passes. Admission may
need a pass at each cold load on this shared-memory host. Permit at most
one pass per actual cold-load lease, with forty total as the upper bound.
Each pass retains the proposal's 2,048-file, 64-GiB advised-range,
64-MiB metadata-read, 8-MiB write and 300-second limits. Aggregate advice
ranges are 2.5 TiB, metadata reads 2.5 GiB, writes 320 MiB, file entries
81,920 and wall 12,000 seconds, all inside the unchanged whole-workflow
CPU and retention ceilings. Advice uses read-only descriptors on closed
allowlisted payloads and measured free-memory checks. It supplies zero
credit for model work or storage savings.

Implementation must preserve legacy checkpoint behavior and bind geometry
independently of weight hashes in exports, profiles, inference and resume.
Test actual layer and compact shapes, attention masks, rotary IDs, all
32 updates and 16 targets, labels, padding, EOS, gradients, frozen targets,
sharded interruption/recovery, diagnostic cleanup and corrupted metadata.
Full pytest, Ruff and actual tiny-Qwen checks precede source sealing and
model gates. Every executable phase receives finite enclosing budgets.

## Bound inputs and follow-through

The accepted independent proposal SHA-256 is
`6ea40e3af0b2dbf683031c8612836968532ff025d4123ead1a4b41fca9ca4caa`.
Its verified receipt SHA-256 is
`4b4c2cc7ee963911b3e6d4d96dacd5a81d00c3dbe170e77a19d7d6c0fe98a517`.
The predecessor raw audit SHA-256 is
`580142d836e79e7d5965e3c0a915e3e5197508791af815a08b9cc80aa7d0241f`.
The separate AI results-review SHA-256 is
`0e61e2b3047a20f9bfb3a2e28a1a19e4967922dd1d9de4dd3859c755d171281d`.

After the complete matrix and independent raw audit, dispatch a separate
Astra 6.3 xhigh results evaluator followed by a separate successor planner.
Update the consolidated results, per-scale recipe, contributions and
transition evidence. Fresh8 and fresh16 remain subject to their own
pinned-base training, geometry, feasibility and quality evidence.
[Predecessor results](../block8_prefix_scan_results_2026-12-26.md).


## Implementation qualification observations

The final-source focused checks passed 111 cases, including 26 geometry and
workflow cases and 85 legacy-resume compatibility cases. They cover actual tiny-Qwen
geometry, full-trainable and selected gradients, all answer lengths, EOS,
normal export/backend loading, selected sharded continuation, corruption,
intervention cleanup and resource bookkeeping. All 2,199 inherited target
contracts, actual tensor lengths, FP32 values and frozen owners verified.

Qwen's supplied RMS normalization explicitly accumulates in FP32 under a
double-precision model. The independent algebraic gradient fixture uses an
explicit FP64 RMS formula. It passes the original 1e-9 absolute plus 1e-8
relative tolerances on one-token and padded prompts through every original
parameter and all compact losses. Deployment retains the supplied Qwen
normalization and the prospective full-size BF16 calibration thresholds.

The full-size qualification is instrumented to record actual masks, rotary tensors and every
physical/coarse/compact refinement shape. Two preliminary full-suite starts were closed while finalizing that
instrumentation and the legacy resume registration. Their elapsed time,
I/O, test reservations and failed receipts remain charged. The software
start allowance is three, within the existing 21,600-second, 256-GiB read,
48-GiB write, 5,000-test, one-million-file and 8-GiB scratch ceilings. The
experimental data and decision thresholds retain their accepted values.
Final-source full validation passed 1,268 tests with 21 optional skips and three existing warnings. All 44 dedicated actual tensor checks and Ruff passed.

Closed S storage preparation verified both complete exports and independently
compared matching payload bytes. Atomic sharing of 289 identical frozen
shards recovered about 14.5 GB. Export bytes and manifests retain their
original identities. Initial whole-run storage admission follows closed
software-scratch archival and final validation.


## Full-size qualification completed on 2026-12-27

Zero-update BF16 calibration passed. Both training and inference matched
93 of 95 supported P predictions, with 0.00480164 nat pooled native-CE
difference. Backbone and hierarchy pre-clip gradient cosines were
0.998343 and 0.998096. Their norm ratios were 0.980066 and 0.971343.
Peak CUDA allocation was 21,693,159,936 bytes, with 22,120,759,296 bytes
reserved. Actual traces witness all 36 original layers, rotary tensors,
attention masks, 32 refinement states and 16 cumulative-code losses.
Exact sham parity and tied-child exchange parity passed.

Both full-size sharded continuation proofs passed before either fit.
Restoration reproduced steps two and three exactly, including selected
optimizer state, RNG and forward/backward traces. Each selected 251
optimizer tensors and exercised mixed and stress batches. Peak CUDA
allocation was 27,966,607,872 bytes and reservation stayed below
28,441,575,424 bytes. Successful temporary proof state was retired under
the registered storage policy. Failed software records remain available.

Both arms completed their fixed 768-update fits under the independent
memory guardian. Each started from the same original P checkpoint with
fresh optimizer/RNG initialization. Both verified full exports remain
available. The tied arm completed 3,582 ordinary evaluation records.
Complete quality measurements and separate results review remain pending.
The measured BF16 control drift retains the registered folded-geometry
qualification requirement after fitting.

## Closed-export cache recovery on 2026-12-27

The first E evaluation attempt stopped before scoring any cases because
actual physical/CUDA-free memory remained below the 40-GiB admission
floor after exact asset validation. Host available memory exceeded
100 GiB. Read-only advice on the existing P/D/S/T allowlist left
41,659,179,008 bytes physically free. The new E export held duplicate
frozen-file pages outside that allowlist.

The recovery applies the already qualified closed-export sharing procedure
to E and its pinned P owner. Both complete exports were hashed, and each
matching shard was independently byte-compared before atomic sharing.
All 289 shared shards retain their original payload identities. This
recovered about 14.5 GB of storage. Initial training admission had already
used the full unshared E footprint. The additional recovery retains the
original model, targets, decoding, scientific source and immutable plan.

A bounded CPU probe repeated exact loader asset validation, applied
read-only advice through the P owner and stopped before model construction.
It constructed zero models and performed zero model calls. The resumed
scientific load measured 55,502,512,128 bytes physical/CUDA-free and
passed the original 40-GiB floor. The 56-GiB CUDA ceiling, 36/40-GiB
cgroup envelope, zero worker swap, host thresholds and four-hour
inactivity checks continue to bind. The zero-case failed attempt and
its model-load lease remain charged. All 17 prior successful stage
publications and the tied arm's records are preserved. Progress readers
reconcile those verified publications with the resumed controller suffix.

The recovery-proof SHA-256 is
`af5383aa040d92e99aa73a1f41b48a4e3d54d646f21a3dc4cdd30e8893ea7caf`.

## Independent audit qualification prepared

Preparatory source inspection found a primary-interval implementation
deviation. The accepted proposal resamples the 32 independent movement
families within movement length. The frozen producer also stratifies by
task and edit. Preserve its immutable report and compute the registered
within-length interval and dependent capability/component decisions in
the independent audit qualification. Both intervals and decisions must
be exposed to the separate Astra results reviewer and successor planner.
The point estimates and registered decision thresholds retain their
definitions.

The CPU auditor accepts a resumed controller suffix only after verifying
all 24 owned successful stage publications and a closed successful
guardian. Eight closure fixtures cover the resumed suffix, missing or
duplicate owners, missing publications and live/running-state rejection.
The unchanged diagnostic analysis reuses its complete 15,360-packet
software fixture qualification. This supplies software evidence. The
complete scientific raw audit remains pending.


## Final assessment on 2026-12-27

Both fixed 768-update fits, all 7,164 fresh ordinary records and all
15,360 diagnostic canvases completed. The independent raw audit and
separate Astra 6.3 xhigh results review passed. Both native fits solve
10/32 independent and 70/128 pooled sequence families. The E−T primary
has two gains, two losses and a nominal interval of −4 to +4 families.
The registered primary and component criteria fail.

E uses the ordered hidden difference under exchange and crossover.
Its same-weight tied/folded failure difference is four against three
allowed. Localization, breadth, cross-task improvement and solver
protections fail. Language, code and substantial shared continuation
criteria pass. The six-event frozen T crossover reduction triggers the
registered precaution against the two-event trained localization gain.

The original report's task/slot coverage was completed with a post-audit
recount of all sealed packets. Its tables reconcile with every audited
condition aggregate, and the independent reviewer checked all 413 paired
entries. The first CPU audit's preparatory predecessor-driver mismatch
resolved through an authoritative-driver binding with nineteen identical
reachable helper definitions. All failed receipts remain preserved.

The review recommends retaining the practice package provisionally and
continuing at physical8/commit8. A separate Astra 6.3 xhigh successor
planner is selecting the next high-information experiment.
[Complete results](../block8_early_separation_results_2026-12-27.md).
