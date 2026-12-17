# Hierarchical Block8 commitment diagnostic

Status: completed2026-12-09; all3,072 outcomes, four mode audits,3,172 artifact
references,16 paired contrasts and closed carried budgets pass verification.
See the [completed results](block8_commitment_diagnostic_results_2026-12-09.md)
and [selected next pilot](block8_coverage_scaling_pilot.md). The preparation and
launch history below preserves what was known at those earlier points.

Selected after the completed three-pair coverage study on2026-12-08.
Real preparation completed at `runs/block8_commitment_diagnostic/20261208-four-mode-r1/preparation`:
768 conversations/512 groups, with224 authored functions passing1,792 isolated
tests and no model calls. Focused data, preparation/recovery, inference geometry
and legacy-resume software tests pass. The four-mode executor and statistical
analysis are implemented and sealed at sourceecebcdaa;11 focused executor/analysis
tests pass. Full regression passed882 tests/three optional CUDA skips and Ruff.
The real GPU-visible successor stopped at its first strict BF16 raw-logit parity
gate, before full answers. [Failure and next numerical controls](block8_gpu_preflight_2026-12-08.md).
No model work or download is started by this document. The ongoing experimental
authorization covers implementing, testing, launching and debugging this study.

## FP32 successor launch history

The separate [numerical calibration](block8_cache_numerical_calibration.md)
completed24 comparisons/71 actual calls. On the selected three prefixes, all
six FP32 native/causal comparisons pass; native BF16 comparisons fail the
original raw tolerance without changing argmax. Keep the failed BF16 study and
the full96-comparison gate. These measurements do not explain the quality errors.

The new plan is
`runs/block8_commitment_diagnostic/20261208-four-mode-fp32-r3/plan.json`, source
`7dece283`. It applies FP32 math SDPA with TF32 disabled equally to all four
modes, verifies BF16 source parameters before conversion, and binds separate
execution fingerprints across reloads and recovered cases. Source/data/scoring/
hierarchy remain fixed; only explicit parameter/CUDA memory admission changes
to40/48GB. One failed model attempt, three forwards,211 source positions,
16 answer/canvas positions, elapsed observations and all write/read charges are
carried into the active ledgers. The running FP32 process occupies the second
and final model attempt of this phase. Preserve/investigate a terminal failure;
do not blindly relaunch the same contract. Observation expiry does not authorize
a restart. The failed log prefix and all failed artifacts are retained.

Both original-mode and FP32 interrupted-recovery tests pass with the isolated
code harness, alongside42 other focused checks and Ruff. The first restricted
test invocation could not create a Bubblewrap namespace; its failures/log are
preserved and the two affected tests pass with namespace access. Full repository
regression passed897 tests/three skips/three existing fork warnings in4,194.03s;
Ruff passes on the unchanged source. Actual GPU execution launched after source,
carry, disk and memory admission. All96 native/adapted/original comparisons now
pass before complete answers, with zero argmax changes or outside-tolerance
logits. Maximum raw errors are0.0000601/0.0000381/0.0000839 respectively. The
first committed original-AR answer passes independent case-contract/EOS checks;
the full3,072-outcome evaluation is running. No completed quality comparison or
optimizer update is claimed.

The actual adapted source fingerprint is `ef098441…`; its FP32 execution
fingerprint is `ae52efc8…`, with33,002,401,920 parameter bytes. The distinct dtype
fingerprints are recorded in `model-identities/adapted.json`; the source was
verified before casting. An initial metadata-only admission check counted its
own CUDA context as an external job; preserve its rejection and the corrected
exact-self-PID filter. It consumed no model attempt or backbone call.

`validation/gpu-visible-plan-and-budget-carry.json` verifies the CUDA-visible
contract and exact carry. `validation/scoped-source-transition.json` verifies
that only the numerical-policy module, two diagnostic integration modules and
legacy compatibility registration differ from the prior sealed executor.
`validation/all96-fp32-parity-audit.json` links all96 actual comparisons and both
source/execution model identities, checks geometry/tolerances and accounts for
272 actual preflight traversals plus the three carried failed BF16 traversals.

## Evidence and question

Expanded coverage repeatedly helps, but all three expanded endpoints gain26/256
long development cases when commitment changes8→1. Native8 sorting remains weak.
On the reused frozen test, all three expanded models share29 sorting failures
and two clamp failures. The last seed also produces numeral errors at commit1
and five explicit compact-JSON format failures. The causal backbone's capability,
within-block prediction and generated-prefix effects therefore need separate
measurement before another training intervention.

Use the reference20261206 expanded1,000-update export by fixed rule, independent
of which added seed obtained a larger development score:

```text
runs/block8_coverage/20261205-long-data-r2/attempts/expanded/20261206T010551Z-4940b6f7/exports/step-000001000/manifest.json
sha256: 533ecf4cd3481a097319794cd6e73779fa569c9004cdfcbc524ddf834e8c26f8
```

Freeze weights, tokenizer, source, dataset, suppression/EOS policy, scorer and
resolved configuration before any model execution. All model parameters are
frozen; no optimizer, codec training or target-cache regeneration is required.

## Four matched generation modes

1. Native physical8/commit8, with all32 hierarchy updates.
2. Native physical8/commit1, also with all32 updates and seven discarded slots
   per full proposal. Record its additional proposal work.
3. Ordinary causal AR generation using the same adapted backbone weights and
   tokenizer from that export.
4. Original pinned Qwen3-8B causal AR, using the same supplied prompt token IDs.

The two AR paths are explicit controls; neither repairs, verifies or selects a
native answer. The original AR control is needed to interpret a weak adapted
causal path on fresh inputs. Load the original control after releasing the
adapted model, keeping one full model resident. Use greedy generation, a128-token
cap, identical special-token suppression and genuine-EOS handling throughout.
All modes use the same cases and isolated strict scorer. Track model calls,
source/answer/canvas positions and elapsed observations. Different computation
and information flow preclude an isolated quality-matched speed claim.

## 768 conversations, 512 logical groups and fixed cohorts

| Cohort | Cases | Purpose |
| --- | ---: | --- |
| Held-in expanded long examples | 128 | Complete-answer training fit; derive exactly the128 long IDs in the reference expanded draw bank. |
| Fresh long, existing templates | 256 |32 unique new logical problems per long-task family. |
| Fresh long, new prompt templates | 256 | Paired alternative wording of those same256 problems. |
| Fresh short tasks | 128 | Eight new problems per existing short family; content/format preservation. |

Use data seed20261209, separate from previous training-order seeds. Freeze the
new templates before generation. Pair wording on the same problems to separate
template effects from changes in problem values. There are512 distinct logical
groups:128 held-in,256 fresh long and128 fresh short. The two fresh-long variants
remain in the same logical diagnostic split/group; they are not512 independent
fresh problems. Keep long-task sizes/answer contracts aligned
with the current study; this diagnostic does not establish length generalization.
Whole logical conversation groups remain together. Fresh cohorts must exclude
known training/evaluation semantic identities across the available project
inventories, not just duplicate strings in the current corpus. Freshness is
relative to the frozen project algorithmic inventory; original pretraining
overlap remains unknown. Preserve the held-in cohort's explicit training role.
Reject duplicate parameter/semantic problems except the declared within-group
wording pairs. Freeze the inventory references and exclusion
audit; fail visibly if required inventories or sufficient distinct cases are
unavailable. Bound authoring at4,096 candidates per family/cohort cell.

Validate all gold answers, token lengths, true EOS and authored function tests
before model work. Keep reference tokens, true lengths/masks, teacher states and
target codes outside the native prompt-only forward API. Native correct-prefix
probes receive only the prompt and earlier gold tokens; future labels are used
by the external scorer. Generated Python is executed only in the existing pinned
isolated harness, with its process/memory/time limits retained.

## Diagnostic measurements

For each native proposal, preserve physical geometry and all32 updates. Measure
token NLL/accuracy by slots1–8 under correct prefixes at all canonical reference
block offsets. Also record generated-prefix behavior, the first token/block
deviation and complete-answer outcomes. NLL against a reference after the
generated history diverges is a mismatch probe, not semantic correctness.
Ordinary causal scoring sees earlier gold tokens within a block; state that
information advantage when comparing teacher-forced scores. Free-running AR
generation receives no reference answer.

Use32 fixed matching prefixes from16 balanced long cases to compare cached
native against uncached native, and incremental causal cache against rebuild.
Reuse the existing BF16 diagnostic tolerances: absolute0.08, relative0.02.
Preserve raw maximum/RMS errors, outside-tolerance fractions and argmax changes.
Geometry/nonfinite errors, outside-tolerance logits or argmax disagreement stop
interpretation and require investigation; do not remove inconvenient cases.
Software tests separately require tight float32 parity and correct causal label
alignment. Freeze the actual parity contract in the resolved plan before launch.

Primary contrast: native8 versus adapted causal AR on fresh existing-template
long cases. Prespecify native8 versus native1 and adapted versus original causal
AR, reporting all four cohorts. Use three contrasts×four cohorts, plus four
within-model paired wording contrasts, with5,000 family-stratified logical-group
bootstrap replicates each. Treat secondary
case intervals as descriptive; no automatic winner or seed-population interval.
Reference-position statistics use true masks/lengths and conversation-aware
denominators; tokens are not independent conversation samples.

Keep strict complete-answer correctness with genuine EOS as primary. Separately
report functional code pass, syntax, required format, exact numerals, JSON-value
equality and sorting multiset/order errors. Correct JSON values with forbidden
spaces still fail the strict instruction. No posthoc relaxation of outcomes.

## Finite execution and validation

Data preparation permits at most two attempts,200,000 work units/attempt and
400,000 aggregate,1M/2M source positions,64/128MiB retained dataset artifacts and
256/512MiB logical writes. Model calls during preparation are zero. At most24
parameter-generation cells×4,096 candidates are examined per attempt; paired
wording reuses selected parameters and held-in rows are loaded. Bound inventory
inputs at64 manifests,16MiB each and1GiB total per attempt (2GiB aggregate).
Preserve failed authoring/validation artifacts.

Model execution permits at most two attempts with the following bounds:

| Resource | Per attempt | Aggregate phase |
| --- | ---: | ---: |
| Work units, including forwards/scoring/bootstrap | 600,000 | 1,200,000 |
| Actual backbone calls | 500,000 | 1,000,000 |
| Source positions | 340M | 680M |
| Answer positions | 1M | 2M |
| Physical canvas positions | 1M | 2M |
| Retained new artifacts | 2GB | 4GB |
| Logical writes | 4GB | 8GB |
| Existing asset bytes read | 128GiB | 256GiB |

There are3,072 complete generation results, plus bounded gold-prefix/parity
probes and80,000 bootstrap units. Existing model assets remain referenced,
not copied into the new-artifact allowance. Logs are capped16MiB/attempt and
32MiB aggregate. Recheck actual inference memory and disk admission, counting
unified host/device memory once. Four-hour durable-inactivity checks remain
enabled with elapsed observations and no absolute training-hour cutoff.

Use immutable per-case result contracts binding source, weights, data, mode and
settings. Resume only the same contract; preserve failed attempts and charges.
Bug fixes require an explicit successor contract and retain aggregate limits;
never mix cached outcomes from incompatible implementations. Progress is based
on durable case/stage completion, with concise cohort/mode updates and failures.

Implement shared code in `src/ncm_lab`; CLI workflows compose it. Test actual
tensor lengths, EOS/true masks, all32 native updates, attention/position/cache
geometry, causal next-token alignment, complete frozen weights/targets, safe
scoring, grouping/exclusion, source/plan tampering, finite caps and interrupted
per-case recovery. Use software fixtures only for implementation evidence.
Run `python -m pytest` and `ruff check .` after implementation, then a bounded
real parity preflight and the full frozen study under one sealed execution plan.
No model download, training or inference sweep occurs during planning/install.

## Decisions after measured results

| Observation | Next direction |
| --- | --- |
| Adapted causal AR strong, native gold-prefix later slots weak | Target within-block prediction/supervision while preserving the hierarchy. |
| Native gold-prefix strong, free-running errors compound | Test generated-prefix robustness with a controlled recipe; prior harmful KL/on-policy results remain relevant. |
| Held-in succeeds, fresh/new-template cases fail across native modes | Expand unique data/templates before simply adding updates. |
| Adapted causal AR deteriorates relative to original AR | Test causal-preservation/data-mixture training with explicit controls. |
| Parity/geometry fails | Repair software, preserve failures, and rerun within the declared phase limits. |

These are conditional paths, not a selected new loss or architectural change.
The clean-prefix/hidden-future/active-block alignment emphasized by
[Blockwise SFT](https://arxiv.org/abs/2508.19529) is already part of the current
workflow; that paper does not establish a remedy for this model's residual
coordination errors. The present diagnostic identifies which intervention needs
a subsequent matched-budget training experiment.

## Preparation evidence — 2026-12-08

Frozen inventories comprise nine manifests and1,952 conservative logical problem
keys. The held-in roster is exactly the128 unique long IDs in the reference
expanded draw bank. Fresh canonical/alternative wording remains paired within
256 logical groups;128 fresh short groups complete the512-group dataset. Actual
prompts have at most130 tokens and references at most96 including genuine EOS,
within512/128 limits. The768 conversations contain56,400 prompt positions and
35,116 reference positions. These are dataset counts, not model training exposure.

The first preparation attempt completed with2,691 work units,112,800 source and
70,232 answer positions charged; conservative inventory reads21,305,486 bytes
and logical writes5,326,940 bytes remain within the separate preparation caps.
All224 distinct gold-code groups pass eight isolated tests each; the paired
wording variants share those exact functions/tests. No model was allocated.

The source was0087ffa2. Data-contract tests passed24 cases; preparation/recovery
plus then-current resume tests passed19; subsequent data/cache/position/alignment
and expanded resume checks passed53. These focused runs overlap. A test initially assumed the causal scorer returned a single object;
it was corrected to validate its actual eight-plus-three position blocks. No
inference equation or outcome was changed. Repository Ruff passes. The preliminary
0087ffa2 full suite was superseded when the final executor became ready; its
partial log is preserved and no full pass is claimed. Full pytest now runs
against the final combined sourceecebcdaa before model execution.

`validation/prepared-data-audit-v2.json` links exact preparation/QA/corpus/receipt
hashes and independently checks counts, held-in IDs, group pairing, exclusions,
lengths/EOS and isolated QA records. Its conservative39,874,970-byte audit-read
upper bound corrects the preserved first audit's omission of separate hashing
reads, remaining below64MiB. This is data/software evidence only. The model
executor uses its separately sealed final source snapshot and these immutable
prepared data; no new loss or hierarchy change is selected.

## Executor and launch — 2026-12-08

The final plan is
`runs/block8_commitment_diagnostic/20261208-four-mode-r1/plan.json`, with142 sealed
source/notice files at implementationecebcdaa. Planning allocated no model.
`commitment_study.py` composes shared data preparation, inference measurements,
strict scoring and family-stratified paired statistics. There is one supervised
job and at most two attempts overall, retaining aggregate work/read/write/storage
charges through interruption. All96 cache/position checks must pass before any
complete study rollout. Adapted and original models are loaded sequentially,
with one model resident; no optimizer or codec/target-cache regeneration occurs.

Per-case contracts bind plan/source, weights, data, mode and numerical settings.
The plan records Python/Torch/Transformers versions, CUDA build, Torch build hash
and active attention/TF32/determinism flags; changed library contracts fail closed.
Cached outputs are reused only with matching hashes/contracts. Numerical or
geometry parity failures remain preserved and stop interpretation. Actual first
decoder-layer hooks charge backbone traversals before executing them. Model and
tokenizer asset reservations cover verification/loading, while referenced assets
are not copied into the new-artifact storage allowance. Operational system/scorer
reads are separately bounded by fixed case counts and the existing isolated harness.

Eleven focused tests passed on the exact final source, including all four modes,
96 tiny-tensor parity checks, a failure before case publication, restart with
unchanged committed cases, retention of the failed call charge, one-model residency,
frozen-source CLI dispatch, library/plan tamper guards, exact counters, nonzero
uncertainty for constant paired differences and per-invocation log caps. An earlier
fault-injection test matched the parity directory instead of the case directory;
the test was corrected and rerun. These are CPU software fixtures, not evidence
of real model quality or Spark numerical parity. Repository Ruff passes; the
complete885-test suite subsequently passed882 tests/three optional CUDA skips.
Actual GPU execution then failed the strict numerical gate described below.

The CLI is `scripts/run_block8_commitment_diagnostic.py --output ROOT --execute`;
plan and execute with the intended CUDA-visible runtime. The current failed
contract must not be resumed unchanged. A validated numerical successor and its
exact command will follow the calibration, while both failed/unused plans remain.
The CLI dispatches to the sealed executor if the checkout later changes.
Progress reports phase, mode, cohort and completed case counts. Watch the durable
case/stage output with `tail -F` on that experiment's `diagnostic.log`; the JSON
snapshot is `progress-diagnostic.json`. Completed analysis and Markdown report
references appear in `results-diagnostic.json` after successful completion.
No complete-answer inference result exists yet.

## Actual execution status — 2026-12-08

The full suite completed with882 passed, three skipped CUDA tests and three
existing multiprocessing-fork warnings. Sourceecebcdaa and Ruff pass. The first
CPU-hidden plan was rejected before model admission because Torch's configuration
report includes GPU-only diagnostic lines. Its unused immutable metadata remains
under `20261208-four-mode-r1`; the CUDA-visible successor is `20261208-four-mode-r2`.
Its data/source/weights/modes/scoring/caps are unchanged, with prior planning
attempts/write charges and retained artifacts carried explicitly.

The real successor loaded the expected16.5GB frozen model, then stopped on the
first native cached/full BF16 comparison: maximum error0.3125,2.56358% outside
tolerance, zero argmax disagreements across8 slots. Positions/masks/cache lengths,
finite values,36 layers and32 updates passed. Three model calls and one attempt
were consumed; zero full-answer outcomes exist. The original tolerances and failed
case remain intact. Do not resume that failed contract unchanged. A bounded
[numerical calibration](block8_cache_numerical_calibration.md) is selected before
any main-study continuation; it does not replace this study's full scope.
