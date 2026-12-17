# Proposed expanded Block8 development evaluation

Status: **Completed on 2026-12-03: all three fixed exports scored on all 768
conversations, followed by the declared paired analysis.**
The complete offline suite passed 660 tests (three skipped), with Ruff clean.
See [measured results and recommendations](block8_expanded_eval_results_2026-12-03.md).
This comparison uses the
unchanged original step-20,000 export and the fixed offline-500 and on-policy-500
exports. The current training experiment, its sealed
64-case panel, and its outcomes are unchanged. This is a development decision
aid, not an untouched confirmatory test or an architecture ablation.

## Decision and scope

The immediate question is whether either continuation recipe improves generation
behavior enough to justify another training experiment. Both recipes retain the
same native eight-token hierarchy and all 32 refinements. Their comparison cannot
establish an advantage of the hierarchy over a trained architectural control.

The prepared candidate panel contains 768 distinct development conversation
groups: 256 each from math, code, and instruction. A larger panel improves
precision for operational
regressions. It does not supply missing correctness labels. Local references are
conversational answers with provenance; the data audit found records marked
`authoritative_reference=false`, `objective_rule=null`, and
`answer_origin=unknown`. These fields mean independent correctness was not
established. They do **not** demonstrate that the references are wrong.

No trusted functional tests or complete instruction rubrics have been established
for this panel. The automatically measurable primary endpoint below concerns
degeneration, not semantic quality. Independent quality gold and an appropriate
functional evaluator are material readiness gaps for a stronger quality study.

## Freeze the panel before inspecting its model outputs

The sibling data preparation owns the candidate manifest and its audit under
`runs/block8_eval_preparation/20261202/data/`. The frozen candidate manifest
SHA-256 is
`842ece53931b7eb9183931351be18ffa28033a00b6a357140c39a5e10457c1b6`.
It contains 86 short, 85 medium and 85 long references in each domain, with no
quota shortfall. Source-based domain names are coarse labels, not guarantees of
task semantics. Its deterministic, data-only
selection must preserve source manifests, original record identities, grouped
split lineage, exclusions, and actual coverage counts.

1. Use the existing **development** partition. Never open locked-test payloads.
   Exclude every known training conversation group, the 1,024-parent pilot pool,
   and the earlier 64 development conversations. Keep whole conversation trees
   together; use one prespecified prompt per group for the primary estimate.
2. Retain the existing prompt and genuine reference EOS/length contract. Check
   prompt duplication against known training/earlier-development prompts where
   the available index permits it. Record residual near-duplicate/pretraining
   contamination uncertainty; conversation IDs alone cannot rule it out.
3. Select by the declared hash/seed, domain and reference-length strata, with
   component-source rotation. Do not filter on a model's outputs, numeric
   extractability or Python parseability. Those are scoring-coverage flags.
4. Freeze selected records, stratum counts, their hashes and scoring rules before
   generating any answer on this panel. If 256 eligible groups in a domain are
   unavailable, publish the shortfall; do not silently duplicate groups or
   substitute another domain. Amend the proposal before execution.

The estimand is performance on this balanced, stratified local development
panel. It is not the natural prevalence-weighted rate of all Tulu data or all
future user requests. Report domain and component-source composition explicitly.
If unequal domain counts are approved, use an equal-domain macro-average with
weights fixed before scoring, rather than silently treating it as a 768-case
balanced panel.

The data agent reconstructed all 768 selected parent hashes from the exported
prompt/reference records and verified the five artifact sizes/digests. The
original bounded audit intentionally did not rehash the 1.575 GB source SQLite.
A separate root-agent read-only integrity phase subsequently matched its full
SHA-256 to the pinned manifest; see
`runs/block8_eval_preparation/20261202/data/root_input_verification.json`.
That separate phase has its own explicit read budget and is not charged to this
protocol task. The prepared manifest remains an honest record of the earlier
bounded audit. Exact prompt/group disjointness is established only within the
pinned local split/alias bookkeeping; semantic near-duplicates and upstream
pretraining overlap remain unmeasured.

## Models and identical inference conditions

Freeze three immutable manifest references: `original20k`, `offline500`, and
`onpolicy500`. Use the original selected export and each arm's **fixed final 500
update export**, independently of which checkpoint looked best on the old panel.
Record their SHA-256 values, source snapshot, architecture, tokenizer revision,
dtype, device, and resolved decoding policy. The offline result currently names
export SHA-256
`55c9b333553fd18e58fd0d50cf6ba400dae1212dd907c74e87a6b95a0827b8e6`;
the original export SHA-256 is
`3e004f88455b4060090ab85070cfa7e16ba4b8874538a091df175fa145a7ebfb`.
The on-policy final export was still pending during protocol preparation.
Resolve and verify the completed on-policy export when available, without
changing the panel based on its outputs.

Execution update: all three references were verified after the pilot completed.
The final on-policy export SHA-256 is
`a4903be79cc9ceb0de06cbc638267d7a4235cce1289f6b8e18ac718d6daf7815`.
`protocol/models.frozen.json` under the preparation directory binds all three;
the earlier pending template remains preserved. The separate execution directory
is `runs/block8_expanded_eval/20261202-fixed500`, with plan identity
`4fc9d837cd056b7b0a204e874459f6289a1b730784aa6a51c05f874033f68484`
and immutable executor source
`01975219a5db6d91fde8cead4bca4779fe065b2fc877833b02251fec6f99eae6`.
See its `launch.json` and `agent_observer.json` for authorization, process and
software-validation provenance. No scoring rule or model was changed at launch.

For every group and model, use exactly the same saved prompt token IDs, prompt
format, special-token suppression, EOS IDs `[151645, 151643]`, greedy native
decoding, eight-token block size, and 1,024 generated-token cap. Stop at the first
genuine EOS, including an EOS inside a block. Do not add repair, a drafter,
autoregressive correction, reference answer lengths or reference masks to the
prompt-only generator API. Preserve all 32 physical hierarchy refinements.

Store raw generated token IDs and decoded text, stop reason, generated length,
case identity, prompt/reference identities, model/implementation hashes, and
generation work counters per case. Save each completed case atomically so a
reviewed retry can reuse the exact committed result. Do not substitute a later
checkpoint for a failed model evaluation. Infrastructure failures are missing
measurements to repair and disclose, not incorrect answers or cases to discard.

Prompt prefill, native block prediction and the causal committed-text pass all
contribute to cost. Record backbone calls, processed input positions, attended
context positions, hierarchy updates, elapsed generation time and peak memory.
The native block's one traversal does not make a complete answer one traversal.
Speed and memory remain descriptive on one DGX Spark and depend on output
length/EOS behavior. Do not make an architecture speed claim from this study.

## Endpoints and scoring scopes

**Primary operational endpoint:** the conversation-level fraction whose generated
token IDs contain a run of at least 32 identical consecutive tokens, measured
over the complete available output at the common 1,024-token cap. Smaller is
better. The threshold preserves the existing diagnostic rather than tuning it
against new outputs. It can flag legitimate formatting and misses other loops;
call it the **long identical-token-run rate**, not a semantic failure rate.

The two primary paired contrasts are `offline500 - original20k` and
`onpolicy500 - original20k`. A negative difference improves this endpoint.
Report percentage-point differences and the complete paired 2-by-2 tables.
An operational improvement alone is insufficient to choose a semantically
better model. A five-percentage-point reduction is a proposed practically
interesting screening effect, not an established application requirement or an
equivalence/noninferiority margin.

Prespecified secondary diagnostics are:

| Measurement | What it supports | What it does not establish |
|---|---|---|
| Genuine EOS, cap reached, empty response, generated length | Stopping and censoring behavior | An EOS is a good/complete answer, or a capped answer is incorrect |
| Longest identical run, adjacent duplicates, dominant-token fraction | Additional repetition patterns | Semantic correctness or all kinds of repetition |
| Scalar extraction agreement on data-eligible math references | Agreement with the local reference's extracted scalar | Independently verified math correctness, units, reasoning or multiple acceptable answers |
| Exact class-label agreement, if a declared label task exists | Agreement with that reference label | Verified task correctness without trusted gold |
| Parseable Python on the prespecified code subset | Syntax of extracted Python text, without execution | Functional correctness, security or usefulness |
| Reference-prefix CE and slot accuracy | Prediction on fixed genuine reference contexts | Free-running quality or correctness on generated histories |
| Work and elapsed generation counters | Cost under this exact policy/device | A matched-quality speed advantage |

Keep agreement/syntax denominators fixed from prompt/reference data, including
unparseable model answers as failed agreement/syntax when the reference-defined
task is eligible. Report reference/scorer failures and denominator coverage
separately. Do not relabel every code conversation as Python, choose a model's
best code block, or claim that syntax success is a functional pass. Numeric
extraction, normalization and code-fence rules must be versioned and reviewed
before model outputs are inspected; ambiguous reference tasks remain unscored
for that metric rather than acquiring invented labels.

Actual data-only coverage is **207/256 math conversations** for scalar reference
agreement and **174/256 code conversations** for Python syntax. These are the
fixed eligible denominators, not 768 each. The other 49 math and 82 code
conversations remain in the full operational panel; do not remove them based on
model answers. No independent instruction-correctness denominator is supplied.

For reference-prefix diagnostics, choose at most four offsets by the existing
data-only rule (first, second, middle, terminal, deduplicated). Save per-view and
per-token losses so each conversation can first be reduced to one defined
mean loss and eight slot summaries. Average conversation means within domains;
do not treat overlapping views or token positions as independent samples. The
existing evaluator's aggregate mean across views cannot by itself provide this
conversation-level uncertainty analysis. Labels, lengths and targets remain
external to the prompt-only forward API.

The direct `onpolicy500 - offline500` contrast, domain/source/length slices,
additional repetition thresholds and reference-loss analyses are secondary and
exploratory. Label any post hoc endpoint explicitly. Do not select a new
threshold, output cap, model or subset because its new-panel result looks good.

## Paired uncertainty, multiplicity and repeated looks

The independent sampling unit is the **conversation group**. Pair the same group
across all three models. With one prompt per group, this is one triplet; if an
approved extension uses multiple turns, keep all turns together in every
resample and reduce them within group before aggregation.

For descriptive estimates use conversation-cluster resampling within the fixed
domain and reference-length strata, retaining each model's triplet and all
reference-prefix views together. Use a fixed seed `20261202` and **one shared
set of at most 10,000 bootstrap resamples** for all contrasts/metrics, not
10,000 fresh resamples per metric. Recombine strata with their frozen panel
weights and give equal weight to domains. Report 95% percentile intervals for
secondary paired differences, plus raw counts, sample sizes and missingness.
Do not imply source strata were sampled to represent the entire source corpus.

For the two primary contrasts, report exact two-sided McNemar p-values based on
discordant pairs and Holm-adjust them as one family at alpha 0.05. Also show
Bonferroni 97.5% paired bootstrap intervals (1.25th and 98.75th percentiles) as
approximate simultaneous intervals for these two differences. The paired test
uses the binomial distribution rather than an independent-proportions test.
See the [statsmodels McNemar documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html).
The conditional exact calculation assumes independent pairs and exchangeable
model labels under its null; stratified heterogeneous effects can weaken that
interpretation. Show stratum-level counts and the stratified interval alongside
the nominal test, rather than making a conclusion from its p-value alone.

Use Wilson intervals for individual binary rates, not a zero-width Wald interval
at zero events; [NIST discusses these proportion intervals](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm).
Bootstrap intervals are approximate and may be unstable with very few
discordant conversations. Always show their counts. If there are no discordant
pairs, show exact McNemar p=1 and a conservative paired bound from the one-sided
97.5% binomial upper bound on discordance probability:
`[-q_upper, +q_upper]`, where `q_upper = 1 - 0.025**(1/n)` for a simple
equal-weight panel. For zero discordance under stratified weights, bound each
stratum with a Bonferroni share of the comparison's error budget and combine
weighted bounds; do not apply the simple formula to unequally weighted groups.
Do not interpret a degenerate bootstrap interval as evidence of equality. The
runner also uses conservative bounds for every secondary binary metric with no
observed model discordance, using only that metric's eligible conversation
strata. Empty eligibility produces no interval.

Generate all three models' complete case sets before one planned analysis.
Work-count monitoring and checking artifact integrity are allowed while running;
do not repeatedly compute significance to stop early. If more checkpoints,
recipes or new-panel looks are added, declare a new analysis family before
looking and preserve the previous analysis. Holm adjustment here addresses only
the two declared new-panel contrasts; it does not erase the project's earlier
model selection, repeated old-panel looks or future development tuning. Keep
the final locked test untouched until the method and its selection rule are
settled. This remains exploratory development evidence.

## What 768 does and does not buy

There are **256 conversations per domain**, not 768 math cases plus 768 code
cases. The worst-case normal-approximation 95% single-rate margins are about
3.5 percentage points overall and 6.1 points within a domain. These are planning
illustrations; report actual Wilson intervals after scoring. Smaller eligible
reference-agreement/syntax subsets have wider uncertainty.
For the current 207-case scalar and 174-case syntax subsets, the corresponding
worst-case illustrative single-rate margins are about 6.8 and 7.4 percentage
points. Neither subset supplies independent correctness gold.

For paired binary differences, precision depends strongly on the discordant
fraction `q`. An illustrative normal planning approximation for 80% power,
two-sided alpha 0.025 per primary contrast is
`detectable_difference ≈ (z_0.9875 + z_0.80) * sqrt(q/n)`.

| Assumed discordant fraction | 768 groups overall | 256 in one domain |
|---|---:|---:|
| 0.10 | about 3.5 percentage points | about 6.1 points |
| 0.25 | about 5.6 points | about 9.6 points |
| 0.50 | about 7.9 points | about 13.6 points |

These values are assumptions, not measured power or guarantees. They use equal
weights, a homogeneous approximation and a conservative two-comparison alpha;
actual stratified sampling, discordance, rare events and exact testing can
change power. At `q=0.25`, detecting a five-point difference by this approximation
requires about 951 groups; at `q=0.50`, about 1,902. Do not automatically expand
the panel after seeing an unfavorable effect. If a smaller effect is important,
plan a new adequately sized comparison before its outputs are scored.

Case resampling measures variability over these conversations. It cannot measure
variation over training seeds, initialization, data order or hardware numerical
effects: there is only one training run per recipe. Greedy decoding adds no
independent sampling replicates. Replicate promising training recipes with
prespecified distinct seeds before a robust recipe claim; do not prescribe a
universal minimum seed count without a variance/compute plan.

## Blinded review and the quality readiness gap

Freeze a data-only review subset of **96 distinct conversations, 32 per domain**,
before generation, using a separate hash namespace and balancing the available
reference-length strata. Show the prompt and a task-specific rubric; treat the
reference as a fallible aid. Randomize opaque output labels and display order
per conversation, hide checkpoint names, and rate answers individually before
an optional paired preference. Do not expose numeric/syntax/repetition scores
to reviewers first. Retain anonymization keys separately until ratings freeze.

Use two independent human reviewers where feasible, record disagreement and
adjudication, and allow `unjudgeable`/`reference questionable`. A sole reviewer
is acceptable as a disclosed diagnostic, with no inter-rater reliability claim.
Rate task completion (0/1/2), substantive correctness (0/1/2 or unjudgeable),
relevance (0/1/2), and visible repetition/early truncation. Record concise
evidence and error tags rather than treating fluent text as correct. Reviewers
must not run generated code. This small review identifies failure patterns; it
is not a precise domain-level correctness benchmark.

Before a stronger quality claim, prepare labels from prompts and trusted source
material without using candidate outputs:

- Math: independently check the answer, accepted numeric/symbolic forms, units
  and tolerances. Distinguish final-answer correctness from reasoning validity.
- Code: establish trusted specifications and tests. The present panel provides
  no established tests, and syntax cannot fill that gap. A separate proposed
  evaluator would run generated code only in an explicitly isolated disposable
  environment with no secrets/network, read-only trusted tests, bounded CPU,
  memory, storage/process count and time, recording build/runtime/test failures.
  A host subprocess or an ordinary container alone is not an established
  isolation guarantee. No evaluator is installed or launched by this proposal.
  [HumanEval's paper](https://arxiv.org/abs/2107.03374) evaluates functional
  correctness; the current syntax proxy does not reproduce it.
- Instruction: specify prompt-specific constraints and factual/reference
  resources, plus independently adjudicated rubrics and unjudgeable handling.

If genuinely trusted local benchmark assets are later identified, record their
version, license, gold/test integrity, overlap checks, task eligibility and
separate score denominators before incorporating them. Do not relabel the
conversational panel as an established benchmark or silently download a new one.
No such trusted tests/gold/rubrics were found in the bounded panel audit; this
does not assert that none exist elsewhere on the computer.
The proposed multi-metric report and explicit missing capabilities follow the
evaluation principles described in [HELM](https://crfm.stanford.edu/2022/11/17/helm);
our specific panel, thresholds and review allocation are project proposals.

## Work estimate, execution budgets and next gate

The previously measured serial evaluator took roughly 18 minutes per model for
64 full-cap cases. Linear extrapolation gives `18 * (768/64) * 3 = 648 minutes`,
about **10 hours 48 minutes** for three models. This is a scheduling estimate,
not a benchmark or promised duration: domain, prompt/answer length, EOS,
reference-prefix diagnostics, model load and cache behavior may change it.
Measure the first model's completed-case throughput if execution is authorized;
do not change scientific endpoints or sample size based on that throughput.

A future dedicated execution plan must seal finite work/storage limits and its
clock policy before launching. Proposed allowances, separate from the active
500-step experiment, are at most two reviewed attempts per model; per attempt
250,000 charged backbone calls, 300 million visible source positions, one
million answer/canvas positions and 256 MiB retained evaluation artifacts.
Across three models and all attempts: 1.5 million calls, 1.8 billion visible
source positions, six million answer/canvas positions, 1.5 GiB retained outputs
and 2 GiB cumulative artifact writes. Charge failed/repeated work to aggregate
allowances and reuse committed cases. Check output accounting against actual
serialization overhead before execution; revise the proposed budget openly if
needed. These figures do not include checkpoint/model assets already retained
by training or any future functional evaluator.

With prompt length at most 512, a full 1,024-token response uses at most 128
native blocks plus causal commits and prefill: 257 charged calls and 263,680
visible source positions per case in the current generator. At most four
reference-prefix probes add 3,072 calls per model. These bounds fit the proposed
allowances without adding hierarchy interventions. Trace/check all 32 updates
during ordinary evaluation; additional ablations need a separate declared
budget. Follow the full Block8 policy of elapsed observations and a four-hour
durable-progress inactivity check, with the explicit clock exception recorded
in the future resolved execution configuration.

The existing pilot policy restricts development panels to at most 128 cases,
and the active OPD plan seals 64. The separate runner
`scripts/run_block8_panel_eval.py` now composes the shared generator/scorers,
records per-conversation/per-slot measurements and implements these bounds.
It preserves the active OPD plan and its scientific recipe. CPU software tests
cover actual native geometry/refinements, slot labels/genuine EOS, frozen
inference, committed-case recovery, tampering, finite work/write/storage/retry
caps, kernel locks, source snapshots and owned-process inactivity shutdown.
These fixtures establish software behavior, not model quality or GPU feasibility.

The runner has model-free planning by default, immutable resolved configuration
and a sealed source snapshot. Models load only with explicit `--execute`.
Workers and their controller use kernel-owned locks, wait for the current writer
and reuse hash-checked committed cases/results. Failed attempts remain intact;
a failure consumes an attempt and needs a reviewed rerun, rather than silently
retrying or swapping in another export. Work ledgers use kernel locks as well.
Startup acquisition occurs inside the same protected cleanup boundary as model
work. Successfully created meters are tracked individually and closed even if
a later acquisition or the initial configuration save fails. A startup save
that exhausts its budget after receipt admission still produces a bounded
terminal receipt from the conservative 64 KiB reservation. Oversized error
details use a compact summary; failed write reservations and charged work remain
in the ledgers. Cleanup attempts every acquired meter even when another close
raises, and reports cleanup failures rather than claiming settlement.

If initial receipt admission itself cannot reserve storage or both write
allowances, an on-disk terminal receipt cannot be guaranteed without bypassing
the exhausted cap. The worker instead returns failure and prints
`terminal_receipt_unavailable` with the reason, preserves the attempt and any
partial charges/reservations, and closes all acquired meters. The attempt still
consumes its retry slot. The controller's bounded log can retain that diagnostic
when its own admission succeeds; no extra file is forced through an exhausted
budget. Underlying filesystem failures can likewise prevent receipt publication
and are reported explicitly.
The write caps concern logical artifact/log/status payloads, not physical device
wear or filesystem/budget-ledger bookkeeping amplification.

## Preparing the explicit model references

`runs/block8_eval_preparation/20261202/protocol/models.pending.json` names the
verified original and offline exports and deliberately sets `onpolicy500` to
null. The runner rejects that file with a clear blocked result before model
work. It never substitutes an earlier checkpoint, another arm or the original
model. Once the final on-policy export exists, create a new frozen models JSON
with schema `block8_panel_models_v1` and all three exact `native_reference_v1`
manifest references; keep the pending template and earlier results unchanged.

The future **planning** command, after that file exists, is:

```bash
./.venv/bin/python -u \
  ./scripts/run_block8_panel_eval.py \
  --panel ./runs/block8_eval_preparation/20261202/data/panel_manifest.json \
  --models /absolute/path/to/models.frozen.json \
  --settings ./runs/hierarchical_block8/20261111T165153Z-b29746c9/resolved_config.json \
  --asset-root . \
  --output /absolute/path/to/new-evaluation
```

After execution is separately authorized, append `--execute` to that command,
or resume an already sealed output with the same runner's
`--output /absolute/path/to/new-evaluation --execute`. Work-count events report
each completed conversation and bounded bootstrap progress. Final paired
analysis runs only after all three complete model case sets exist; it retains
the two primary contrasts, the direct exploratory arm contrast, stratum paired
tables, individual Wilson intervals, conservative zero-discordance bounds,
conversation bootstrap intervals, output-length/repetition summaries and slot
means. No semantic winner is selected.

`--fixture-policy` permits smaller bounded software panels only when the sealed
model metadata declares a tiny CPU fixture. It is rejected for real models.
Real-model input checks require the original Qwen3-8B geometry, matching model,
tokenizer files/template/dtype across all exports, and fixed20k/500 lineage.
Planning verifies small manifests/linked panel artifacts without loading weights;
the shared export loader verifies and loads actual shards only during explicit
execution.

The actual 768-case data-only preflight passed parent/prompt/reference integrity,
length/EOS and scorer-coverage checks. Original/offline export metadata and
tokenizer-file identities match. See
`runs/block8_eval_preparation/20261202/protocol/data_only_input_validation_final.json`.
The initial preflight is retained: it exposed null syntax eligibility outside
code and intentionally absent scalar extraction outside math; these scopes are
now represented explicitly in regression fixtures. Neither preflight loaded
weights or scored a model. All three exports have now passed final metadata
verification in the frozen models file and sealed execution plan described
above. The first 64 original-model cases also passed a separate atomic-row,
contract and prompt/reference integrity audit. That check performed no
intermediate quality or significance analysis.

Read completed-case events across all model stages without starting another
worker:

```bash
tail -f ./runs/block8_expanded_eval/20261202-fixed500/launch.log
```

After an interruption, resume the same immutable plan with:

```bash
./.venv/bin/python -u \
  ./scripts/run_block8_panel_eval.py \
  --output ./runs/block8_expanded_eval/20261202-fixed500 \
  --execute
```

The kernel-owned writer lock waits if a controller still owns the run. A reviewed
retry verifies and reuses complete committed cases, preserving prior charges and
attempts. It does not silently select a different export or clear active locks.

Before any new generation: verify completed exports and the frozen data audit;
review scorer coverage and quality gaps; seal the case/scorer/model hashes,
budgets and one planned analysis. No retraining is required for this follow-up.
An operational win with unresolved correctness remains a reason to investigate,
not to declare model superiority. A clear broad regression argues for debugging
the objective/context/stopping behavior before a costly longer run. A noisy
null result does not show that 500 updates or the hierarchy can never work.

## Preparation artifacts and limits

Machine-readable rules, analytic power assumptions and preparation counters are
under `runs/block8_eval_preparation/20261202/protocol/`. Preparation is limited to
200 source/metadata files, 32 MiB read, 8 MiB output and 10,000 statistical
resamples total if any are used. Actual counters and the distinction between
measured observations and planning calculations are recorded there. No model
work, generated-code execution, full test suite or Torch/Transformers import is
part of this preparation.
