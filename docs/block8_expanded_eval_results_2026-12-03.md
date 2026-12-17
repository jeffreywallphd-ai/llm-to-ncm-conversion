# Fixed-export Block8 evaluation — 2026-12-03

All three models completed the same 768 development conversations: 2,304 saved
outputs, followed by the declared 10,000-resample paired analysis. All four
workers succeeded on their first attempt. No training or model downloads were
performed by this evaluation. The native eight-token canvas and all 32 physical
hierarchy refinements were preserved.

**Offline-500 improves the operational repetition/stopping endpoints on this
panel. On-policy-500 worsens them. Neither result establishes a usable model or
a general task-quality gain.** Keep all three exports and the earlier 64-case
outcomes; there is no automatic model winner.

## Fixed models and measured results

Each continuation starts independently from the same original native step-20,000
export, with 500 additional updates. These are cumulative step-20,500 models,
not a single model trained for another 1,000 updates. The original column is the
trained native generator, not the unmodified autoregressive Qwen teacher.

All outputs use the same saved prompt IDs, greedy policy, special-token/EOS
rules and 1,024-token cap. The panel has 256 cases in each coarse math, code and
instruction **source bucket**, with 86/85/85 short/medium/long references per
bucket. These provenance labels are not independently verified task types.

| Measurement | Native 20,000 | Offline +500 | On-policy +500 |
|---|---:|---:|---:|
| Outputs with an identical-token run of at least 32 | 463/768 (60.3%) | 406/768 (52.9%) | 554/768 (72.1%) |
| Genuine EOS stops | 188/768 (24.5%) | 275/768 (35.8%) | 137/768 (17.8%) |
| Censored at the output cap | 580/768 | 493/768 | 631/768 |
| Empty decoded outputs | 0/768 | 0/768 | 0/768 |
| Scalar reference agreement on eligible cases | 0/207 | 1/207 | 3/207 |
| Python syntax passes on eligible cases | 2/174 | 5/174 | 3/174 |
| Mean conversation reference-prefix CE | 2.3739 | 2.3880 | 2.4323 |
| Median longest identical-token run | 952.5 | 896 | 988 |
| Mean generated tokens, including genuine EOS | 783.1 | 671.4 | 851.4 |

Reference agreement is not independently verified math correctness. AST parsing
does not measure functional code correctness, and source-bucket labels do not
make every code-bucket prompt a programming task. No model-generated Python was
executed on the host. EOS, shorter output and literal format compliance alone
do not establish task completion.

## Paired effects and uncertainty

The declared primary endpoint is long identical-token-run rate; negative
differences improve it. Bootstrap samples preserve conversation triplets within
the nine source-bucket/reference-length strata. The two baseline contrasts use
approximate 97.5% paired intervals and exact McNemar tests with Holm adjustment.

| Primary contrast | Difference | 97.5% paired interval | New / removed run cases | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Offline minus original | −7.42 percentage points | [−11.85, −2.99] | 92 / 149 | 0.000292 |
| On-policy minus original | +11.85 percentage points | [+7.42, +16.28] | 171 / 80 | 1.86e−8 |

Offline's EOS change is +11.33 points, with exploratory 95% interval
[+8.33, +14.32]. On-policy's change is −6.64 points, interval
[−9.51, −3.78]. No empty outputs were observed, so the stopping improvement is
not explained by completely empty decoded answers. Short incoherent answers
can nevertheless be unusable. Earlier EOS also reduces opportunities for long
loops, so this endpoint does not isolate intrinsic repetition propensity.
Comparing only capped answers would condition on a model-dependent outcome and
introduce selection bias. Keep the full-panel comparison and inspect task
completeness alongside stopping.

A post hoc descriptive cross-tab over the full panel found long-run/EOS counts
of 1/768 original, 1/768 offline and 0/768 on-policy. Almost every flagged long
run therefore occurs in a non-EOS output. This association does not establish
that the model's underlying repetition mechanism improved or worsened; stopping
and repeated-token exposure are coupled.

Reference-prefix CE worsens by +0.01413 offline, exploratory 95% interval
[+0.00565, +0.02247], and +0.05841 on-policy, interval [+0.04773, +0.06934].
The rare scalar/syntax changes do not support a convincing general task-quality
gain. Their eligible counts are 207 and 174, not 768 each.

The case intervals do not measure training-seed variation: there is one run per
recipe. Exact paired tests have exchangeability assumptions; heterogeneous
effects, prior development looks and future model selection still matter.
The panel is a balanced local development comparison, not a prevalence-weighted
estimate for arbitrary user tasks or an untouched confirmatory test.

## Patterns that matter for the next experiment

The operational effects differ across the coarse source buckets:

| Long-run outputs, each bucket n=256 | Original | Offline | On-policy |
|---|---:|---:|---:|
| Math source | 177 | 180 | 193 |
| Code source | 166 | 140 | 186 |
| Instruction source | 120 | 86 | 175 |

Offline's aggregate gain comes from the code and instruction source buckets;
math-source repetition does not improve. On-policy's largest increase is in
the instruction bucket. These are descriptive slices, not independently
confirmed capability-level effects.

The earlier 64-case panel showed offline repetition worsening from 30 to 35.
The expanded panel shows the opposite aggregate direction. Preserve both
observations. The new panel changes sample size **and sampling composition**,
so this reversal cannot be attributed solely to increasing n. It shows why the
small panel was insufficient for a broad recipe decision and why source/length
slices should remain visible. The original weights were unchanged.

On genuine reference prefixes, conversation-averaged slot accuracy remains
about 73% at position one and 24% at position eight in all three models. Later
positions have substantially higher CE, and the continuations do not materially
close that gap. These are correct-prefix diagnostics, separate from complete
free-running generation. They motivate checking feedback/commit width and
teacher conditioning before another long training run.

The earlier full-distribution training KL decreased, yet complete answers remain
severely repetitive. Full-vocabulary matching does not guarantee coherent joint
blocks or useful answers. High absolute teacher probability for a repeated token
also does not prove a reinforcing gradient: for this forward KL, the direct
student-logit derivative is `p-q`. The teacher/student ratio and actual context
matter. The reverse-KL mechanism in Un-OPD cannot simply be assigned to this
workflow; see the cited [research follow-up](block8_opd_research_followup_2026-12-02.md).

## Exploratory qualitative review

Six conversations were selected from the previously frozen 96-case review
subset by taking its first two entries per source bucket. Prompt-specific
criteria and tentative checking targets were frozen before reading their
outputs. Selection happened after scoring began, so this is explicitly an
exploratory diagnostic, not a preregistered primary quality test.

A separate agent inspected all eighteen complete answers under per-case opaque
labels. Model aliases, computed scores and stop reasons were withheld; ratings
were saved and hashed before unblinding. This is an **AI review**, not independent
human evaluation or verified benchmark gold.

No answer completed a usable task in these six cases. All eighteen showed
visible repetition. Seventeen had no substantive partial solution; one
on-policy copper-revenue answer attempted the task structure but used incorrect
arithmetic. Other patterns included repeated words/numerals, multiword cycles,
malformed Java-like fragments and short incoherent answers. An answer could meet
the speech prompt's literal word-count/comma constraints while failing to form
a coherent speech. Shorter output and superficial constraint compliance thus
need separate task-completion checks.

Correctness was left unjudgeable for twelve answers lacking substantive results;
they were not silently counted as correct or incorrect. One code-source prompt
was actually an arithmetic multiple-choice question. Its rubric judged the
prompt's task, preserving the source label without penalizing absence of Python.
This gives a concrete reason to add prompt-level semantic task labels in future
quality evaluation. No panel labels or scores were changed.

These six cases provide examples, not population prevalence or a reliable model
ranking. The immutable blinded ratings, packet/key and separate unblinded join
are under `runs/block8_expanded_eval/20261202-fixed500/qualitative6/`.

## Audit of every rare proxy-positive output

A separate, explicitly post hoc review retained all fourteen positive model-case
records across twelve conversation groups: four scalar matches and ten syntax
passes. Selection was by the already-completed proxy scores, so this is a
validator audit, not an unbiased quality sample. None of the original flags,
denominators or scores was changed.

The positives are mixed. Static inspection found eight task-relevant plausible
code routines, including duplicate detection, summation and set union, and two
unusable parser-level fragments. These are not eight verified functional passes:
no code was executed. One scalar answer had coherent relevant arithmetic; three
on-policy answers reached the requested final number with damaged or inconsistent
working. Rare useful behavior should be preserved rather than dismissing every
positive as junk, but these small counts do not establish broad competence.

One area-computation prompt says its example totals 59 although the listed
products sum to 52. Both emitted sum-of-products routines match the core task;
that item needs an ambiguity caveat rather than an invented gold verdict.
Unusual naming and a valid chained assignment were also distinguished from
actual code defects. These examples reinforce the need for task-aware checks
and verified references. The audit is under
`runs/block8_expanded_eval/20261202-fixed500/proxy_success_audit/`.

## Recommended next work

1. **Turn the completed proxy audit into stronger task checks.** Prepare
   prompt-level labels/rubrics and resolve reference ambiguities before selecting
   training weights. A parseable fragment or matching number can fail the
   requested task. Preserve the declared scores while recording their limits.
2. **Run inference-only diagnostics before extending training.** Keep the same
   hierarchy and exports. Audit paired teacher/student probabilities and context
   alignment, reusing exact-bound caches where possible. Then compare committing
   one versus eight predicted tokens. These test objective and feedback/slot
   hypotheses without another optimizer run or a change to codec coordinates.
3. **Strengthen task evaluation.** Add prompt-level task labels, independently
   checked math answers, trusted code specifications/tests in a separately
   isolated evaluator, and instruction rubrics. Preserve a locked final test.
   The current reference/syntax proxies and AI sample cannot supply these.
4. **Retain offline-500 as an operational candidate and original-20,000 as the
   control.** Do not extend the present on-policy recipe unchanged. If useful
   task quality is subsequently demonstrated, test a predeclared larger-data,
   matched-budget continuation and replicate promising results. If feedback or
   target-conditioning diagnostics identify a problem, change that mechanism
   with an appropriate control before spending on a longer run.

All three exports can technically initialize a new experiment. That feasibility
is separate from selecting a beneficial warm start. The current evidence does
not select a semantically best checkpoint. Future controlled arms should declare
their common starting weights, fresh-optimizer versus exact-resume policy, data,
schedule and budget before execution. No further training or diagnostic model
work is launched by these recommendations.

## Execution and evidence

The run took about **13 hours 28 minutes** of summed worker observations:
4h34m original, 3h57m offline and 4h57m on-policy, plus approximately 42 seconds
for analysis. These include loading, generation, reference probes and artifact
work. Different output lengths contribute to different durations; this is not
an architecture speed comparison or matched-quality speedup.

Model/cache/reference probes totaled 454,831 charged calls. The compare worker
reserved another 10,000 CPU resampling units, so the combined ledger's 464,831
steps must not be described as GPU calls or optimizer updates. Per-case peak
memory includes generation and subsequent reference probes; generation elapsed
time excludes probes. Finite work/storage/write/retry ledgers and four-hour
inactivity supervision remained active, with no absolute-hour stop.

The independent metadata audit found no discrepancies across all 2,304 atomic
cases, paired 768-group rosters, fixed 207/174 eligibility, source/model/data
identities, EOS/slot geometry, resampling and ledger totals. Every worker used
one successful attempt. The auditor did not independently reread tensor
payloads; the actual evaluators verified model shards while loading exports.

- [Protocol and resume/monitor commands](block8_expanded_eval_protocol_2026-12-02.md)
- Full execution audit (`docs/block8_expanded_eval_run_audit_2026-12-03.json`, local artifact)
- Machine-readable observations (`docs/block8_expanded_eval_observations_2026-12-03.json`, local artifact)
- [Earlier overfit and 500-step training results](block8_opd_results_2026-12-02.md)
- [Research rationale and bounded diagnostic proposals](block8_opd_research_followup_2026-12-02.md)

Execution root: `runs/block8_expanded_eval/20261202-fixed500`. Its sealed
`results-compare.json` SHA-256 is
`fe02618d1dc6b8d8d535a73ed6191101a58ed1aa77dff970d7ee48176b9a5fde`.
Executor source is
`01975219a5db6d91fde8cead4bca4779fe065b2fc877833b02251fec6f99eae6`;
the complete offline suite passed **660 tests, three skipped**, with Ruff clean.
Software fixtures are distinct from the real measurements above.
