# Frozen Block8 conditioning and text-feedback experiment — 2026-12-03

All twelve jobs completed successfully by 18:37 UTC, with one attempt per job
and zero optimizer updates. The experiment compared the same original step-20,000,
offline-500 and on-policy-500 exports used in the earlier development evaluation.
Offline-500 means 500 additional generator updates from the original checkpoint
using fixed reference-prefix examples and cached frozen-Qwen targets. On-policy-500
used refreshed student-generated continuations. Their weights were frozen here.

**Earlier text feedback substantially improves this development-panel behavior.**
Committing one token before predicting again eliminated the declared long
identical-token-run endpoint on these 64 prompts, improved stopping and Python
syntax, and produced more coherent examples. Both conditions retained all eight
prediction positions and all 32 physical hierarchy updates. Commit-one discards
seven predictions after each proposal and costs considerably more computation.
Useful complete answers remain inconsistent.

This supports prioritizing coordination of block predictions and feedback in the
next investigation. It does not establish that the hierarchy is ineffective, that
one-token decoding is a satisfactory block-generation solution, or that longer
unchanged training will repair the remaining problems.

## Paired commitment results

Each frozen export generated 64 fresh responses at a common 256-emitted-token
cap under each commitment policy: 384 responses total. Commit-eight delegated to
the existing generator unchanged. Commit-one computed the complete native canvas,
emitted only slot zero, committed that text to the causal cache, and predicted
again. There was no teacher verification, drafter or autoregressive correction.

The primary endpoint is **at least 32 consecutive identical token IDs**, rather
than all repetition. Differences below are commit-one minus commit-eight.
Intervals use 10,000 shared length-stratified conversation resamples; exact paired
McNemar probabilities receive Holm adjustment over the three declared contrasts.

| Export | Long runs, commit 8 | Long runs, commit 1 | Difference, percentage points | Approx. 98.333% interval | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| Original 20k | 30/64 | 0/64 | −46.88 | [−59.38, −34.38] | 1.86e−9 |
| Offline 500 | 35/64 | 0/64 | −54.69 | [−65.63, −42.19] | 1.16e−10 |
| On-policy 500 | 41/64 | 0/64 | −64.06 | [−78.13, −50.00] | 2.73e−12 |

Every paired change on this endpoint removed a long run; none introduced one.
These are exploratory results on an old, repeatedly inspected development panel,
with one trained model per recipe. The case intervals do not measure training-seed
uncertainty, future populations or architectural advantage.

Secondary results follow the same commit-eight → commit-one ordering:

| Export | Genuine EOS stops /64 | Scalar reference agreement /15 | Python syntax passes /8 | Median emitted tokens |
|---|---:|---:|---:|---:|
| Original 20k | 25 → 37 | 0 → 2 | 0 → 7 | 256 → 120.5 |
| Offline 500 | 26 → 40 | 0 → 3 | 0 → 7 | 256 → 142.5 |
| On-policy 500 | 12 → 38 | 0 → 2 | 0 → 7 | 256 → 158 |

There were no empty decoded answers in any condition. Shorter responses reduce
opportunities for long runs; the improved endpoint is not a length-independent
proof of quality. Reference agreement lacks independently verified gold, and
parseable Python is not a functional pass. Between-export differences in the
one-token condition are too limited to select a semantic-quality winner.

## What the conditioning audit establishes

The audit used 32 development conversations and 63 deduplicated first/middle
reference-prefix contexts. Each native export supplied one greedy block and
eight temperature-one independently sampled slot blocks per context. A separate
frozen original-Qwen process scored the valid prefixes, with prediction state
`P−1+j` and no post-EOS labels. Future reference tokens and teacher information
remained outside native forwards.

For each surviving sample slot, the full-vocabulary decomposition was:

`mean KL(q || p) = mean KL(q || mean(q)) + KL(mean(q) || p)`.

At slot eight, conversation-weighted means in nats were:

| Export | Total teacher KL | Conditional-target variation | Mixture-fit mismatch |
|---|---:|---:|---:|
| Original 20k | 2.624 | 1.134 | 1.490 |
| Offline 500 | 2.753 | 1.175 | 1.578 |
| On-policy 500 | 2.536 | 1.118 | 1.417 |

Target variation is essentially zero at slot one and generally grows toward
later positions. The maximum first-slot variation was 2.57e−16, below the sealed
0.005-nat sanity bound. The maximum decomposition residual was 7.11e−15, below
the sealed 5e−6 tolerance. Neither tolerance changed after outcomes were observed.

The variation component describes eight sampled counterfactual histories, conditional
on actual EOS survival. Late-slot eligibility falls to 31 conversations. Each model
induces its own sampled histories, and the bootstrap conditions on the observed
sample bags. This is not a global architectural loss floor or an identical-target
significance comparison between exports. The mixture-fit component remains larger
than variation at slot eight. Lower conditional teacher KL also coexists with worse
eight-token rollout behavior in the earlier expanded evaluation.

Greedy support was mixed. With a detached forward-KL target, the direct logit
derivative is `p−q`; a large absolute teacher probability alone does not show upward
pressure. Mean `p−q` was positive at slot one for all exports. At slot eight it was
negative on average, while `q>p` held in only approximately 44%, 39% and 39% of
eligible contexts. A posthoc repeated-token-block check found only one qualifying
greedy block per export, the same context for all three. Its local upward pressure
does not establish that the teacher causes harmful loops. These clean first/middle
reference prefixes do not recreate long drifting or already-looping student states,
and provide limited evidence about terminal stopping. They do not justify a blanket
teacher-support damping rule.

## Supplementary blinded examples

Six prompts were selected by input-only hash, two per reference-length band,
after launch and before the comparison. A separate AI reviewer rated all 36 answers
under independent per-case A–F labels before receiving condition identities. The
review did not read supplied reference answers or execute generated Python. This
is supplementary illustration, with no population accuracy or functional-code claim.

The eight-token answers were garbled across all six selected prompts, although
some movie-question fragments contained the correct final yes. One-token answers
showed useful progress, alongside clear remaining failures:

- All three fiction responses developed coherent settings but stopped before
  completing the requested treason/sabotage scene.
- All three binomial responses began valid derivations but failed to supply the
  requested two numbers, `7, 21`, within the cap. Verbosity and instruction following
  remain problems even when the individual tokens are coherent.
- All three cipher functions were statically plausible for the supplied lowercase
  input. Every answer claimed an incorrect example output; two also entered a
  repeating multi-token string. Zero long identical-token runs does not mean that
  repetition has disappeared.
- Two block-counting answers completed the correct total, six. The third stopped
  immediately before its final total.
- The medical prompt received coherent professional-care framing or minimal
  refusals; the movie prompt received clear rationales and yes answers.

The reviewer judged six of the 18 one-token answers usable and complete, five
uncertain and seven incomplete/unusable. For eight-token answers, these counts
were zero, three and fifteen. These small, subjective AI judgments do not select
a recipe winner. Frozen ratings and their later unblinding remain separate.

## Compute, validation and recovery evidence

Summed generation times for the 64 prompts were:

| Export | Commit 8 | Commit 1 | Model/cache calls, 8 → 1 |
|---|---:|---:|---:|
| Original 20k | 4.74 min | 33.53 min | 2,726 → 18,358 |
| Offline 500 | 4.68 min | 33.65 min | 2,698 → 18,440 |
| On-policy 500 | 5.98 min | 35.32 min | 3,470 → 19,328 |

Output lengths differ, and these serial observations are not an external
autoregressive baseline or a controlled deployment-speed comparison. The extra
native proposals and discarded positions are charged explicitly.

The complete offline CPU suite passed **747 tests, with three skipped**; Ruff
passed. Real inference then checked all hierarchy updates on every proposal.
A separate bounded artifact audit verified 441 tensors over vocabulary size
151,936, source/configuration and result identities, paired case rosters, genuine
EOS handling, geometry, closed attempts and aggregate ledgers. It found no
discrepancies. Maximum log-probability normalization error was 1.51e−6.

Total charged work was 86,973 units: 66,973 native/teacher/cache calls and 20,000
CPU bootstrap units. Worker elapsed observations summed to 7,687 seconds. About
2.17 GB was retained at the audit observation, within the sealed 32 GiB phase
allowance. The four-hour inactivity policy remained active, with absolute-hour
enforcement disabled. Failed-run recovery remains software-tested; this real run
needed no retry or executor correction. No additional codec or generator training,
model download, generated-code execution or locked-test evaluation occurred.

## Recommended next decision

Keep the hierarchy, codec and these exports fixed for a small **two- and
four-token commitment probe**, using the original and offline checkpoints as
separate references. This can locate how much feedback is needed before paying
for another training continuation. Freeze task-quality checks alongside the
operational endpoints: independently derived math answers, isolated trusted code
tests and explicit instruction/completion rubrics. Preserve one-token decoding
as a diagnostic reference rather than treating discarded predictions as a
successful eight-token generator.

If intermediate commitment improves behavior, the next training pilot should
test a controlled block-length/feedback curriculum toward eight-token output,
including appropriate context offsets, complete short answers and genuine EOS
supervision. Keep teacher targets detached and the hierarchy intact, and change
one training mechanism at a time. Recheck actual student-history states before
choosing confidence/support weighting. The present evidence does not motivate
longer codec fitting or an unchanged long on-policy continuation. No further
experiment has been launched by this recommendation.

Evidence: [protocol](block8_mechanism_diagnostics.md),
software validation (`docs/block8_mechanism_validation_2026-12-03.json`, local artifact),
observations (`docs/block8_mechanism_observations_2026-12-03.json`, local artifact),
artifact audit (`docs/block8_mechanism_final_audit_2026-12-03.json`, local artifact),
paired results (`runs/block8_mechanism/20261203-fixed500/results-compare.json`, local artifact),
conditioning results (`runs/block8_mechanism/20261203-fixed500/results-audit.json`, local artifact),
blinded ratings (`runs/block8_mechanism/20261203-fixed500/qualitative6/blind_review.json`, local artifact)
and unblinded illustration (`runs/block8_mechanism/20261203-fixed500/qualitative6/unblinded.json`, local artifact).
