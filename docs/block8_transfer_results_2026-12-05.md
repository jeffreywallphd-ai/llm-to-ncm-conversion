# Frozen transfer and prefix diagnostic: results

The short-task gains generalize to new instances, but useful eight-token generation
does not transfer to these longer/compositional tasks. One-token feedback preserves
much more performance. Both within-proposal prediction errors and subsequent
generated-prefix deterioration are present; the evidence does not justify another
blind on-policy or curriculum continuation.

Run: `runs/block8_transfer/20261204-prefix-transfer`.
[Protocol](block8_transfer.md), software validation (`docs/block8_transfer_validation_2026-12-05.json`, local artifact),
final audit (`docs/block8_transfer_final_audit_2026-12-05.json`, local artifact),
[interpretation controls](block8_transfer_analysis_notes_2026-12-05.md).
All four model jobs and the prespecified comparison completed without a failed
attempt. No optimizer was updated. The native hierarchy and codec were unchanged.

## Complete-answer outcomes

Counts require the requested exact-format answer or eight passing isolated
function tests, plus genuine EOS. Different cohorts are not pooled.

| Export/control | New instances, width 1 | New instances, width 8 | Longer tasks, width 1 | Longer tasks, width 8 |
| --- | ---: | ---: | ---: | ---: |
| Original native 20k | Not run | 131/512 | Not run | 14/128 |
| Direct +500 | 437/512 | 374/512 | 105/128 | 8/128 |
| Curriculum +500 | 450/512 | 374/512 | 109/128 | 6/128 |
| Original Qwen AR control | 398/512 | — | 125/128 | — |

Both adapted eight-token exports scored 73.05% on new instances. On longer tasks,
their eight-token scores were 6.25% and 4.69%, versus 82.03% and 85.16% at width
one. Original AR achieved 97.66% on the longer cohort. It has different weights
from the adapted exports and is a capability reference, not a weights-matched
architecture intervention.

On longer tasks, direct/curriculum stopped with genuine EOS on 125/122 cases at
width eight and all 128 at width one. Stopping improved over original native's
83 EOS cases without producing useful long answers. EOS success is not a proxy
for task correctness.

## Fixed primary paired comparisons: 512 new instances

Intervals are 98.333% family-stratified bootstrap intervals. Tests are exact
McNemar with Holm across three prespecified contrasts. One training seed was
available per recipe.

| Contrast | Difference, percentage points | Interval, percentage points | Newly correct / lost | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Curriculum8 minus direct8 | 0.00 | [-2.73, +2.73] | 20 / 20 | 1.0 |
| Direct8 minus direct1 | -12.30 | [-15.43, -9.18] | 3 / 66 | 3.71e-16 |
| Curriculum8 minus curriculum1 | -14.84 | [-18.16, -11.52] | 3 / 79 | 1.14e-19 |

There is no demonstrated curriculum benefit. Equal totals conceal forty
discordant instances, and case intervals do not measure training-seed variation.
Do not declare recipe equivalence using a margin selected after these results.
The eight-token feedback penalty is substantial for these fixed exports and task
families. This does not establish an architectural impossibility or a speed claim.

## Failure patterns

All three native exports' eight-token successes on the longer cohort came from
copying a 32-integer sequence: original/direct/curriculum passed 14/8/6 of sixteen.
The adapted exports passed zero of sixteen each for longer sorting, JSON, fields,
operation-chain functions, branches, return lists and clamps at width eight.
Both adapted one-token conditions passed all copying/field tasks and 48/64
functions. Original AR passed all 64 functions; none were unadmitted.

| Longer code outcome | Direct width 1 | Direct width 8 | Curriculum width 1 | Curriculum width 8 |
| --- | ---: | ---: | ---: | ---: |
| Functional pass | 48 | 0 | 48 | 0 |
| Admitted but failed tests | 16 | 12 | 16 | 1 |
| Syntax error | 0 | 38 | 0 | 45 |
| Missing closed block | 0 | 10 | 0 | 18 |
| Unsupported call | 0 | 4 | 0 | 0 |

The sixteen one-token function failures in both adapted exports were all operation
chains. For a prompt asking to add 10, multiply by 69, subtract 350, then reduce
the whole result modulo 79, both generated `(x + 10) * 69 - 350 % 79`. Original AR
generated `((x + 10) * 69 - 350) % 79`. This is a systematic precedence/semantic
error, not a code-admission problem. The constructed gold and all eight expected
outputs were independently verified before model execution.

An exploratory numeric-format check found zero mathematically equal
single-number-literal answers missed solely by strict formatting among the
adapted exports or AR control's 256 arithmetic cases. That narrow robustness
check leaves primary scores unchanged and does not resolve all possible formats.

## Prefix and slot evidence

For 320 new answers whose entire genuine reference fits in one eight-token block,
direct scored 199/320 at width eight versus 247/320 at width one; curriculum scored
201/320 versus 259/320. These eight-token errors arise before feeding back any
generated block history. Long-history mismatch alone cannot explain the problem.

Raw slot summaries have different partial-block denominators. The following
exploratory comparison instead uses the same 448 complete eight-position
reference blocks from the 64 longer non-code tasks, with correct preceding blocks:

| Export | Slot 1 accuracy | Slot 8 accuracy | Slot 1 NLL | Slot 8 NLL |
| --- | ---: | ---: | ---: | ---: |
| Direct +500 | 99.78% | 78.57% | 0.0130 | 0.6393 |
| Curriculum +500 | 99.78% | 75.67% | 0.0118 | 0.8580 |

Later-position errors already occur on correct prefixes. For actually committed
longer non-code positions, mean case generated-prefix minus oracle-prefix NLL
was 3.6363/3.6456 nats for direct/curriculum. After prefix divergence, the
case-averaged gaps were 5.7070/5.0832. Matched-position denominators were
3,629/3,480, with 1,805/2,136 positions following a diverged prefix. These are
reference-continuation counterfactuals conditional on surviving actual EOS,
not semantic error counts or a causal explanation of the first mistake.

Once an incorrect token is committed, later reference NLL can deteriorate without
explaining the initial failure. Exact tasks need more accurate proposals on the
correct path; history robustness alone cannot undo already committed errors.
Alternative correct functions also make reference NLL an imperfect semantic
measure, which is why non-code results and functional tests are separate.

Implementation checks passed: one/eight-token first predictions agreed on all
640 cases for each adapted export; factual and oracle predictions/NLL agreed
exactly on every reference-matching cached history; all oracle-exact trajectories
produced exact greedy references. Both short/long observer preflights per export
left generation unchanged even after changing reference IDs and true length.
There is no measured cache/observer bug explaining these outcomes.

## Engineering evidence and next experiment

The audit verified all 2,560 case hashes and 3,840 generated answers, source/model
identity, actual lengths/EOS, primary paired counts/tests, recorded hierarchy
counts, finite budgets and complete receipts. Retained artifacts were about
25.8 MB. Full validation passed 802 tests (three skipped) and Ruff. The initial
five legacy-inventory failures and their correction remain preserved. Software
checks and authored-gold tests are not model-performance evidence.

Next, run a full **eight-token complete-answer learnability gate on longer tasks**
from the direct +500 parameter export with a fresh optimizer, retaining the native
hierarchy and original frozen codec. The earlier held-in gate used two-token
commitment and shorter answers; it did not establish this stronger property.
Use new, separately grouped training instances and independently verified gold.
Require consecutive scheduled complete-answer/functional passes, fixed finite
work/storage/retry budgets and full recovery. Measure held-out tasks separately
and never use them to declare the held-in gate passed.

If that gate passes, broaden coherent eight-token training coverage and test
generalization with proper controls and fresh confirmation data. If it fails,
inspect per-block correctness, supervision and actual inference geometry before
scaling or changing the architecture. Do not repeat the earlier on-policy KL
recipe merely because post-error prefix NLL grows. The direct recipe supplies a
simpler lower-compute control; it is not a statistically proven superior recipe.
