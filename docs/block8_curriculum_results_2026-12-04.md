# Complete-answer gate and curriculum: final results

Both fixed 500-update arms completed. The hierarchy learned these narrow complete
tasks, including functional code, but this curriculum did not demonstrate an
advantage over direct eight-token training. Neither recipe has established broad
language quality or an inference speedup.

Run: `runs/block8_curriculum/20261203-complete-answer`.
[Frozen protocol](block8_curriculum.md),
recovery record (`docs/block8_curriculum_recovery_2026-12-04.json`, local artifact),
final artifact audit (`docs/block8_curriculum_final_audit_2026-12-04.json`, local artifact).
The authoritative comparison is `results-compare.json` in the run directory.

## Fixed final evaluation

Every cell uses the same 128 synthetic dev instances, eight from each of sixteen
families. Complete correctness requires the independently constructed task answer
and genuine EOS. Function answers must satisfy the requested format and pass all
eight isolated tests. Committing fewer tokens still computes all eight native
slots and all 32 hierarchy updates.

| Model | Width 1 | Width 2 | Width 4 | Width 8 | Width-8 code |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original step 20,000 | 57/128 | 40/128 | 36/128 | 34/128 | 0/32 |
| Direct +500 | 115/128 | 103/128 | 99/128 | 96/128 | 32/32 |
| Curriculum +500 | 114/128 | 101/128 | 94/128 | 91/128 | 32/32 |

At width eight, direct and curriculum achieved 75.0% and 71.1% complete
correctness. Both stopped with genuine EOS on all 128 cases at every width, with
zero identical runs or short-period repetitions spanning 32 tokens. The original
width-eight condition had 124 EOS stops and four such repetition cases. Original
code outputs were all unadmitted; both trained exports' 32 code outputs were
admitted and passed at every width. These functions belong to four simple shared
families; this is not general code-generation accuracy.

## Prespecified paired contrasts

Differences are curriculum minus direct. Intervals are 98.333% family-stratified
bootstrap intervals; exact paired McNemar tests use Holm adjustment across the
three primary widths. One seed was trained per recipe.

| Width | Difference, percentage points | Interval, percentage points | Newly correct / lost | Holm p |
| --- | ---: | ---: | ---: | ---: |
| 2 | -1.56 | [-5.47, +1.56] | 1 / 3 | 0.625 |
| 4 | -3.91 | [-9.38, +1.56] | 2 / 7 | 0.375 |
| 8 | -3.91 | [-8.59, 0.00] | 1 / 6 | 0.375 |

There is no demonstrated curriculum benefit. These observations also do not
establish practical equivalence or a statistically confirmed direct-training
advantage. More evaluation instances can reduce task-sampling uncertainty, but
cannot measure training-seed variation. The simpler direct recipe is a useful
control for follow-ups, rather than a conclusively superior architecture or recipe.

## Remaining failure patterns

| Family | Direct width 1 / 8 | Curriculum width 1 / 8 |
| --- | ---: | ---: |
| Multiply | 7/8 / 3/8 | 8/8 / 2/8 |
| Rectangle area | 8/8 / 4/8 | 8/8 / 2/8 |
| Inclusive integer sum | 2/8 / 0/8 | 1/8 / 0/8 |
| Reverse seven characters | 4/8 / 1/8 | 2/8 / 0/8 |
| Sort four integers | 8/8 / 3/8 | 8/8 / 2/8 |

Addition, subtraction, all four code families, compact JSON and selecting the
larger integer were correct on all eight instances at every width for both
trained arms. The audit contains every family's counts, including other partial
failures; the table above highlights diagnostic patterns rather than replacing
the complete results.

Some failures survive one-token feedback, especially inclusive sums and character
reversal, so eight-token commitment cannot explain every error. Multiplication,
area and sorting show larger deterioration when committing eight tokens. These
observations motivate separating correct-prefix prediction from rollout effects.
They do not yet identify whether the cause is data coverage, calculation ability,
later-slot modeling, prefix handling or interacting factors.

## Training and operational evidence

Both arms began from identical original step-20,000 parameters with fresh
optimizers. All 500 recorded draw lists, absolute supervised positions and EOS
anchors matched: 8,842 supervised positions and 1,652 terminal anchors per arm.
The direct arm used 2,000 native training views; curriculum used 3,402, or about
1.70 times as many. Equal label exposure did not imply equal computation. Attempt
elapsed times, including evaluation and checkpoint/export I/O, were approximately
4.22 hours and 4.74 hours; they are not isolated training-throughput measurements.
All recorded losses and gradient norms were finite.

The two-token held-in gate passed on consecutive scheduled updates 75 and 100,
with 16/16 complete answers and all four functions passing. Gate parameters were
not used to initialize either comparison arm. The bookkeeping failure and exact
step-50 recovery are documented separately. All 49 replayed recorded updates
51–99 matched, as did the full parameter fingerprint at update 75. The failed
attempt and its full recovery remain preserved.

The final audit verified 1,536 raw final case hashes and recomputed label/EOS
checks, paired exposure and phase boundaries. Separate bounded read-only audits
verified all 329 weight shards and tokenizer hashes for each completed export.
The race correction passed 790 software tests, with three skipped, and Ruff.
Software checks establish implementation behavior, not task performance.

Successful-stage optimizer recoveries were retired according to the frozen
retention policy after exports were sealed. Continuing these completed exports
would be a weight warm start with a fresh optimizer, not exact AdamW continuation.

## Next decision

Before spending another long training run, freeze a diagnostic experiment with
new semantic instances, longer/compositional answers, an original Qwen AR control,
and oracle-prefix versus free-running native predictions. Keep all hierarchy
updates and the codec unchanged. This should distinguish weak underlying task
performance from errors introduced by later slots or generated prefixes, and
test how far the narrow gains transfer.

Primary research motivates this measurement, rather than proving its outcome:
[Blockwise SFT](https://arxiv.org/abs/2508.19529) studies matching block supervision
to decoding in diffusion models; [He et al.](https://aclanthology.org/2021.emnlp-main.415/)
measure prefix effects rather than assuming exposure bias dominates; and
[Madaan et al.](https://arxiv.org/abs/2406.10229) emphasize benchmark and seed
variance. Those architectures, tasks and findings are distinct from this native
hierarchical model. Broader confirmations and training-seed replication remain
necessary before a major recipe or scaling decision.
