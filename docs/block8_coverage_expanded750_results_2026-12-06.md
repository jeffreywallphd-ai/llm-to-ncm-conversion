# Coverage pilot: matched 750-update development check

Expanded coverage reaches 222/256 complete long answers and 95/128 short,
versus matched replay's 207/256 and 88/128. Copying and JSON now reach 32/32
each; sorting reaches its first correct case, 1/32. Improvements since expanded
500 remain small, and one previously correct function regresses. Continue the
fixed 1,000-update endpoint and locked confirmation before selecting the next
experiment or claiming a winning recipe.

Both arms start from the same common650 parameters with fresh optimizers.
Replay uses 16 original long examples; expanded uses 128 fresh long examples.
Both rehearse identical short draws from 512 short training examples. Long
family/start/length, valid labels and EOS exposure are paired. The hierarchy,
teacher, codec, loss, optimizer and inference policy are unchanged. This
compares the declared data policies, including fresh instances and breadth;
it does not isolate a pure dataset-size effect.

| Parameters / additional updates | Long /256 | Long code /128 | Short /128 | Short code /32 |
| --- | ---: | ---: | ---: | ---: |
| Common650, before either arm | 191 | 100 | 44 | 3 |
| Replay 250 | 209 | 124 | 91 | 32 |
| Expanded 250 | 220 | 125 | 94 | 32 |
| Replay 500 | 207 | 124 | 87 | 32 |
| Expanded 500 | 221 | 126 | 93 | 32 |
| Replay 750 | 207 | 125 | 88 | 32 |
| Expanded 750 | 222 | 125 | 95 | 32 |

Expanded minus replay gains 16 long cases and loses one, +5.86 percentage
points with a descriptive paired 95% case interval [3.12, 8.59]. Gains are
four copying, ten JSON, one sorting and one list-function case; the loss is
one chained function. Short retention gains ten/loses three, +5.47 points
[0.78, 10.16]. These family-stratified bootstrap intervals describe repeated
development looks, exclude training-seed variation and do not replace the
registered primary confirmation comparison or select a checkpoint.
Paired effects and case identities (`docs/block8_coverage_paired_dev750_2026-12-06.json`, local artifact).

Long families each contain 32 conversations:

| Family | Replay 750 | Expanded 750 |
| --- | ---: | ---: |
| Sort 16 integers | 0 | 1 |
| Copy 32 integers | 28 | 32 |
| JSON with 16 values | 22 | 32 |
| Eight named fields | 32 | 32 |
| Chained arithmetic function | 32 | 31 |
| Branch function | 31 | 31 |
| List function | 31 | 32 |
| Clamp function | 31 | 31 |

Relative to expanded 500, the incorrect JSON value and one sorting case become
correct, but a chained function now subtracts 68 instead of 688 and passes none
of its eight functional tests. The existing repeated-variable syntax error
(`7 * x x + 603`) and clamp upper-bound substitution (803 instead of 813,
six/eight tests passing) persist. Identical aggregate long-code scores between
the arms conceal a gained list case and lost chain case. Short retention gains
two sorting cases without losses from expanded 500.
Changes since 500 (`docs/block8_coverage_expanded750_changes_2026-12-06.json`, local artifact).

All 32 sorting outputs parse as integer sequences, 24 have the required length,
eight are ascending and two preserve the reference multiset. Only one is fully
correct: ordering and value fidelity remain separate weaknesses. Short reverse
and sum stay 0/8 each; multiplication is 2/8, area 3/8 and sorting 6/8.
Every expanded long and short answer emits genuine EOS, so missing termination
does not explain these failures. Stored isolated code outcomes and secondary
integer parsing preserve all original strict scores; generated Python is never
executed by this analysis.
Error examples and content diagnostics (`docs/block8_coverage_expanded750_errors_2026-12-05.json`, local artifact).

Expanded gains 31 long cases net and 51 short cases versus common650. It remains
one short case below the earlier direct+500 reference (96/128), −0.78 points
with a descriptive interval [−4.71, 3.12], comprising four gains and five losses.
This does not establish equivalence or preservation of every earlier skill.
The registered retention guard remains against common650; the older reference
is an additional practical comparison, not a changed criterion.

Each arm has 750 updates, 6,000 native views, 35,126 valid labels (13,237 short /
21,889 long) and 3,236 EOS anchors. All actual draws, counters and 32 finite gate
gradients per update passed auditing. Expanded window 701–750 label-weighted
text CE is 0.004384 and latent loss 0.570385, versus replay's 0.000869 and
0.545897. Expanded quality improves by only one long/two short cases from 500;
falling sampled training loss does not imply that more updates will reliably
resolve its remaining errors.

![Matched first 750 updates](figures/block8_coverage_paired750_2026-12-06.png)

SVG figure (`docs/figures/block8_coverage_paired750_2026-12-06.svg`, local artifact). Both training
curves stop at 750. Faint lines show individual updates; bold lines use disjoint
50-update means weighted by actual valid labels. Full-answer quality is measured
only at initialization and the scheduled checks; connecting lines guide the eye.
There is one training seed and no confirmation result. Frozen prefixes, artifact
hashes and visual inspection accompany the separately rendered figure; the
training environment is unchanged.

All 384 expanded cases and 768 baseline cases passed contract/hash, decoded-token,
roster, EOS, geometry and aggregate checks. Replay cases were rechecked for the
paired contrast. The new read-only trajectory helper reproduces the previously
published replay 500-to-750 case changes before use on expanded outcomes. No
model, dataset, optimizer, scorer, selection rule or training horizon changed.

Full recovery 700 remains saved; its manifest hash, model/FP32-moment/scheduler/
private-RNG metadata and 1,388 shard lengths passed auditing while present.
Step 750 saves evaluation records. No full payload rehash or real full-8B
restoration is claimed.

Finish the fixed endpoint, compare physical-eight/commit-one and commit-eight
behavior there, and run the locked confirmation comparison. Current evidence
supports limited copying/serialization transfer from expanded coverage. Remaining
sorting, digit substitutions and code regressions still require diagnosis; these
development gains do not establish broad generalization, architectural superiority
or a quality-matched speed advantage.

Evaluation audit (`docs/block8_coverage_expanded_eval750_2026-12-05.json`, local artifact),
training/recovery audit (`docs/block8_coverage_expanded_step750_2026-12-05.json`, local artifact),
[frozen protocol](block8_coverage_pilot.md), [cumulative record](experiment_summary.md).
