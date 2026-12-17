# Two-arm Block8 pilot results — 2026-12-01

Both arms completed 500 additional optimizer updates from the same step-20,000
export. Preparation, initial evaluation, both training arms, all milestone/final
evaluations and comparison completed. The training stages had no failed attempts.
Two preparation attempts were deliberately interrupted for reviewed batching,
scalar-validation and durability corrections; their artifacts remain preserved.

The implementation passed 631 CPU tests (three skipped) and Ruff. The real-data
audit checked all 2,048 FP32 target tensors, verified that all 1,024 control targets
were bit-identical to the original cache, and confirmed distinct training groups
and prompts, development-group separation and genuine distilled EOS. The initial
model reproduced all twelve prior diagnostic token prefixes exactly.

## Fixed-budget results

All columns use the same 64 development prompts and 1,024-token generation cap.
The locked test set was unused. Smaller values are preferable for reference CE
and long identical-token runs. EOS completion alone does not establish correctness.

| Diagnostic | Original step 20,000 | Control +500 | Distilled +500 |
| --- | ---: | ---: | ---: |
| Mean fixed-reference-view CE | 2.3172 | 2.3402 | 2.6216 |
| Scalar reference agreement | 0/15 | 0/15 | 0/15 |
| Python-syntax-scored outputs passing | 0/8 | 0/8 | 0/8 |
| Outputs with an identical-token run of at least 32 | 30/64 | 27/64 | 44/64 |
| EOS completions | 25/64 | 25/64 | 13/64 |
| Censored at generation cap | 39/64 | 39/64 | 51/64 |
| Median longest identical-token run | 9 | 7 | 975 |

Control removed ten baseline long-run cases and introduced seven. Distilled
removed five and introduced nineteen. These are mixed paired changes for control
and a substantial observed regression for distilled. Neither arm improved the
measured scalar-reference score. Inspecting outputs also showed visibly damaged
language, including repeated words and punctuation, rather than merely a scorer
rejecting fluent alternate phrasings.

The declared development proxy selected control's update-500 export. No distilled
milestone beat the initial selection key, so its selected export remains the
original step-20,000 model. Its fixed update-500 export was still saved and
compared, as specified before training. Preserve both final exports and all
observed reports; selection does not overwrite the fixed-budget comparison.

## Training signal and exposure

Each arm completed exactly 8,000 parent/block draws, reached all 1,024 parents,
and used identical parent and relative-offset draws. Native supervised answer
positions, including repeated positions, totaled 60,776 for control and 61,735
for distilled. Unique block views were 5,890 and 6,372 respectively. Five hundred
updates are a limited adaptation pilot, not a full conversion training budget.

Within-arm mean native training CE fell from 1.6800 in the first 50 updates to
1.5059 in the final 50 for control, and from 2.6466 to 1.6633 for distilled. The
arms train on different answers, so their training losses cannot independently
rank output quality. Distilled reference CE worsened at every measured milestone:
2.3988, 2.5532, 2.5982, 2.6135 and 2.6216 at updates 100 through 500.

The data intervention also changed answer lengths: 142,769 original-answer
positions versus 169,086 distilled-answer positions in the prepared corpus.
Under the common relative-block sampler, terminal-block draws were 846 for
control and 610 for distilled. Thus equal parent draws did not equalize EOS
supervision or answer coverage. This measured difference is a candidate
contributor to the termination regression; the experiment does not isolate its
causal role.

Each full training stage, including its evaluations and exports, took about
6 hours 51 minutes for control and 6 hours 57 minutes for distilled. These are
local observations on this Spark run, not comparisons against an AR implementation
or evidence of an inference speedup.

## Hierarchy diagnostics and interpretation

On the common sixteen-parent first/last-prefix probe, late-contribution changes
remained small, with paired bootstrap intervals crossing zero. Suppressing early
bridge additions in the distilled final model reduced reference CE by about
0.119, with an interval of [-0.215, -0.034]. This is a diagnostic of contribution
dependence on these reference prefixes. It does not prove semantic concepts,
identify the cause of rollout collapse, or establish that disabling a component
would improve full generation.

The observed recipe did not solve the generation failure. Improving training
loss while worsening development CE, EOS behavior and repetition argues for
investigating objectives, training/inference conditions and supervision coverage
before committing to a longer continuation with the same distilled recipe. This
pilot does not establish the architecture's eventual potential or rule out
improvement with a better training procedure.

One paired seed, 64 development prompts, 15 scalar-scored references and eight
Python-syntax-scored references support limited conclusions. Reference answers
were not independently proved. Generated Python was never executed, functional
code correctness remains unmeasured, and free-form semantic quality was not
systematically graded.

See machine-readable observations (`docs/block8_two_arm_pilot_observations_2026-12-01.json`, local artifact),
software/data validation (`docs/block8_two_arm_pilot_validation_2026-11-30.json`, local artifact) and
[the predeclared workflow contract](block8_two_arm_pilot.md). Run artifacts are in
`runs/block8_two_arm_pilot/20261130-from-step20000`; its `status.json` links the
sealed comparison and both final export records.
