# Coverage study: locked confirmation and next experiment

Expanded long-task coverage passes the prespecified single-seed confirmation
gate: 224/256 complete answers versus replay's 210/256, +5.47 percentage points,
with a family-stratified paired 95% case interval [3.12, 8.20]. All 14 discordant
cases favor expanded. The original Qwen AR capability control scores 254/256.
This supports seed replication of the data-policy effect, while sorting remains
a major eight-token weakness. It does not establish seed robustness, broad
instruction quality or an architectural advantage.

Both fixed 1,000-update parameter exports finished before confirmation opened.
The 256 confirmation conversations were excluded from training and development;
each of eight shared task families contributes 32 distinct conversation groups.
Complete correctness requires the declared task score and genuine EOS. Code
uses the same pinned isolated evaluator and eight functional tests per case.

| Model / policy | Confirmation /256 | Long code /128 | Sort /32 | Genuine EOS /256 |
| --- | ---: | ---: | ---: | ---: |
| Replay, physical8/commit8 | 210 | 122 | 0 | 256 |
| Expanded, physical8/commit8 | 224 | 126 | 2 | 256 |
| Original Qwen, causal AR control | 254 | 128 | 30 | 256 |

The original Qwen has different weights and no native hierarchy. It measures
capability on these prompts and scorer, rather than isolating the effect of
the hierarchy or providing a quality-matched speed comparison.

| Confirmation family /32 | Replay | Expanded | Original Qwen AR |
| --- | ---: | ---: | ---: |
| Sort 16 integers | 0 | 2 | 30 |
| Copy 32 integers | 31 | 32 | 32 |
| JSON with 16 values | 25 | 32 | 32 |
| Eight named fields | 32 | 32 | 32 |
| Chained arithmetic function | 30 | 32 | 32 |
| Branch function | 32 | 32 | 32 |
| List function | 32 | 32 | 32 |
| Clamp function | 28 | 30 | 32 |

Expanded gains one copying, seven JSON, two chain, two clamp and two sorting
cases without losses. Its remaining confirmation failures are 30 sorting and
two clamp cases. The aggregate 30-case gap to original AR consists of 28 sorting
and two clamp cases. All answers terminate with genuine EOS, so truncation does
not explain the differences.

The registered gate requires an expanded-minus-replay effect of at least five
points, a positive lower case-interval endpoint and expanded short-retention
lower endpoint at least −5 points relative to common650. Expanded short retention
is 95/128 versus common650's 44/128, +39.84 points [35.16, 44.53], with 51 gains
and no losses. All three gate conditions pass. The machine-readable conclusion
is `promising_for_seed_replication: true`, with `automatic_winner: null`.
The older direct+500 short reference is 96/128; preserving every earlier skill
has not been established.

Development and confirmation agree on a limited copying/serialization benefit.
Development commit8 scores were replay207/256 and expanded221/256, with expanded
sorting1/32. The same expanded weights scored247/256 and sorting25/32 when only
one token was committed per physical-eight proposal. All32 hierarchy updates
still ran. Prefix refresh and work change together, so that diagnostic does not
identify a particular layer or causal mechanism. Earlier correct-prefix probes
also found later-slot weaknesses, so repeating an identical probe on an older
checkpoint would add little. The next test should address the unmeasured
training-randomness sensitivity before a major recipe or architecture decision.
[Endpoint diagnostics and graphs](block8_coverage_expanded1000_results_2026-12-06.md).

## Next experiment: paired seed replication

Implement two additional paired replications, giving three seed pairs including
this completed study. Start each arm from the same verified common650 parameter
export with a fresh optimizer. Keep the original teacher/codec, all36 backbone
layers, all32 native hierarchy updates, all16 latent losses, objective, learning
rate schedule, physical8/commit8 training and fixed1,000-update endpoint.

Keep the corpus and complete1,000-update draw bank fixed. Each new seed shuffles
the same bank of paired update units and uses a distinct global/private optimizer
rounding RNG seed; both arms within a pair share those seeds and the shuffle.
This preserves exactly46,843 labels,4,313 EOS anchors and8,000 native views per
arm, including identical per-position visit totals, while varying training order
and stochastic rounding. It measures variability conditional on this fixed
initialization, corpus and draw bank, not arbitrary pretraining or dataset-seed
variability. New seed/rounding streams and their immutable plans must be fixed
before any model work.

Report each seed's paired effect, short retention, code and sorting results,
then the mean/range across all three seed pairs. Do not count repeated cases
across seeds as independent new conversations or infer a reliable seed-level
confidence interval from three seeds. The former confirmation set becomes an
explicit frozen replication test; it is already observed and must not be called
untouched. Retain fixed endpoints regardless of interim scores. Record the
commit1/commit8 endpoint gap in each replication to see whether the coordination
weakness also repeats.

Two additional pairs are a bounded pilot choice, not a universal required seed
count. The motivation is that one stochastic run can misrepresent a model
comparison, and experimental cost/selection procedures should be reported.
[Reimers and Gurevych, 2017](https://aclanthology.org/D17-1035/),
[Dodge et al., 2019](https://aclanthology.org/D19-1224/).
Three seeds remain limited evidence. Broader tasks and a protected evaluation
set are needed before a major scaling or quality claim.

Each child study must retain finite work/source/label/canvas/storage/write/retry
caps and the four-hour durable-inactivity guard. The enclosing launcher needs a
finite bound on both seed pairs and their aggregate work/storage/writes/controller
retries. Source snapshots, resolved settings, sharded model/moment/scheduler/RNG
recovery and full pytest/Ruff validation must pass before launch. No codec or
generator downloads are required. Verified successful exports may retire optimizer
payloads according to the declared policy; failed attempts remain preserved.

## Final audit

The completed study has ten successful attempts and no failed model attempts.
All768 locked confirmation/control cases passed hash, contract, roster,
decoded-token, EOS, recorded geometry and aggregate checks. Native confirmation
fingerprints match the fixed exported endpoints. The original AR records a
pinned-asset/config capability control with runtime frozen-state checks; it does
not emit a full live parameter fingerprint, and this audit does not invent one.
Recomputation reproduces the registered paired effect and retention decision.

All135 frozen source hashes, result/receipt lineage, closed work ledgers and
aggregate caps pass. Actual work is192,819 charged units,16,392,683 source
positions,704,763 answer positions and592,397 canvas positions. Cumulative logical
writes are1.848525TB, below2.5TB; observed retained study storage is33.214GB,
below280GB. Work units are not GPU FLOPs. Successful parameter exports remain
available; optimizer payloads were retired after verification as prescribed.

A new read-only audit initially assumed that full8 generation records contained
an optional `commit_tokens` field. The validator was corrected to check the
existing scored-row/contract geometry; the failed validator and its error are
preserved. Model source, data, scores and outcomes were not altered. All required
model-code validation remains821 passing tests,3 optional CUDA skips and clean
Ruff from before this study; the next implementation requires fresh validation.

Complete-study audit (`docs/block8_coverage_study_final_audit_2026-12-06.json`, local artifact),
replay confirmation audit (`docs/block8_coverage_confirmation_replay_audit_2026-12-06.json`, local artifact),
expanded confirmation audit (`docs/block8_coverage_confirmation_expanded_audit_2026-12-06.json`, local artifact),
original AR audit (`docs/block8_coverage_confirmation_teacher_ar_audit_2026-12-06.json`, local artifact),
[cumulative experimental record](experiment_summary.md).
