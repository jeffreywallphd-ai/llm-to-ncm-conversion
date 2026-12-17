# Full-eight-token long-answer learnability: final results

December 5, 2026. The prespecified gate passed at **650 completed updates**,
following qualifying checks at600 and650. Training stopped under the original
early-stop rule, before its800-update maximum. All targets, training and report
jobs completed. The hierarchy and decoding architecture stayed unchanged.

| Model observation | Held-in complete /16 | Dev complete /16 | Held-in functional code /8 | Dev functional code /8 | Genuine EOS, train/dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct+500 initialization | 1 | 1 | 0 | 0 | 15/16,16/16 |
| Selected update650 | 16 | 14 | 8 | 8 | 16/16,16/16 |

All final correct answers also match their reference token sequence. The two dev
failures are sorting tasks; every other family passes both dev instances. This
establishes held-in complete long-answer learnability at full8 commitment and
some transfer to separately grouped parameters. Evidence remains limited to16
training and16 dev examples of shared templates/families and one training seed.
Broad instruction quality, an optimal recipe, architecture superiority, semantic
latent concepts and quality-matched speed remain unmeasured.

## Training and selection

The experiment warm-started **parameters** from direct+500, itself a continuation
of the original20000-step model. It created a fresh optimizer and schedule. It
preserved Qwen3-8B, all36 layers, four initial queries, latent width384, all32
physical hierarchy updates and all16 cumulative latent losses per native block.
Generation commits8 tokens from an8-position canvas per traversal. It uses no
drafter, correction model or output repair.

The32 new tasks exclude all1280 earlier algorithmic groups/parameter keys. Each
split contains two examples per eight longer/compositional families. References
include genuine EOS and span37–96 token positions; prompts are at most123 tokens.
Whole groups stay together. The original teacher, codec and normalization scales
remain frozen. True labels/masks, future tokens and target codes remain outside
the native prompt-and-committed-prefix forward API.

Each update samples four reference blocks, including a terminal-block anchor.
The objective is text CE +0.1 scaled cumulative latent loss +0.1 causal text CE,
normalized by actual supervised positions. Peak backbone/new-module rates are
1e-5/1e-4, with20 warmup updates, cosine minimum ratio0.1, gradient clipping1.0
and weight decay0.01. Inference uses a fixed128-token cap and genuine EOS.

At650, completed work includes **2600 native training views,17988 supervised
positions and968 terminal-anchor exposures** over851 unique training positions.
The last50-update label-weighted text CE is1.7609409e-05;
the corresponding scaled latent loss is0.587044.
These are sampled reference-prefix training losses, distinct from full greedy
answer correctness. The final single minibatch has text CE1.45435e-6 and latent
loss0.42736, illustrating why individual step values should not summarize fit.

Selection required at least15/16 held-in complete answers, **all8 functional code
cases including genuine EOS**, on **two consecutive scheduled checks**. Dev never
selected a checkpoint. At550,15/16 held-in answers was insufficient because only
7/8 functions passed. At600 the first full check qualified;650 confirmed it.

The export's legacy `selection_loss=0.0` field is a format placeholder, not a
measured validation loss. Its explicit selection rule and the verified history
define selection. Preserve this immutable metadata; subsequent fixed-endpoint
exports should use a clearly scoped measured value or null rather than a dummy
measurement.

## Evolution and remaining errors

| Update | Train correct/16 | Dev correct/16 | Train complete code/8 | Dev complete code/8 | EOS train/dev | This check qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1 | 1 | 0 | 0 | 15 / 16 | no |
| 50 | 2 | 2 | 2 | 2 | 8 / 7 | no |
| 100 | 5 | 1 | 3 | 0 | 16 / 15 | no |
| 150 | 0 | 3 | 0 | 0 | 16 / 14 | no |
| 200 | 5 | 4 | 3 | 2 | 14 / 14 | no |
| 250 | 10 | 8 | 4 | 4 | 15 / 15 | no |
| 300 | 11 | 8 | 8 | 6 | 16 / 16 | no |
| 350 | 9 | 10 | 7 | 6 | 16 / 16 | no |
| 400 | 12 | 11 | 6 | 6 | 16 / 15 | no |
| 450 | 12 | 11 | 6 | 6 | 16 / 16 | no |
| 500 | 14 | 12 | 6 | 6 | 16 / 16 | no |
| 550 | 15 | 12 | 7 | 6 | 16 / 16 | no |
| 600 | 16 | 14 | 8 | 8 | 16 / 16 | yes |
| 650 | 16 | 14 | 8 | 8 | 16 / 16 | yes |

Code success was not monotonic:8/8 held-in functions at300 fell to6/8 at400–500.
Clamp functions initially developed indentation, conditional/return and numerical
errors. At500 their error blocks had10/9 supervised visits; these observations
did not identify a software defect or justify changing the frozen schedule.
Later training resolved both held-in and dev clamp functions. The consecutive
check rule protected against accepting a temporary success.

All five held-in failures at300 first differed in slots6–8, including two initial
copy-block failures. Those failures later resolved. This supports investigation
of later-slot prediction and coverage; it does not establish a universal causal
explanation. The earlier transfer diagnostic already showed correct-prefix
later-slot errors alongside deterioration after generated-prefix divergence.

| Family at650 | Held-in complete | Dev complete |
| --- | ---: | ---: |
| sort16 | 2/2 | 0/2 |
| copy32 | 2/2 | 2/2 |
| json16 | 2/2 | 2/2 |
| fields8 | 2/2 | 2/2 |
| code_chain | 2/2 | 2/2 |
| code_branch | 2/2 | 2/2 |
| code_list | 2/2 | 2/2 |
| code_clamp | 2/2 | 2/2 |

Sorting fits the two training instances but fails both new dev instances. That
pattern identifies a generalization need after successful memorization. Larger,
parameter-diverse data and proper retention controls are more informative next
steps than changing the hierarchy or extending this already-completed gate.

![Training and complete-answer outcomes](figures/block8_long_gate_2026-12-05.png)

The figure repeats the same16+16 cases at each check. Loss curves show raw update
values and50-update label-weighted means. Their variation reflects sampled block
composition as well as changing weights. No curve or case interval represents
training-seed uncertainty. Vector figure (`docs/figures/block8_long_gate_2026-12-05.svg`, local artifact).

## Integrity, recovery and resource observations

The corrected source is `84ceefc5aef5d302e11615ccf8b64ac0d4d9b2552ed344fb387c218c38c950c4`. Final software validation
passed811 tests with3 optional CUDA skips and clean Ruff. The real650-update GPU
run supplies separate evidence of actual full-model execution. All650 planned
draws, label/EOS exposures, finite recorded losses/gradients and32 gate-gradient
entries per step were audited. All448 raw evaluation cases were checked for
identity, EOS, scoring aggregates and the original stopping rule. Every function
runs only in the pinned resource-limited Bubblewrap namespace; generated Python
was never executed on the host.

The initial attempt completed targets but stopped before update0: generic
admission reserved297GB for three recoveries/three exports against a200GB cap.
Its plan, source and failure remain preserved. The separate corrected plan kept
the data, optimization, stopping rule and budgets identical, admitted the actual
two-recovery/one-export staging policy (181.58GB), and retained the50GB free-disk
reserve. Frozen target tensors at all1705 positions matched the first preparation
exactly. The source/AST audit limited the correction to operational admission.

Full sharded recoveries protected active training. The final650 recovery encoded
the two qualifying checks and full optimizer/scheduler/RNG state. Following the
prespecified successful-export policy, its optimizer payloads were retired only
after verifying the final parameter export. All329 exported weight shards
(16501813920 payload bytes) and tokenizer
files were independently rehashed. The retained export supports **parameter warm
starts with a fresh optimizer**, not exact continuation of retired AdamW moments.

The gate attempt took19501 seconds (about5h25m), including evaluation/checkpoint
I/O. It is not an isolated throughput measurement. Protocol write ledgers charge
676669163835 bytes, below the2.5TB phase allowance; observed retained content was
16543028261 bytes before derived report figures. Work ledgers remained within all
finite non-time caps, with settled receipts. Clock enforcement stayed disabled;
four-hour durable-progress inactivity monitoring remained enabled. Ledger work
units and elapsed time should not be interpreted as GPU FLOPs or a speedup.

Plotting dependencies were installed separately under `/tmp` after the model
run; the model-training environment was not changed. The first figure attempt
lacked Matplotlib and was rerun successfully in that isolated plotting setup.

## Next controlled question

Use the successful650 **parameter** checkpoint as a common warm start and reset
the optimizer identically in both arms. Compare expanded long-task parameter
coverage against replay of the16 learned examples, with identical short-task
replay and matched valid labels/EOS/block geometry. Add larger new development
and untouched confirmation cohorts, and measure short-task retention. Freeze a
fixed training endpoint and compare final exports, rather than selecting by dev.
This tests data coverage while retaining the demonstrated hierarchy.

Maintaining coherent block supervision is motivated by [Blockwise SFT](https://arxiv.org/abs/2508.19529),
which studied diffusion models with a different architecture. [NAR data-complexity
research](https://arxiv.org/abs/1911.02727) motivates explicit controls for target
variability. Neither paper validates this native architecture or its chosen
hyperparameters; the proposed coverage comparison is an inference from this
project's measured train/dev gap. One trained seed per arm will remain a pilot;
promising findings need seed replication before a major recipe claim.

Protocol: [full8 gate](block8_long_gate.md). Audits:
closure (`docs/block8_long8_final_audit_2026-12-05.json`, local artifact),
all650 updates/export (`docs/block8_long8_step650_observation_2026-12-05.json`, local artifact),
startup correction (`docs/block8_long8_startup_recovery_audit_2026-12-05.json`, local artifact).
All prior results and decisions remain in the
[living experimental summary](experiment_summary.md).
