# EDR-0002 — Matched Block8 copy supervision

- **Status** Completed at the fixed fitting and evaluation endpoints
- **Date** 2026-12-19 UTC
- **Scale** 8 tokens
- **Predecessor** [Audited answer-serialization assay](../experiment_summary.md#block8-answer-serialization-assay)

Astra 6.3 xhigh independently reviewed the finished assay. A separate
Astra 6.3 xhigh planner proposed matched copy training. Both records are
retained with the accepted run snapshot. The predecessor report digest is
`6b01337cb8253ffc4a5b99a6616cf854da3984c7487fad594e3ef40abcec87b5`.

## Evidence and intervention

Compact answers improve native8 macro admission by 3.13 pp against a
25 pp gate. Both adapted modes fail the easy controls in Sudoku and
ConceptARC. Original Qwen can copy and admit legacy ConceptARC answers
without consistently solving its transformations. On language sorting,
native8 completes 12/32 cases and both causal modes complete 31/32.
These observations support teaching the response interface and measuring
whether improvement transfers to ordinary solving prompts. Separate
measurements of format and structural correctness also follow the
evaluation practices in StructEval. [StructEval](https://arxiv.org/abs/2505.20139).

| Candidate | Main question | Cost and decision |
| --- | --- | --- |
| Matched copy supervision | Can both decoding paths learn the same response interface and transfer it to ordinary prompts? | Selected. One shared schedule makes exposure and stopping targets directly comparable. |
| Solver-verified supervision | Can instruction adaptation change solutions once answers are admissible? | Defer pending measured copying and ordinary admission. |
| Joint within-block objective | Can native8 model dependent decisions better given correct prefixes? | Prioritize if causal learns copying and native still fails under correct prior blocks. |

Both arms start from the fixed uniform1000 export and train its existing
Q/V projection matrices in all 36 layers. The joint arm also updates the
entire embedded hierarchy and uses ordinary native CE, 0.1 frozen-code
supervision and 0.1 causal CE. The active causal arm uses unit causal CE
and freezes the hierarchy. Both train on the same ordered answer blocks
and true EOS. Each arm is measured with native8 and causal decoding.
Additional native objective work is reported explicitly.

The Q/V placement is motivated by an established adaptation target in the
LoRA literature. Here the experiment updates the selected matrices directly
and retains normal Qwen weights, exports and sharded recovery. The activation
and optimizer costs are evaluated locally. [LoRA](https://arxiv.org/abs/2106.09685).

## Data and measurements

- Derive legacy copy and one-blank tasks from the 327 admitted training rows
  with disjoint train, development and test roots. Use the same source-backed
  structures and genuine EOS policy as the assay. Deduplicate transformed
  prompt content against held-out copy inputs. Admit whole ARC groups only,
  including all three queries, and require at least 24 ARC training roots.
  Recompute frozen teacher/codec targets for changed prompts. Validate the
  alignment at first, middle and final blocks using true prior prefixes.
- Each arm has 1,000 completed updates with eight views per update. Allocate
  5,000 structured views and 3,000 existing uniform language and code
  rehearsal views, split equally between short and long. Cover every admitted
  structured block once, then supplement first and terminal draws with a
  seeded balanced selection. Seal exact IDs, offsets, slot labels and EOS
  exposure. Batch contexts contain only the prompt and completed prior
  tokens. Current labels and target codes enter loss computation separately.
- Reuse the assay's exact legacy tracking contract on 56 held-out puzzle roots
  and 96 language roots. Evaluate a separately selected held-in copy panel.
  Reuse the unchanged uniform and original Qwen scores at the identical
  contract. The base Qwen whole ordinary legacy scores were 0/8 Sudoku,
  2/8 graph, 0/8 maze and 0/4 ARC. Report strict syntax, genuine EOS,
  whole-root admission, exact copy, legal solutions, code and language
  retention, and correct-prefix and free native8. [Base evaluation register](../base_qwen_baseline.md).
- Gate on 6/8 exact easy controls and 6/8 ordinary admissions independently
  per procedural suite, and 3/4 for whole ARC in each category. Require
  at least +25 pp macro ordinary admission against frozen native8. Allow
  up to five pp deterioration on long, short, sorting, code and language
  EOS for the matching frozen decoding mode, and one pp deterioration on
  native late-slot language oracle accuracy. Report paired whole-root
  counts and uncertainty. This is a one-seed development screen.

## Resource and execution gates

The initializer inventory has 8,250,600,480 weights, 754,974,720 Q/V
parameters and 59,865,120 hierarchy parameters. The joint arm selects
814,839,840 parameters. BF16 weights and active gradients with two FP32
moments require 22.96 GiB before activations. A raw full-weight recovery
with active moments needs 21.44 GiB before shards and metadata.

Keep the 56 GiB GPU allocator and 40 GiB worker cgroup ceilings, zero
worker swap and the independent 12/8 GiB guardian for the guarded feasibility
check. Run a maximum-context update with each arm. Check all 72 projection
gradients and joint hierarchy activity and hash the frozen parameters.
Save full weights and active optimizer, RNG and schedule state. Verify
continuation in a separate process against an uninterrupted continuation
before committing full compute. Check actual allocation, reservation,
available host memory and sharded storage. Validate trusted isolated code
scoring inside the worker service. Run the full software and tensor suite
before GPU work.

Budget one diagnosed resume, at most 1,250 charged fitting updates per arm
including replay, 110 GiB retained training artifacts and 384 GiB aggregate
training writes with recoveries at step 10 and every 250 updates. Retain
at least 30 GB free. Keep failed ledgers and manifests. Successful temporary
recovery payloads can retire after a verified replacement or verified export.
Freeze the precise non-time, preparation, verification and evaluation budgets
from the admitted roster. Use four-hour durable-progress inactivity checks.

## Outcome-dependent actions

| Outcome | Next action |
| --- | --- |
| Both learners copy well and improve ordinary admission with retention intact | Compare verified solving supervision against matched copy supervision. |
| Causal learns copying while native still fails with correct prior blocks | Test a joint within-block prediction change after examining slot and dependency evidence. |
| Both fail on the held-in copy panel | Diagnose target alignment, optimization and active subset capacity. |
| Held-in copying improves while held-out copying remains poor | Expand verified coverage and test transfer to independently held-out roots. |
| Retention or guarded recovery fails | Preserve the attempt and diagnose the tradeoff or operational limit before continuing training. |

The shared start and data let this study compare the supervised factorization
paths at Block8. Publication attribution still needs an independently adapted
original causal arm, a retrained hierarchy ablation, seed replication and
independent roots. Width scaling remains conditional on measured capability
and fresh8/fresh16 feasibility. [Publication design](../block8_publication_comparison.md),
[training-recipe ledger](../training_recipe_ledger.md).

## Target verification correction — 2026-12-19 UTC

The first guarded attempt saved 200 frozen target rows and stopped before
training. A 48-forward diagnostic on one registered row from each suite
reproduced the issue at the middle maze position. With the original BF16
backend, shortening the input changed the code by up to 0.0949, and 18 of
384 channels exceeded the initial tolerance. Forcing math SDPA retained the
discrepancy. The original backend reproduced the three available full-length
caches bit for bit. In both backends, all eight same-length suffix perturbations
left the earlier teacher states and codes bitwise identical. The result is
consistent with sequence-shape dependent floating-point operations.
[PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

The corrected verification checks the absolute `P-1+j` positions against
the cached code at the original geometry. It requires exact invariance to
changing future tokens at that geometry, records shortened-prefix differences,
and checks all four diagnostic rows before continuing target preparation.
The recovery plan retains the initial failed receipt, verifies the 200 cached
rows against the same corpus, teacher and codec, charges prior work against
the original allowances, and reserves the remaining guarded attempt. The
intervention, held-out roster, fixed fitting schedule and evaluation gates
are unchanged.

## Guarded feasibility outcome — 2026-12-19 UTC

The corrected attempt prepared all 1,255 frozen target rows and reused the
200 verified rows. The alignment checks passed on the four selected rows.
The live causal gate updated the selected 72 projection tensors and peaked at
22.82 GiB allocated and 22.88 GiB reserved. The worker's cgroup peak was
23.79 GiB.

The restored step-one model parameters, optimizer and private rounding RNG,
global and sampler RNG, and training state matched their live fingerprints.
The fresh-process step-two fingerprint differed from the uninterrupted step.
The failure receipt contains the combined equality failure. A read-only
independent Astra 6.3 xhigh review confirmed the distinction between exact
state restoration and exact continuation. The study consumed both guarded
attempts and neither 1,000-step arm started. The matched training hypothesis
remains open. [Experiment summary](../experiment_summary.md#block8-copy-supervision-feasibility).

## Operational continuation proof — 2026-12-20 UTC

Two fresh CUDA processes replayed the same restored state with default
settings. Their ordered losses matched and their gradients, model parameters
and optimizer states differed. Enabling deterministic algorithms and the
registered CUDA workspace while keeping automatic attention selection produced
bitwise-identical replays. The comparison establishes repeatability for the
tested policy and inputs. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html).

The separately budgeted warm and fresh proof passed for both arms. The live
state matched before and after save and after restore. Steps two and three
matched on ordered losses, gradients before and after clipping, parameters,
buffers, optimizer moments and RNG. Causal fitting activated 72 projection
tensors. Joint fitting activated 251 tensors and ran all 32 physical hierarchy
updates per native view. The proof used 10 updates and 200 charged calls,
peaking at 24.92 GiB of allocated CUDA memory. The latest observed worker
cgroup peak was 36.00 GiB under its 40 GiB ceiling.

The fitting continuation applies that CUDA policy to both arms and preserves
the existing decoding policy for evaluation. The two arms start separately
from uniform1000, reuse all 1,255 verified targets and retain the same training
schedule and held-out gates. Checkpoint rotation uses the owning training
stage so each arm keeps its latest successful recovery. The evaluation adds
one pinned-Qwen measurement on the 24 new held-in copy prompts and reuses
the exactly matched legacy and language results. The two temporary proof
payloads were retired after their hashes and completed recovery receipts
were verified. The closed attempts and their artifacts remain recorded.

## Fixed endpoint outcome — 2026-12-20 UTC

Both arms completed 1,000 updates. The comparison has 1,176 audited new
passes, including all four puzzle suites, language and code, free decoding,
reference-prefix oracles and the matched pinned Qwen control. Causal-trained
causal decoding passed the easy-copy gate. Joint-trained native8 improved
copying to 23/28 and passed retention. Its ordinary admissions gained one
graph root, and both checkpoints retained their matched ordinary solve
outcomes in both decoding modes. Both training arms missed the ordinary
admission gate. The independent Astra 6.3 xhigh review verified those
outcomes and the location of early ordinary failures.
[Full comparison](../experiment_summary.md#block8-matched-copy-supervision-results).
