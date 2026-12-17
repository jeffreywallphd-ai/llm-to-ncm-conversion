# Separate structured-reasoning evaluation workflow

This workflow prepares real task-related data and compares frozen models on four
suites: **9x9 Sudoku, directed-graph reachability/search, mazes/path planning and
ConceptARC**. It is separate from the current latent-weight study. Nothing in that
study's source snapshot, configuration, examples, targets, checkpoints or result
selection is changed or consumed by the new data preparation.

The implementation is in `src/ncm_lab/block8/structured_eval`; the launcher is
`scripts/run_block8_structured_eval.py`. All commands default to planning only.
There is no training or weight-download action. A new matched task-adaptation
experiment can use the exported training data after the current study closes.

As of2026-12-11 the latent-weight study has closed. Actual tokenizer admission is
sealed in `runs/block8_structured_eval/reference-plan-20261211/plan.json` for all
seven required profiles. Five whole ConceptARC roots exceed context limits:
three train and two test, leaving45/24/86 train/dev/test task roots, with all three
queries retained per admitted root. Other suites retain their full planned roots.
Generation caps are200/128/136/840 for Sudoku/graph/maze/ConceptARC. This is an
explicit ConceptARC subset, not coverage of every official task.

No real structured model inference has started. Full adoption pytest is running;
the first attempt hit a concurrent temporary-file rename during storage counting.
The original policy/failure remain, the three-test runner regression check and
focused Ruff pass, and the corrected retry consumes its existing final full-suite
attempt. Full Ruff and the actual tiny-Qwen tensor gate still precede acceptance.

## What is measured

| Suite | Primary score | Additional observations |
| --- | --- | --- |
| Sudoku | Entire valid9x9 solution, unchanged clues and genuine EOS | Missing-cell accuracy; clue/row/column/box/format failures; EOS/truncation |
| Graph search | Correct reachable option and genuine EOS | Depth/branching transfer; balanced answer positions and unreachable distractors |
| Maze | Legal path reaches the goal with genuine EOS | Optimality and excess path length; illegal move location; alternative valid paths accepted |
| ConceptARC | All three test grids for one task are exact, including dimensions, and reach genuine EOS | Concept-group/transfer strata; query errors; explicit context-admitted subset |

Two Sudoku copying/one-blank admission cases derive from a development root.
They are reported separately and never count toward primary puzzle success.
The corpus contains9x9 Sudoku; any future4x4 case would be sanity-only. Graph coloring
remains a documented future alternative, not an omitted fifth required suite.

Trusted validators parse strings as data; they never execute generated programs.
Python code continuity checks elsewhere still use the pinned isolated harness.
There is no grammar mask, clue overwrite, hidden solver repair, reranking, CoT or
search in the primary model comparison. A future assisted condition needs its own
frozen policy and resource ledger.

## Data and splits

The default config is `configs/evaluation/block8_structured_next.json`:

- Each owned procedural suite requests64 training,16 development and64 test
  roots. Tests split evenly between in-distribution and transfer roots. Sudoku
  training/development uses40/35 clues, with30-clue transfer tests; graph training
  uses depths2–4 and transfer depths6/8; mazes use9/13-size training and17-size
  transfer. All Sudoku references receive bounded exact uniqueness checks.
- Graphs have directed convergence, so undirected connected-component lookup does
  not suffice. Answer positions are balanced globally and within difficulty
  strata to within one item, using frozen random ordering. Graph identity is
  determined before vertex renaming and is shared across queries.
- Official ConceptARC is pinned at commit
  `0e67da6af879e4bad3d7cd3c196e8d551b445725`. The shipped pin lists all160 task
  blobs and the MIT notice. Acquisition verifies Git object hashes and freezes
  SHA256 for every cached file. Four lexicographically selected concept groups
  are held out entirely; other groups use4/2/4 train/dev/test task roots. Every
  root retains all three test inputs and its original1–5 demonstrations.
- Augmentation is not performed. Sudoku roots conservatively group source
  solutions, digit renaming and D4 symmetries; maze roots group source topology
  and D4. Arbitrary graph isomorphism and full Sudoku band/stack equivalence are
  **not certified**. This is not represented as a full mathematical orbit split.
- ConceptARC is public data; unknown backbone pretraining exposure remains
  unknown. The inherited checkpoint's current algorithmic training does not make
  it project-trained on these new task families.

Data preparation publishes an immutable `dataset.json`, raw training-only
`training.json`, and a manifest bound to a completed preparation owner. All
related queries/descendants keep the same split. Labels, reference token counts,
masks and targets remain outside the generator's prompt-only forward API.

## Prepare or recover the data

Run these examples from the repository root. The checked-in configuration uses
repository-relative paths for the local assets, settings and checkpoint manifests.
For a separate asset checkout, copy the configuration to an ignored local path
and supply the correct locations while preserving the manifest hashes. If the
verified cache and `prepared-20261210-r2/manifest.json` are available, proceed
directly to `plan` for that frozen dataset. The preparation invocation below
documents the completed run. An adapter-only fix followed its producer snapshot;
rerunning preparation against changed producer source rejects the immutable
identity. No repeated preparation is needed to consume its frozen manifest.
Preparing a new dataset requires a separately declared output/config/phase.
The config carries the initial failed preparation receipt into its two-attempt
allowance; changing outputs cannot buy a free retry.

The completed dataset has914 records on592 roots:240 training,72 development
and280 test roots. ConceptARC contributes48/24/88 train/dev/test roots, retaining
all three queries per task. The complete data audit and pending endpoint
readiness are recorded in
`runs/block8_structured_eval/data-audit-20261210/audit.json`. This is data
preparation coverage; actual-tokenizer/context admission is still pending.

```bash
./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  acquire --config ./configs/evaluation/block8_structured_next.json \
  --pin ./configs/evaluation/structured_conceptarc_pin.json \
  --output ./runs/block8_structured_eval/assets/conceptarc-0e67da6af879 \
  --execute

./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  prepare --config ./configs/evaluation/block8_structured_next.json \
  --cache ./runs/block8_structured_eval/assets/conceptarc-0e67da6af879/manifest.json \
  --output ./runs/block8_structured_eval/prepared-20261210-r2 \
  --execute
```

Healthy cached files are reused after hash checks. Corruption fails closed and is
preserved; it is not overwritten with a download or a fixture. Use a separately
declared replacement cache after investigating corruption. The `pin` action is
an explicit bounded metadata acquisition for rebuilding the shipped pin; it is
never performed implicitly during planning/install.

## Freeze actual tokenizer admission and required model profiles

The next comparison requires all four real model identities:

1. Original pinned non-thinking Qwen3-8B, ordinary causal AR.
2. Common-initial a7cb export, native8 and same-weights causal AR.
3. Completed fixed1000 current-latent0.1 export, both paths.
4. Completed fixed1000 low-latent0.01 export, both paths.

Every adapted profile binds its closed owner, immutable parent plan, fixed
endpoint export and final measured fingerprint. Missing/running studies yield
`pending` (exit3), not a substituted checkpoint. No partial/favorable state is
selected. A different profile can be added only by explicitly changing a future
config and sealing a new comparison plan.

```bash
./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  plan --config ./configs/evaluation/block8_structured_next.json \
  --dataset ./runs/block8_structured_eval/prepared-20261210-r2/manifest.json \
  --output ./runs/block8_structured_eval/next-plan \
  --execute
```

This readiness check resolves all required closed profiles before importing a
tokenizer. Once ready, explicit execution loads only the cached tokenizer and
seals actual prompt/reference/EOS IDs. One rounded generation horizon per suite
is derived from actual reference lengths plus a declared margin, and is shared
by all examples/models in that suite. There is no per-instance gold-length
stopping. Whole roots are excluded prospectively when the token/context limits
cannot admit them. If any required suite/split becomes empty, planning fails.
ConceptARC exclusions and concept/split counts remain visible in
`tokenization.json`; no partial three-query task is retained.

Tokenization requires a separate CPU allowance and is deliberately deferred while
the active8B UMA run occupies memory. Data/scorers are canvas-independent; the
real inference adapter currently validates physical8/commit8/all32 and rejects
pretending an8-trained checkpoint supports16 or larger blocks.

## Adoption checks before any real model evaluation

Full repository pytest/Ruff and the actual tiny-Qwen adapter/loader tensor gate
remain required. Run them only when the current GPU workflow is idle. The new
validation launcher captures commands, source identity, logs, resource use,
failures and prior phase consumption; it never resets the exhausted older
optional validation phase.

```bash
# Run each component separately on the actual host, after GPU work is idle.
./.venv/bin/python \
  ./scripts/validate_block8_structured_eval.py \
  --component full_pytest \
  --output ./runs/block8_structured_eval/adoption-validation \
  --prior-phase ./runs/block8_structured_eval/validation-final-20261210 --execute
./.venv/bin/python \
  ./scripts/validate_block8_structured_eval.py \
  --component ruff \
  --output ./runs/block8_structured_eval/adoption-validation \
  --prior-phase ./runs/block8_structured_eval/validation-final-20261210 --execute
./.venv/bin/python \
  ./scripts/validate_block8_structured_eval.py \
  --component tensor_integration \
  --output ./runs/block8_structured_eval/adoption-validation \
  --prior-phase ./runs/block8_structured_eval/validation-final-20261210 --execute
```

The tensor component sets `NCM_STRUCTURED_TENSOR_TESTS=1` and runs actual tiny
Qwen tensors through original/export loading, native and causal dispatch, all32
updates, measured traversals/EOS, frozen parameters and corrupt-shard refusal.
It is software evidence, not real8B quality, long-context feasibility or speed.
Fake-response orchestration tests cannot satisfy this gate. Full pytest is
unfiltered (`python -m pytest`), and adoption Ruff is `ruff check .`.

Use the returned component receipt paths to make an immutable acceptance file:

```bash
./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  accept \
  --output ./runs/block8_structured_eval/adoption-validation/acceptance.json \
  --pytest-receipt /ABS/PATH/TO/full_pytest/receipt.json \
  --ruff-receipt /ABS/PATH/TO/ruff/receipt.json \
  --tensor-receipt /ABS/PATH/TO/tensor_integration/receipt.json --execute
```

The acceptance builder verifies matching source, completed exit0 components,
preserved logs, the full commands and a non-skipped tensor check. It does not
manufacture test results. A real evaluation without that matching acceptance
fails before a model can load.

## Execute and resume the separate comparison

```bash
./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  run --plan ./runs/block8_structured_eval/next-plan/plan.json \
  --validation ./runs/block8_structured_eval/adoption-validation/acceptance.json \
  --output ./runs/block8_structured_eval/next-comparison \
  --execute
```

Resume with the same command/output (optionally add `--resume`). Completed cases
are atomically committed and independently checked; no optimizer state is needed
for frozen evaluation. Fresh and cached cases share profile/root/fingerprint,
cap/policy/geometry/EOS and scoring validation. Completion binds a closed owning
attempt. A completed-run resume verifies the report's plan and recounts case
scores, root summaries and paired statistics; hash-consistent wrapper edits are
insufficient. Publication interruption after the immutable report is recoverable
without rerunning completed model cases. Failed attempts and charges remain.

There is one resident model at a time, no CPU fallback for real inference and no
remote asset fallback. Correctness uses the existing uncached BF16 MathSDPA
policy. Actual traversals, visible processed positions, observed first-layer
query positions, generated tokens, embedded hierarchy updates and elapsed time
are distinct fields. Reported CUDA peaks are cumulative per loaded profile and
include resident weights. Model initialization/load time is separate from case
inference. Actual later8B/long-context memory and speed still need measurement.

Before each real case, the ledger reserves its full finite worst-case model work;
unused early-EOS allowance remains charged. Actual observed work is reported
separately. This avoids a disk fsync for every neural token while preserving
crash-safe work accounting. Preparation similarly leases finite CPU recursion
units in advance. All per-attempt and aggregate limits, failures, source hashes,
reads/writes/storage and retries live under the separate output's `ledgers/`.
Acquisition/preparation/planning retain finite wall caps by default. Full model
evaluation uses four-hour durable-progress inactivity, elapsed observations and
finite non-time caps, without an absolute training-hour limit.

## Use the data in the next task-adaptation experiment

`next-plan/admitted-training.json` contains only training roots and actual
tokenized, context-admitted conversations for all four suites.
`next-training-contract.json` binds this manifest, frozen evaluation roots and
initializer candidates. It is ready for a separately planned matched adaptation
study; this workflow does not retrofit the current algorithmic trainer or start
training. Current reference profiles remain labeled **not project-task-adapted**.

A future model profile claiming task adaptation must use `role: task_adapted`,
provide `required_training` as an immutable native reference, and have exactly
that reference in export metadata `structured_training`. Planning also checks
that its content equals the admitted training corpus. An unrelated task dataset
or a checkpoint with missing provenance cannot silently satisfy the claim.

Reports give per-suite/per-difficulty whole-root success and paired root
intervals, including original-AR and same-weights causal contrasts. Cells, tokens,
queries and augmented views are not independent roots or training seeds.
Historical continuity summaries are linked where available, but no broad language
non-inferiority or hierarchy-causality claim is automatically made. A floor
result can mean missing task adaptation or an interface problem; it is not alone
an architecture verdict. Language guards, seed replication and any hierarchy
ablation remain separately planned experiments under the standing research goal.
