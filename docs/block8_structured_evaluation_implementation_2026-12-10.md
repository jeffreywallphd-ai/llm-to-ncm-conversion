# Structured evaluation implementation status —2026-12-10

Implemented a separate four-suite preparation, comparison planning, inference,
recovery and reporting workflow. Real task data are prepared and frozen.
Lightweight software validation passes. **Adoption remains pending full
repository pytest/Ruff, the actual tiny-tensor adapter gate, actual-tokenizer
admission and later measured8B integration.** No real model evaluation, training,
model download or current-experiment modification was performed in this task.

Workflow commands and contracts:
[block8_structured_evaluation_workflow.md](block8_structured_evaluation_workflow.md).
The earlier research report is unchanged. This report does not replace the
parent-owned experiment summary, decision log, implementation status or
contribution record. No commit or push was made.

## Implemented behavior

- Standard9x9 Sudoku: owned random exact-MRV generation, clue-preserving bounded
  uniqueness checks, complete rows/columns/boxes, missing-cell observations,
  strict format and genuine EOS. Two development-root copying/one-blank controls
  are scored separately. No4x4 research result is presented.
- ProsQA-style directed graph reachability/search: owned layered DAGs with
  directed convergence, trusted BFS, one reachable/one unreachable choice,
  shuffled labels/edges and answer-position balance within difficulty/split
  strata. This is a procedural task inspired by graph search, **not a claim of
  reproducing official ProsQA benchmark scores**.
- Mazes/path planning: owned bounded DFS mazes, trusted shortest-path oracle,
  static legal-move/goal validation, equivalent paths accepted, optimality and
  excess moves reported separately. Graph coloring remains a future alternative.
- ConceptARC: all real160 official task roots at a pinned commit, original
  demonstrations and all three test inputs preserved, exact dimensions/cells
  and joint task success. Public pretraining contamination remains unknown.
- Immutable data/training exports; closed-owner endpoint selection; actual
  tokenizer/context admission before neural execution; suite-wide generation
  caps including EOS/margin; whole-root exclusions; separate native/causal
  profiles; atomic case recovery; shared fresh/cached validation; completed-report
  recount; independent-root paired statistics, with no automatic winner.
- Trusted outputs are parsed as data. No generated code is executed, no gold
  repair is applied, and primary inference has no search/CoT or KV cache.

The real adapter uses existing uncached BF16 MathSDPA generation and actual
loader/fingerprint checks. It validates physical8/commit8/all32 geometry and
explicitly refuses unsupported larger-block profiles. Data and scorers are not
tied to8-token blocks. Actual model calls, visible input positions, measured
first-layer query positions, hierarchy updates, output tokens, inference time,
initialization time and per-profile CUDA peaks are separate observations.

## Real prepared data —before tokenizer admission

Artifacts under
`./runs/block8_structured_eval/`:

| Artifact | SHA256 |
| --- | --- |
| `prepared-20261210-r2/manifest.json` | `c2a690feec64ee2b8ea2a53227cd5f9f8f8aa7e72394615597243c8503fe7f80` |
| `prepared-20261210-r2/dataset.json` | `03264afd00df5186349ea40ca0a456c5354218e977268c18ea686968fe914807` |
| `prepared-20261210-r2/training.json` | `5621ed8423b97c504069be6ee76a591d47c7b5ddafd49c640ff354725f52046a` |
| `prepared-20261210-r2/ledgers/prepare/attempt-02.json` | `8695bab78831b68778b49d4a51d34a411aa563fd637c7be6ca8fd30afdcbab2a` |
| `data-audit-20261210/audit.json` | `25598c2a1190ee03a2601d601e6d567c77ae420d4230277fa8377a536474363e` |

The completed preparation owner is bound to its dataset and input identity. An
adapter-only source fix followed that producer snapshot: consume the immutable
prepared manifest in planning; do not rewrite/re-run its producer directory with
different source. Preparation source changes intentionally fail closed.

| Suite | Train roots / records | Dev roots / records | Test roots / records |
| --- | ---: | ---: | ---: |
| Sudoku |64 /64 |16 /18 |64 /64 |
| Graph search |64 /64 |16 /16 |64 /64 |
| Maze |64 /64 |16 /16 |64 /64 |
| ConceptARC |48 /144 |24 /72 |88 /264 |
| **Total** |**240 /336** |**72 /122** |**280 /456** |

Total:914 records on592 independent source roots. The two extra Sudoku dev
records are format controls on an existing root. Training export contains
exactly336 train-only records, with whole roots kept out of dev/test.
Each procedural test suite has32 in-distribution and32 transfer roots. Sudoku
transfer uses30 clues versus40/35 for train/dev; graph depths6/8 versus2–4;
maze size17 versus9/13. These labels describe declared generator families, not
certified human-rated difficulty.

| ConceptARC group | Train roots | Dev roots | Test roots |
| --- | ---: | ---: | ---: |
| AboveBelow |4 |2 |4 |
| Center |4 |2 |4 |
| CleanUp |4 |2 |4 |
| CompleteShape |4 |2 |4 |
| Copy |4 |2 |4 |
| Count |4 |2 |4 |
| ExtendToBoundary |4 |2 |4 |
| ExtractObjects |4 |2 |4 |
| FilledNotFilled |4 |2 |4 |
| HorizontalVertical |4 |2 |4 |
| InsideOutside |4 |2 |4 |
| MoveToBoundary |4 |2 |4 |
| **Order —held out** |0 |0 |10 |
| **SameDifferent —held out** |0 |0 |10 |
| **TopBottom2D —held out** |0 |0 |10 |
| **TopBottom3D —held out** |0 |0 |10 |

These are **pre-tokenization counts**, not admitted inference counts. ConceptARC
can have long demonstrations/outputs. Actual pinned-tokenizer admission will
publish all exclusions and retain complete three-query roots. No model outcome
can choose the subset. Current limits are4096 context tokens, at most1024 new
tokens, a32-token answer margin and one rounded common horizon per suite. There
is no per-instance gold-length stopping or label input to native forward.

Conservative grouping is explicit: Sudoku source solutions/digit renaming/D4 and
maze source topology/D4 are grouped; full Sudoku band/stack equivalence and
arbitrary graph isomorphism are not certified. Hashes alone are not described as
complete mathematical canonicalization.

## Official source, notice and failures

ConceptARC source:
[official pinned repository](https://github.com/victorvikram/ConceptARC/tree/0e67da6af879e4bad3d7cd3c196e8d551b445725).
Commit `0e67da6af879e4bad3d7cd3c196e8d551b445725`, tree
`37cb089df898f7b305a783a9e265ecfcc6d895eb`. The pin lists160 task blobs plus
the MIT license;428377 raw bytes were downloaded. Every blob was checked against
its pinned Git blob hash and frozen SHA256. The upstream notice remains at
`assets/conceptarc-0e67da6af879/source/LICENSE`; repository GPL-3.0 is preserved.

- `configs/evaluation/structured_conceptarc_pin.json` SHA256:
  `c663df7aecd4270318efb049681cacc9dff1c03e8a6354c5a05f6d2d4ea56113`.
- Cache `assets/conceptarc-0e67da6af879/manifest.json` SHA256:
  `7bd4c5377f59b04bb1f24e88a7158fc954611db90648f0d89e785df9f1e9dca3`.
- Pin metadata acquisition: completed,2 requests,0.761 seconds.
- Licensed source acquisition: completed,161 requests,31.027 seconds.
- Original preparation: failed,15.595 seconds. The validator incorrectly limited
  demonstrations to4; real `TopBottom2D7` has5. Source assumptions were corrected
  without editing data. A five-demonstration regression is included.
- Replacement preparation: completed,30.790 seconds, with the original failure
  imported as attempt1. Both runs consumed the same two-attempt allowance:
 518400 leased CPU work units,1088 leased candidates; no model calls. These are
  mixed procedural work units, not comparable FLOPs or pure Sudoku recursion.

The failed predecessor remains unchanged at
`prepared-20261210/ledgers/prepare/attempt-01.json`. The replacement config
explicitly carries its immutable receipt, usage and attempt count. Corrupt
source/data/case artifacts fail closed and are not overwritten or replaced by
fixtures. Interrupted raw-source writes may require an explicitly declared
replacement cache; they are never silently healed.

## Validation evidence and finite limits

Latest receipts:

| Check | Result | Receipt relative to the artifact root |
| --- | --- | --- |
| Stdlib focused contracts |25 passed,48.986s test time;49.151s elapsed;44,101,632B peak RSS | `validation-final-20261210/attempt-02.json` |
| Focused Ruff |Passed;0.018s elapsed;16,707,584B peak RSS | `validation-final-20261210/attempt-04.json` |
| Real-data audit |Passed;914 records/592 roots; grouped train-only export | `data-audit-20261210/ledgers/audit/attempt-01.json` |
| Actual CLI readiness |Expected pending, exit3; no tokenizer/model work | `readiness-cli-20261210/result.json` |
| Full repository pytest/Ruff |**Pending until GPU idle** | No completed acceptance manufactured |
| Actual tiny-Qwen tensor adapter gate |**Implemented, not executed** | `tests/block8/test_structured_eval_tensors.py` |
| Real tokenizer/8B inference |**Not executed** | Separate future measured gate |

The25 tests cover preparation/splits, five-demo ConceptARC, exact Sudoku/BFS/maze
oracles, static scoring/EOS, tokenizer asset-root resolution without importing
torch, unsupported geometry/source refusal, pending-before-tokenizer behavior,
complete fixture orchestration, atomic interrupted recovery, publication
interruption, hash-consistent report forgery refusal, case corruption, shared
fresh/cached profile/root/fingerprint/cap/policy checks, no fixture-as-real,
filtered/skipped acceptance refusal, and failed-attempt/lease accounting.
Software fixture outputs are never evidence of neural quality or loader
correctness.

The new actual-tensor test, deliberately deferred, uses real tiny Qwen modules,
an actual generated inference export and actual original/export loaders. It
checks native/causal dispatch, all32 hierarchy updates through36 layers, genuine
EOS/actual traversal accounting, frozen state, and corrupted real shard refusal.
It does not establish8B CUDA feasibility, long-context memory, latency or quality.
Use the bounded validation driver after GPU work is idle; its tensor component
sets `NCM_STRUCTURED_TENSOR_TESTS=1` and refuses skipped-only evidence.

Failure history is preserved, including three artificial Ruff virtual-space/
thread-start failures, an unused-import lint failure, and the final driver's
E402 entry-point lint failure fixed before the passing check. Ruff uses one CPU
affinity and a512MiB virtual/96MiB RSS allowance. Stdlib tests use a192MiB address
space allowance and no CUDA. Earlier checks used193.171 seconds; the explicit
final correction phase used109.288 seconds. Both carry the older exhausted
19867.653-second optional validation phase; none of its allowances were reset.

Current finite defaults, with dimensions sealed in config and journals charged:

- Preparation/acquisition/planning:2 attempts,600 seconds/attempt;256MiB
  aggregate retained allowance per phase; preparation5M work units and12288
  candidates/attempt. The successful carried preparation used both attempts.
- Evaluation:4 attempts,4-hour durable-progress inactivity, no absolute elapsed
  cutoff; per-attempt8192 cases,4M model calls,10B source positions,4M answer and
  canvas positions each,2TiB conservatively reserved asset reads,32M bootstrap
  draws,512MiB retained and4GiB charged writes. Aggregate caps are4 times these
  per-attempt caps. Unused reservations are not refunded after early EOS/failure.
- Read metadata cap16MiB/file; bounded source inventory1024 files/8MiB; real
  source response1MiB/blob and complete corpus at most8MiB. All160 pinned tasks
  plus notice are required.
- Future adoption validation: at most2 attempts/component,6 aggregate,
 24000 seconds aggregate,20GiB aggregate retained; source-bound receipts/logs
  and prior validation carry. Full pytest10800s, Ruff120s, tensor600s per attempt.
  It requires6GiB free CPU allowance plus4GiB reserve before starting children.
  Storage is observed during validation and checked again at completion.

The acceptance file requires completed full `python -m pytest`, `ruff check .`
and a non-skipped actual-tensor receipt, all matching the plan's full ncm_lab
source inventory. The real runner refuses absent/stale acceptance before model
load. No full-suite/adoption readiness claim is made from the lightweight phase.

## Next comparison and actual readiness

Required profiles are original pinned Qwen3-8B causal AR; common-initial a7cb
native8/causal; and the fixed1000 completed current0.1/low0.01 native8/causal
endpoints. Whole-study completion, parent plans, closed owners, owned exports,
selected step, metadata initial provenance and measured final fingerprints are
checked. There is no partial checkpoint selection or missing-model substitute.

Actual CLI invocation, executed only for bounded metadata readiness:

```bash
./.venv/bin/python \
  ./scripts/run_block8_structured_eval.py \
  plan \
  --config ./configs/evaluation/block8_structured_next.json \
  --dataset ./runs/block8_structured_eval/prepared-20261210-r2/manifest.json \
  --output ./runs/block8_structured_eval/next-plan \
  --execute
```

Observed result: `status=pending`, exit3, required `current_latent` and
`low_latent` study not completed; `model_work_started=false`,
`network_work_started=false`, `current_experiment_changed=false`. Receipt
`readiness-cli-20261210/result.json` SHA256:
`fc79d671018d88abd1d99fa1d8bfbe2a3095aa856c7701e8b67f194d931444e9`.
The original/common-initial metadata resolved without substituting checkpoints.
Once both fixed endpoints close and memory is available, the same command
performs actual tokenizer admission and freezes the separate plan. See the
workflow document for full adoption, acceptance, run and resume commands; pass
`--prior-phase` pointing to `validation-final-20261210` to carry every check.

All current reference profiles are **not project-trained on these puzzles**.
Preparing data does not change that fact. The planner exports admitted train
conversations plus a machine-readable next-training contract. A future
`role=task_adapted` profile must bind that exact training publication in metadata;
missing/mismatched provenance refuses the claim. A task-matched traditional AR
training arm still needs its separately frozen training recipe and budget; the
same-weights causal path alone is not independent AR task adaptation.

Native versus same-backbone AR is a capability/recipe comparison. Attributing a
gain specifically to hierarchical layers needs a prospective matched-training,
parameter/compute-conscious flat or hierarchy ablation. Broad language retention
needs separately frozen language guards; existing historical task summaries are
linked but cannot establish general language equivalence. Per-root paired
intervals do not estimate seed variance; seed replication and multiple-comparison
control remain necessary for stronger claims. Any floor result can reflect
missing adaptation or interface failure and is not alone an architecture verdict.

## Exact owned source inventory

All paths below are new files relative to the assigned implementation. No
existing source/configuration belonging to the live experiment was edited.

```text
src/ncm_lab/block8/structured_eval/__init__.py
src/ncm_lab/block8/structured_eval/acceptance.py
src/ncm_lab/block8/structured_eval/acquisition.py
src/ncm_lab/block8/structured_eval/cli.py
src/ncm_lab/block8/structured_eval/data.py
src/ncm_lab/block8/structured_eval/defaults.py
src/ncm_lab/block8/structured_eval/execution.py
src/ncm_lab/block8/structured_eval/fixtures.py
src/ncm_lab/block8/structured_eval/planning.py
src/ncm_lab/block8/structured_eval/preparation.py
src/ncm_lab/block8/structured_eval/profiles.py
src/ncm_lab/block8/structured_eval/runtime.py
src/ncm_lab/block8/structured_eval/scoring.py
scripts/run_block8_structured_eval.py
scripts/validate_block8_structured_eval.py
tests/block8/test_structured_eval.py
tests/block8/test_structured_eval_tensors.py
configs/evaluation/block8_structured_next.json
configs/evaluation/structured_conceptarc_pin.json
docs/block8_structured_evaluation_workflow.md
docs/block8_structured_evaluation_implementation_2026-12-10.md
```

The frozen file-hash inventory is
`runs/block8_structured_eval/implementation-source-inventory-20261210.json`.
Latest unit and focused Ruff receipts match the same167-file ncm_lab source
inventory, canonical SHA256
`b36a96885034b41e9a9122d57a25a2bb9940c42979c4b7a85f8627b18d4c4c04`.
Runtime evidence/cache/failed attempts live only in the separate
`runs/block8_structured_eval/` namespace, approximately9MiB at completion.
