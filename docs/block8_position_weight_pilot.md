# Matched native8 position-loss pilot

Status2026-12-11: the workflow is implemented in the shared checkout. Its169-file
scientific source is `5cf3bc7534461bca313993ceda6eda5769ddf2c3354702476ea620e16d3aa353`;
the complete isolated copy is byte-identical. Seventy legacy-compatibility/gradient
checks and34 integration tests pass, as do repository Ruff and the actual tiny-Qwen
adapter adoption component. The full1054-test suite is running. Fresh-language
preparation/tokenization and2560 isolated gold-code checks complete. No real
training or structured benchmark has launched.

## Why this factor

The completed latent0.1-versus0.01 experiment shows no practical benefit from
lowering the coefficient:−0.78125pp,95% paired case interval[−2.5391,+0.9766]pp.
Current native8 scores461/512 fresh long versus508/512 same-weights causal.
The all-block reused oracle has no same-prefix mismatches, and seven of eight
current first reference errors occur in slots5–8. Training already includes
middle blocks. This motivates one loss-allocation test, not a claim that weighting
will fix the gap. See `block8_latent_weight_results_2026-12-11.md`.

## Fixed comparison

- Both arms start from the same a7cb broader export, with fresh identical full8B
  optimizers, global seed20261213 and private optimizer seed1729.
- Preserve physical8, all32 hierarchy updates, all16 positive latent losses,
  latent weight0.1, causal auxiliary weight0.1, original frozen teacher/codec
  codes, optimizer/schedule/clipping and the complete paired1000-update bank.
- Uniform arm: the exact old native CE reduction/backward path.
- Later-slot arm: for content slot j in1…8, set r_j=1+(j−1)/7 and normalize
  w_j=r_j*n_content/sum(r_content). EOS keeps weight1; padding gets0. Divide the
  weighted CE sum by n_valid, then use the existing view-length/update weighting.
  Thus content/EOS weight mass and label exposure are unchanged.
- The exact exposure remains8000 views,49747 labels,3420 EOS anchors,19311 short
  and30436 long positions. The shared guard requires every fitting conversation
  and canonical long-answer position; a truncated draw-bank fixture is rejected.
- Log the objective `text_ce` and separately comparable `native_uniform_ce` from
  the same head projections. Do not compare two differently weighted loss values
  as though they were the same metric. No gold labels/lengths/masks/codes enter
  the native prompt-only forward API.

The main protocol has its own schema `block8_position_weight_study_v1`, composing
shared preparation, training, sharded recovery and evaluation. It has15 core jobs;
the predecessor's closed full8B recovery/continued-update evidence is explicitly
reused instead of repeating its disposable feasibility gate. No new8B resume or
quality claim follows from this reuse.

Fresh-language authoring includes512 long and240 short cases outside prior recorded
keys/semantic groups, plus16 explicitly reused finite-family code_add holdouts.
A real metadata/raw-candidate preflight finds all requested counts after807
candidates across the actual historical inventories. This is not tokenization,
isolated gold QA or completed preparation; those still run under the frozen
authoring budget.

## Measurements and workflow closure

Development/retention is measured at250/500/750 and fixed1000; the final physical8
commit1 diagnostic is labeled as extra-prefix-refresh work. Final native/causal
confirmation and all-block development oracles follow both fixed endpoints.
Primary: later-slot minus uniform strict complete fresh long native8; registered
practical margin5pp, paired family-stratified case intervals and5pp retention
guards. One initial paired seed does not measure training-seed variance. No
development-selected endpoint or automatic winner.

The overall workflow then requires Sudoku, graph search, maze planning and
ConceptARC using the closed prepared dataset. Original Qwen AR, common-initial
native/causal and both new fixed native/causal endpoints are compared. These
candidates have not been project-trained on the new task families. Token/context/
cost admission is refrozen prospectively for that matrix; public ConceptARC
exposure and any whole-root exclusions remain explicit. No hidden search/repair.

Core `status.json=completed` is not overall completion: candidate profiles first
need closed core ownership, then the separate structured phase runs. This avoids
circular readiness. `workflow-status.json` and `--monitor` track both phases;
progress is printed on logical changes, not elapsed-time intervals. Training
keeps the existing ten-step average/remaining-time estimator. Structured progress
records loading, every50 completed cases and profile closure.

If the new structured scores are low, investigate/test improvements at8 before
fresh16 from base Qwen, as required by
`block_size_scaling_plan_2026-12-11.md`. A uniformly low result is not isolated
evidence against the hierarchy; compare format, task training and matched AR
behavior. The primary loss intervention need not be puzzle-only.

## Software evidence and launch gates

The isolated component passes20 actual CE/gradient/physical-geometry tests. The
workflow integration subsequently passes34 tests, including fresh-interpreter
continuation from an interrupted step1 checkpoint for each complete16-update
software arm, objective/EOS metadata, frozen inputs, fixed evaluation and monitor
closure. These are software fixtures, not research quality evidence.

Preserved development failures include mismatched/truncated fixture draw banks
and a missing launcher in the initial incomplete source copy. The complete source/
test/config/script/notice context is now copied and hash-inventoried. Structured
tests exposed an invalid assertion about the parent pytest interpreter's Torch
imports. The corrected test runs the planning CLI in a fresh child that blocks
Torch imports/network connections; it passes. The interrupted candidate full
attempt/logs/costs remain. Its scientific package source is unchanged; the
existing remaining full-suite attempt is now running. No failed result is edited.

The completed older167-file adoption suite reports33 failures,979 passes and four
skips:32 failures expose stale compatibility registration for added modules;
one isolation assertion incorrectly checks pytest's own Torch imports. The new
loss now composes shared primitives separately, leaving historical `training.py`
byte-identical. Fifteen separate workflow modules are explicitly inventoried and
the exact successor is registered. Seventy tests confirm four historical producer
resumes and rejection of unknown/core/diagnostic edits, including the new modules.
No signature guard is bypassed. The corrected isolation test checks the child
interpreter with network/Torch import refusal. Both intentionally interrupted
earlier candidate full runs and all consumed budgets remain preserved.

Actual tiny-Qwen adapter loading/native/causal/EOS/frozen-state/corruption checks
and repository-wide Ruff have completed as adoption components. Full unfiltered
pytest must pass on this exact package source before acceptance or model work.
Root/candidate scientific hashes and root Ruff already agree; verify all remaining
ancillary promotion hashes when binding final acceptance.
The public `scripts/run_block8_position_weight.py` entry point owns one kernel
controller lock across authoring, core training and structured evaluation. An
actual three-process software check proves a second controller waits through the
structured phase, monitoring remains available, and no lock file is cleared.
Use this entry point for controllers; module invocation is for internal workers.
The prepared dataset, standing four-suite standard and same-source acceptance
are mandatory real launch inputs. Resume uses sealed inputs and waits on kernel
writer ownership; no lock clearing or checkpoint substitution.

Full launches keep four-hour durable-progress inactivity checks, elapsed
observations and finite per-run/aggregate work/storage/retry caps. Admission still
needs enough disk for both retained exports and active recovery staging; the
recent13.357GB lossless archive alone is not proof that both arms fit. Recheck
before launch/each arm and preserve failed/newest checkpoints.

Evidence is under `runs/block8_position_weight/`: candidate-source-base and
snapshot-completion inventories; candidate-validation and candidate-integration-
validation receipts; isolation-repair-check; real-input-preflight; and typed
full-validation-20261211 component receipts. The actual acceptance file and real
scientific plan/acceptance remain pending until all gates close. The completed
language authoring is already under
`runs/block8_position_weight/20261211-position-loss-r1/preparation`; the launcher
reuses its closed result. It contains512 fresh long/240 fresh short plus16 reused
holdouts, with no model updates. Full source adoption evidence is now in
`full-validation-compat-20261211`; earlier revisions stay distinct.
