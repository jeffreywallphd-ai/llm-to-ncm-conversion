# Block8 inference diagnostic

This development-only experiment measures the completed generator without changing
its weights, original experiment, codec, target caches, or training configuration.
The default is 12 cases selected deterministically from at most 1,024 development
parents, rotating short/medium/long reference lengths and component sources.

For each case it compares cached and uncached native logits at reference offsets
0, 8, 32, 120 (when present) and the terminal reference block. It then generates
up to 128 tokens with the deployment special-token suppression and genuine EOS
rules. At the selected generated offsets it compares the incremental text cache
against a rebuilt cache and uncached native inference. It reports raw logit
errors, changes in argmax, slot CE/accuracy, entropy, EOS probabilities, repeated
tokens, answer-state/code cosine similarities, and activation/bridge/gate RMS
across all 32 hierarchy updates. The observer checks physical update indices and
resolutions. The generator receives only the reference or generated text prefix;
labels stay in the scorer outside its forward API.

The adapted and original frozen Qwen backbones are scored causally on the same
complete references. This control has access to previous gold tokens within each
block, so its CE is not a like-for-like measure of native block quality. Reference
CE after an erroneous generated prefix measures sensitivity to prefix mismatch;
it does not establish the semantic correctness of an alternative continuation.
Similarity statistics do not establish semantic concepts or explain causation.

The experiment has no training, downloads, generated-code execution, checkpoint
selection, or inference repair. The 12-case sample is diagnostic and supports no
benchmark or speedup claims. A 128-token cap censors longer answers; terminal
reference probes assess EOS independently. Raw measurements are retained even
when a numerical parity threshold is exceeded. BF16 thresholds (absolute 0.08,
relative 0.02) identify cases to investigate, not a universal equivalence guarantee.

Every attempt has finite budgets: 1,800 charged model calls, three million visible
input positions, 30,000 answer/canvas positions, 32 MB output and two hours. The
phase permits at most three attempts, with three times those work/storage/time
allowances. Work is charged before model calls. A process-level timeout should
bound blocking model loading/kernel calls too. The immutable plan binds all
inputs and case identities. Attempts record the current executor implementation;
failed attempts and aggregate charges remain preserved. Each event and completed
case is saved immediately; `status.json` is atomic. Retries repeat measurement
under the same plan and persistent aggregate ledger.

Create the plan with `scripts/diagnose_block8_inference.py --experiment MANIFEST
--output DIRECTORY`, inspect `plan.json`, then execute with the same arguments
and `--execute`. Read current state with `--output DIRECTORY --status`. Outputs
are under `attempts/ATTEMPT/records.jsonl`, `report.json`, and `receipt.json`.
Run from the asset-owning checkout or set `NCM_REPO_ROOT` to its absolute path;
the launcher code may live in another worktree.

## Observations on 2026-11-30

The saved step-20,000 checkpoint completed the real BF16 diagnostic on NVIDIA GB10
in 182.24 seconds. A matched uncached generation control on the same 12 cases
completed in 38.70 seconds. These elapsed observations include different work and
loading scopes and support no speed comparison. Both runs completed without
execution failures. They charged 711 model calls together and retained about
1.3 MB of plans, raw measurements, cases, reports and logs under
`runs/inference_diagnostics/20261130-step20000` in this worktree.

Seven cases reached the 128-token cap with each generation mode. Seven complete
outputs were identical. Six cached outputs and seven uncached outputs contained
at least 32 consecutive identical tokens. Thus removing KV reuse did not resolve
the observed degeneration. Cached/full-context logits differed at 14 of 752
argmax positions, with maximum absolute logit error 0.328125; raw errors and top
token margins remain available for further numerical investigation.

Using the same 44 complete correct-prefix blocks for each output position, token
accuracy was 68.2%, 59.1%, 52.3%, 43.2%, 36.4%, 36.4%, 25.0%, 27.3% across slots
one through eight. The corresponding CE increased from 1.496 at slot one to
4.118 at slot eight. Including shorter terminal blocks changes the denominators;
the report's general slot table retains those masks and individual counts.

For the same twelve cases at offset eight, reference CE averaged 2.640 with a
correct prefix and 6.715 after the first generated block. At offset 120, the six
surviving comparable cases averaged 2.442 and 8.277. This reveals sensitivity to
generated context but is not a correctness score for alternative continuations.
EOS was the top prediction at the genuine final reference position in 11/12
terminal probes, although only 5/12 free generations reached EOS within the cap.

All 32 updates were observed in every one of the 55 reference probes. The median
of per-update median bridge/hidden RMS ratios was 0.04824 for the first ten
updates and 0.000367 for the last sixteen. Small late bridges warrant causal
ablation and gradient diagnostics; these measurements alone do not establish
that a level is unnecessary or causes degeneration.

Mean per-example causal reference CE was 0.967 for the adapted backbone and
1.616 for original Qwen. This sample does not indicate catastrophic loss of
causal reference prediction, and does not establish general retained capability.
The strongest next training investigations concern within-block coordination,
supervision from generated contexts, and the effective contribution of later
hierarchy updates. The frozen-codec coordinate system can remain unchanged while
those hypotheses are tested.

See the recorded observations (`docs/block8_inference_observations_2026-11-30.json`, local artifact)
for exact values, artifact hashes and limitations. The uncached control's saved
script and its immutable plan are retained with the raw experiment artifacts.
