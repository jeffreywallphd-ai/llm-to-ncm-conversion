# Frozen Block8 conditioning and commitment diagnostics

This separate experiment follows the completed offline/on-policy comparison.
It measures the same native step-20,000, offline-500 and on-policy-500 exports.
There are zero optimizer updates, no codec fitting and no model downloads.
The eight-position canvas, backbone and all 32 physical hierarchy updates remain
intact. The one-token condition changes how much predicted text is committed
before the next native prediction; it is an inference diagnostic rather than an
external autoregressive baseline or a deployment speed claim.

## Frozen data and hypotheses

Reuse the original 64 development conversation groups from the 500-step pilot,
preserving their exact prompt/answer IDs and grouped split lineage. They have
already been inspected and are not an untouched test. Planning checks the pinned
parent index within a 2 GiB index-read allowance and a conservative 512 MiB
metadata bound across the capped, fixed manifest/cohort/source-copy operations,
then seals only the selected parent records in `cohort.json`. The source index
is not rescanned for each model job, and no locked-test payload is opened.

Select 32 audit parents by the declared hash and seed `20261203`. For each,
choose first and middle reference-prefix offsets, aligned to eight and
deduplicated: at most 64 contexts. These are fixed correct-prefix diagnostics,
not complete prompt-only answers. Future tokens, lengths, masks, teacher states
and probabilities remain external to native forwards.

The first question is whether teacher conditional targets vary across
within-block prefixes in a way that the prompt-only native distribution cannot
directly observe. The second is whether feedback after each emitted token changes
rollout behavior compared with committing eight predictions. Neither result can
establish semantic concepts, an architectural advantage or ultimate trainability.

## Conditioning audit

Three serial native jobs save full-vocabulary log probabilities at every fixed
context. Each forward receives only committed context IDs and attention mask,
and observes all 32 updates. Record the policy-masked greedy block and eight
independent-slot, temperature-one counterfactual blocks. Stop every trajectory
at its first genuine EOS. These counterfactuals are a stress-test distribution;
repeating deterministic greedy decoding is not an estimate of target variation.

A separate process loads the original frozen Qwen teacher, with the teacher dtype
from the prior experiment settings. It scores each valid trajectory at state
`P-1+j`, using `C + tokens[:-1]`. There is no fabricated post-EOS query or target.
Reference and greedy trajectories are recorded separately from the mixture.
Student weights, teacher weights and all gradients remain frozen; the codec and
optimizer are not loaded.

For each surviving sample slot, compute in float64:

```text
mean KL(q || p) = mean KL(q || mean(q)) + KL(mean(q) || p)
                   target variation       marginal fit
```

The mixture includes exactly the eight counterfactual samples, conditional on
their real survival to that slot. Report counts and missing slots explicitly.
This identity describes the fixed mixture, not a global architecture loss floor:
the model can change its histories, and the mixture differs from greedy decoding.

Also save paired teacher/student probabilities for the native policy token,
`q/p`, the direct forward-KL logit derivative `p-q`, EOS mass, entropy and argmax
agreement. Probabilities refer to the raw vocabulary used by the objective;
sampling applies the normal special-token suppression separately. A high
absolute teacher probability does not establish an upward logit gradient.

The decomposition residual tolerance is `5e-6`; the declared first-slot
target-variation sanity bound is `0.005` nats. A violation stops for numerical
or alignment investigation. Do not change bounds after seeing the result to make
the experiment pass. Per-slot summaries first average contexts within a parent,
then use one shared 10,000-resample conversation bootstrap. These intervals are
exploratory and do not measure training-seed variation or task correctness.

Full native log probabilities, reference teacher log probabilities and mixture
probabilities are saved as bounded tensor artifacts with hash-bound metadata;
per-trajectory support measurements remain in the context records. Complete
per-trajectory teacher matrices need not remain resident or be retained.

## Commitment comparison

All three exports generate on the same 64 prompts under two conditions, for at
most 384 responses and a common 256-emitted-token cap:

- Commit eight: call the existing generator unchanged.
- Commit one: compute all eight prediction slots, commit only slot zero, then
  predict again. An EOS in a discarded slot does not stop generation. EOS in the
  committed slot does. All discarded canvas positions still count as work.

The last one-token proposal requires seven extra query positions beyond the
emitted-token horizon; this is admitted explicitly within the context bound.
Count prompt prefill, every native proposal and every causal text-cache commit.
`max_blocks` means proposals, so commit-one permits 256 proposals and commit-eight
permits 32. Neither condition uses a teacher correction or drafter. Cases are
computed afresh; prior differently capped outputs are not silently substituted.

The primary endpoint is the paired difference in run-at-least-32 rate,
commit-one minus commit-eight, separately for each checkpoint. Negative improves
that operational endpoint. Use shared length-stratified whole-conversation draws,
10,000 resamples, three exact McNemar tests with Holm adjustment, and approximate
98.333% paired intervals. Zero discordance receives a conservative nonzero-width
bound rather than an equality claim. All six conditions finish before analysis.

EOS, cap/empty rates, lengths, limited reference agreement and Python syntax are
secondary diagnostics. A shorter or parseable answer is not necessarily useful.
Source labels are coarse; references are not independently verified gold. Never
execute generated Python on the host. Task-quality judgments require separate
appropriate labels or review. Different commitment widths have different compute
and stopping behavior, so this experiment does not demonstrate a speed advantage.

## Work limits and recovery

There are twelve serial jobs: three native collections, teacher scoring, audit
analysis, six commitment conditions and final paired comparison. At maximum
length, the model work is at most 192 native audit forwards, 1,792 teacher
forwards and 110,976 commitment prefill/proposal/commit calls. Two separate
10,000-resample CPU analyses are charged as work units, not GPU calls.

Per attempt: 125,000 work units, 90 million visible positions, 500,000
answer/canvas positions, 12 GiB retained artifacts and 20 GiB logical writes.
Across two reviewed attempts per job: 250,000 units, 180 million positions,
one million answer/canvas positions, 24 GiB storage and 40 GiB writes. Across the
entire experiment: 300,000 units, 200 million visible positions, two million
answer/canvas positions, 32 GiB storage and 60 GiB writes. Each worker log is
capped at 8 MiB. Real execution preserves a 50 GB free-disk reserve.

The full Block8 clock policy records elapsed observations and stops after four
hours without durable progress. There is no absolute-hour cutoff. Every
completed context/response is atomically saved and hashed. Reviewed retries
retain charges, failed receipts and any orphan tensors; only exact committed
items are reused. Kernel-owned writer locks wait and are released by process
exit; active lock files are not deleted.

The source executor, resolved configuration, data and model references are
immutable. A reviewed operational correction can be registered with
`--update-executor 'specific correction'`; its transition preserves the scientific
contract and prior sources. A change that invalidates already committed
measurements or changes hypotheses/sampling requires a new experiment, preserving
the old outcomes.

## Commands

Run the model-free plan first:

```bash
./.venv/bin/python -u \
  scripts/run_block8_mechanism.py \
  --evaluation-plan runs/block8_expanded_eval/20261202-fixed500/plan.json \
  --pilot-plan runs/block8_opd/20261201-from-step20000/plan.json \
  --output runs/block8_mechanism/20261203-fixed500
```

Append `--execute` to launch. Resume the same plan with:

```bash
./.venv/bin/python -u \
  scripts/run_block8_mechanism.py \
  --output runs/block8_mechanism/20261203-fixed500 --execute
```

For the agent-launched run, completed-work events are in `launch.log`, per-job
logs and `progress-JOB.json`. They report completed contexts/responses or
resamples; there is no timer-only progress stream. Monitor the actual launch log:

```bash
tail -f runs/block8_mechanism/20261203-fixed500/launch.log
```

Software fixtures test actual tensors and all updates, EOS and query headroom,
frozen targets/parameters, full-vocabulary math, recovery, immutable identities,
finite budgets and the legacy generator delegation. They cannot establish
research quality. See the experiment's validation receipt for the actual test
command, source hash and subsequent real execution evidence.
