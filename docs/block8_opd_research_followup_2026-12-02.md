# Provisional research follow-up for native hierarchical Block8

Outcome update, 2026-12-03: the expanded comparison has completed. See
[measured results and final recommendations](block8_expanded_eval_results_2026-12-03.md).
The proposals below record the earlier research rationale; no diagnostic model
work or further training was launched by this note.

**Research/planning only.** Recommendations remain provisional until the fixed
768-conversation comparison finishes. No experiment below has been implemented
or executed. The native eight-token canvas, all 32 physical refinements,
backbone, codec and current experiment outcomes remain unchanged. This note
reviews three primary papers using four web calls, below the eight-source and
twelve-call limits. It creates one document, capped at 32 KiB, and launches no
model work or generated-code execution.

## What the current evidence establishes

The held-in overfit check reached exact predictions for 185 genuine token
positions in 32 fixed block views at update 125. This establishes small-set
learnability of the tested implementation and objective. It does not establish
full-answer rollout quality, generalization, or an architectural advantage.

Both continuation arms completed the same 500 optimizer updates with 2,000
matched genuine-EOS anchors and 25,037 hard-anchor positions each. Offline used
32,000 soft positions; on-policy used 30,949, because actual termination/valid
lengths differ. Equal updates/anchors therefore do not imply equal soft-token
exposure, compute or EOS probabilities on generated histories.

Native training KL fell from approximately 2.062 to 1.306 for offline and 1.640
to 0.958 for on-policy when comparing the first and last fifty updates. Anchor
CE was roughly flat offline and worsened on-policy. These are learning signals
on the training distributions, which themselves change; they are not fixed-set
semantic quality measurements.

On the old 64-case development panel at the common 256-token cap, on-policy
update 400 had 39 long identical-token runs and 14 EOS stops, compared with 30
and 25 for the original model. Offline's final 1,024-cap evaluation had 35 runs
and 26 EOS stops; its same-cap original had 30 and 25. The final on-policy
evaluation was unfinished when this task was assigned. These are descriptive,
repeatedly inspected development observations, not confirmatory quality claims.

The separate teacher probe found final-block runs of at least six identical
tokens in 37/200 queries. The frozen teacher's mean probability of the sampled
token was approximately 0.786 there, versus 0.557 elsewhere. This is conditional
teacher preference on those histories. It does not prove that the tokens are
semantically wrong, that the teacher caused the loops, or that the training
gradient reinforces them.

## What the papers actually support

**OPDLM.** The paper converts an autoregressive model into a block diffusion
student. It supervises masked positions with forward KL to an original frozen
autoregressive teacher, whose causal prefixes come from the student's terminal
trajectory. The student also observes a partially revealed diffusion state.
Its rollout-length curriculum limits unstable early histories. The reported
multi-token decoding experiments show a quality/parallelism tradeoff; they do
not establish success for eight simultaneous native predictions with no token
revelation inside the hierarchy. Our workflow borrows a training idea rather
than reproducing this state space or sampler. [OPDLM, v1, Sections 4 and 5.4](https://arxiv.org/html/2606.06712v1)

**Un-OPD.** This study distills small-block diffusion teachers into larger-block
diffusion students. It filters decisions with mismatched visible contexts and
defines support as the teacher/student probability ratio for the student's
top token. Its objective and local-logit proposition use **reverse KL**. Its
calibration interpolates teacher logits with detached student logits at
high-support positions. The observed stability improvements and the proposition
therefore concern a different objective and decoding process from ours. They
motivate a diagnostic; they do not supply a demonstrated mechanism for our
forward-KL native hierarchy. [Un-OPD, v2, Sections 3.2–3.3](https://arxiv.org/html/2610.05373v2)

**NBDiff.** This adaptation preserves a causal clean-context path, adds
autoregressive guidance, and gradually increases diffusion block size. It
supports treating preservation of causal competence and the amount of
simultaneous prediction as separate design questions. Its denoising procedure,
parallel training construction and loss normalization differ from ours. Its
hyperparameters cannot be transferred by copying a loss coefficient or a block
schedule. [NBDiff, v2, Section 4](https://arxiv.org/html/2512.06776v2)

The remaining arguments and experiments below are **our proposed analysis**, not
additional claims attributed to these papers.

## Why a full-vocabulary target can still be the wrong learning signal

Let `C` contain the prompt and already committed text before a native block.
For zero-based slot `j`, the native model produces `p_j(.|C)`. Its hidden queries
can communicate through the hierarchy, but the forward API does not observe the
sampled discrete prefix `z_<j` of that same block. The causal teacher target is
`q_j(.|C,z_<j)`. For `j=0`, the extra prefix is empty; later slots can give the
teacher information that the native prediction did not receive explicitly.

Matching the entire vocabulary removes top-k approximation error. It does not
remove this conditioning difference, make the teacher a correctness oracle, or
make marginal slot predictions a causal joint distribution. Nevertheless, the
hierarchy can learn coordinated deterministic outputs; this mismatch is not a
proof that coherent blocks are impossible.

For a declared finite mixture of valid within-block prefixes at fixed `C`, let
`qbar_j = mean_z q_j(.|C,z_<j)`. For a native prediction held fixed over that
mixture, the exact identity is

```text
mean_z KL(q_j || p_j)
  = mean_z KL(q_j || qbar_j) + KL(qbar_j || p_j).
          target variation       remaining marginal fit
```

The first term cannot be reduced by changing a prediction that is constant over
that *particular withheld-information mixture*. It is not a global lower bound
on this architecture's attainable loss: the student can change its generated
histories, the mixture may be artificial, and different contexts can be learned
differently. At one fixed checkpoint with greedy decoding, `z(C)` is
deterministic. Repeating that greedy call does not estimate target variation.

Several other distinctions matter:

- On generated, possibly repetitive histories, the teacher can predict a locally
  likely continuation of an undesirable trajectory. It need not assign high
  probability to escaping that trajectory or stopping. Conditioning on a
  mistake is different from endorsing the original decision to make it.
- Full-distribution training can lower KL while preserving the same incorrect
  greedy argmax. A modest distributional change may never change emitted text;
  an argmax crossing can also create an abrupt rollout change.
- Increasing rollout horizon from one to four blocks from clean anchors still
  differs from a complete prompt-only answer. Stale rollouts, changing history
  quality, and true early EOS also change which positions reach training.
- The native loss, latent objective, causal auxiliary path and hard anchors
  share parameters. Their contributions need not move the native rollout in
  the same direction. Matching hard EOS examples does not guarantee EOS on
  histories far from those examples.

## Absolute teacher preference is not positive forward-KL support

With a detached teacher distribution `q` and student softmax logits `a`, our
forward KL has the exact local gradient

```text
L = KL(q || softmax(a))
dL/da_v = p_v - q_v.
```

At the student's top token `h`, `rho = q(h)/p(h)` distinguishes an upward from a
downward *direct logit* update. A teacher probability of 0.786 pushes upward if
the student probability is 0.60, but downward if it is 0.99. Thus the existing
absolute-probability probe does not establish `rho>1`. Even movement toward
0.786 can retain the same looping greedy token.

This gradient lacks the reverse-KL conditional-tail term analyzed in the
paper above. Parameter sharing, the optimizer, clipping and other objectives
can still make actual parameter updates more complicated than independent
logit descent. We should measure paired teacher/student probabilities, entropy,
EOS probability and actual output changes before naming a collapse mechanism.

## Proposed diagnostic 1: teacher context and support audit

**Hypothesis.** Some apparent distillation progress concerns conditional targets
whose history dependence or greedy preference does not help native block
generation. This is an audit, with zero optimizer updates.

**Data and conditions.** Freeze a hash-selected 32 conversations from the old
development panel, with at most two reference-derived, eight-aligned contexts
per conversation: first and middle, deduplicated. These remain development
diagnostics. Keep references, true lengths and masks outside native forwards.
At each of at most 64 contexts, evaluate the unchanged original20k, offline500
and onpolicy500 native distributions, retaining all 32 refinements. For each
checkpoint, retain its genuine greedy block and draw eight additional
counterfactual block samples from its slot distributions at temperature one.
These independent slot samples are a stress-test distribution, not our actual
greedy inference policy. Also retain the reference block for a conditional
teacher comparison.

Terminate every sampled trajectory at its first EOS. Query the original frozen
teacher only on genuine pre-EOS prefixes. A single causal pass over
`C + z[:-1]` can provide the valid slot targets at state `P-1+j`, where `P` is
the actual context length. Do not fill missing histories or labels after EOS.
Analyze each slot's surviving mixture separately and report survival counts;
late-slot conditional results are not unconditional generation rates.

**Measurements.** Save the finite-mixture KL decomposition, target-distribution
variation by slot, paired `q(h)`, `p(h)`, `rho`, teacher/student EOS probabilities,
entropy and argmax agreement. Show which slots remain emitted by each actual
greedy block. Separate genuine repeated runs from formatting using blinded
inspection; the six-token run flag alone is a proxy. Treat a first-slot
target-variation term beyond a predeclared numerical tolerance as an alignment
or numerical issue: all teacher first-slot
contexts should be identical. Later-slot variation is a diagnostic quantity,
not a semantic error count.

**Cost and limits.** At most 192 native block forwards and 1,792 teacher passes;
allow 2,500 charged forwards, five million visible positions, 25,000
answer/canvas positions, 12 GiB retained distributions and 20 GiB writes per
reviewed attempt. At most two attempts give phase caps twice those values.
Process student exports and the frozen teacher separately; no codec or optimizer
is needed. Full-vocabulary tensors can be sharded. Count actual valid positions
and source work, including any failed work. These are proposed allowances, not
a measured runtime or authorization to run.

**Decision/stop rule.** Stop at the fixed context/sample bounds, or immediately
for nonfinite values, changed artifacts, incorrect alignment or post-EOS
queries. Use conversation-level paired intervals for descriptive quantities.
If teacher targets endorse repeats but mostly have `rho<=1`, do not pursue a
high-support explanation merely from high absolute `q`. If late-slot target
variation is substantial, examine the joint/conditioning question before
assuming that more updates solve it. No universal numerical variance threshold
or automatic model winner is proposed.

## Proposed diagnostic 2: one versus eight committed native tokens

**Hypothesis.** Committing all eight predictions before feedback contributes to
rollout failure independently of whether the hierarchy can produce useful
first-slot predictions. This also needs zero optimizer updates.

Compare the same three unchanged exports on the same old 64 development
conversations, with a common 256-token cap and identical prompt formatting,
special-token policy and greedy argmax. Both conditions still compute the
complete eight-position canvas with every hierarchy update. One condition
commits eight tokens; the other commits only the first token, then runs the
same native model again on committed text. Inspect EOS only in the committed
prefix. Discarded predictions are not a drafter, teacher correction or a reason
to fabricate EOS. This is a new inference policy, not a claim about the normal
Block8 deployment speed, and would require separate implementation/testing.

**Endpoints.** Report paired long-run rate, EOS/censoring, empty responses and
lengths, plus the limited reference-agreement/syntax scopes. Add blinded task
review before calling an output better. Record native predictions, committed
tokens, all prefill/prediction/commit calls, source work, latency and memory.
Smaller commitment improving outcomes would support a feedback/slot-quality
hypothesis; it would not prove failure of the hierarchy, or show that proper
eight-token training cannot work. No improvement would weaken this particular
explanation without locating the remaining cause.

**Cost/stop.** There are at most 384 responses. With full-length outputs, the
one-token condition makes up to 513 backbone calls per response, versus 65 for
eight-token commitment: at most 110,976 calls and approximately 71.4 million
visible positions at the 512-token prompt bound. Reserve 125,000 calls,
90 million visible positions, 500,000 answer/canvas positions, 256 MiB retained
outputs and 512 MiB writes per attempt; allow two reviewed attempts with doubled
phase caps. The predicted canvas work includes discarded slots. Existing
same-policy outputs may be reused only after hash/cap/format equivalence checks.
Stop after the fixed panel/policies or a correctness/budget failure. No
checkpoint selection or significance-driven early stopping is involved.

## Proposed training hypothesis 3: selective support versus simply less KL

**Hypothesis.** If the support audit reveals harmful high-support pressure,
selectively moderating it helps beyond uniformly weakening distillation. This
is a controlled forward-KL experiment, not a reproduction of a reverse-KL
algorithm. It should follow diagnostics and the wider evaluation, not launch
automatically.

Start three fresh, identically seeded optimizer runs from original20k; keep the
backbone, all hierarchy updates and original frozen codec. Use exactly the same
100-update draw order and the original 500-update schedule truncated at 100
(including its 50-update warmup), rather than rescaling that schedule. Preserve
four genuine terminal anchors, four nonterminal hard anchors and eight soft
views per update, accumulation sixteen, with matching loss normalization.

Reuse the pinned 200 teacher-scored queries from the original-student first
25-update chunk for the soft views, cycling identically to obtain 800 soft-view
visits per arm. These are repeated frozen states, not 800 distinct examples and
not refreshed on-policy training. Reuse codes only when exact query contexts,
token sequences, teacher/codec identities and normalization match. Hard draws
come from the same original 1,024-parent pool. Freeze a support partition before
training using original20k probabilities: weight `w=0.25` where the original
top token has `q(h)/p0(h)>1`, otherwise `w=1`. Store that mask and the initial
probabilities; do not change membership as outcomes become visible.

The three arms change only the native soft KL:

| Arm | Native soft-target weight |
|---|---|
| Standard | 1 at every valid position |
| Uniformly reduced | One scalar matching the selective arm's mean weight under the exact existing example/position normalization |
| Selective | The frozen support-dependent weights above |

Keep hard CE, latent targets and causal auxiliary objectives identical. The
uniform control distinguishes support selection from a smaller overall KL
coefficient, although it cannot match every parameter-gradient direction or
norm. Log the latter rather than pretending mean-weight matching does so.
This small frozen-state study tests an objective mechanism; it does not prove
that the same intervention improves refreshed, full-answer on-policy training.

**Endpoints.** On fixed separate diagnostic contexts, track confidence changes
for the *initially frozen* high/low-support groups, entropy, EOS probabilities,
native reference CE and slot accuracy, and actual rollout long-runs/stopping.
Use the old development panel as a failure screen, not a new untouched test.
Lower KL or lower confidence alone is insufficient: greedy rollout and blinded
task review must avoid a corresponding loss of useful output. Before a longer
study, freeze a separate adequately scored development comparison and obtain
independent math gold, code tests in an isolated evaluator, and instruction
rubrics. Do not execute model-generated Python on the host.

**Cost/stop.** Three arms total 300 optimizer updates, 4,800 example-view visits,
1,200 genuine terminal anchors, and at most 38,400 supervised position visits,
including repeated data. Native plus causal paths imply 9,600 forward traversals
before evaluation, backward/recomputation and recovery overhead. Reusing targets
avoids new teacher/codec collection; initial support scoring can add at most
200 native forwards. End after 100 updates per arm. Evaluate only at the sealed
milestones 25, 50 and 100; do not extend because a curve looks promising or
stop on a significance crossing. Abort for numerical, integrity or finite-cap
failures and preserve paired measurements at the last common milestone.

Proposed per-attempt work caps are 50,000 charged forwards, 50 million visible
positions and 100,000 answer/canvas positions per arm, with at most two reviewed
attempts; aggregate all three arms and retries at six times those allowances.
The existing full-8B recovery was approximately 82.5 GB: retaining two per arm
alone requires about 495 GB across three arms, before exports/base assets.
Four 25-update recoveries plus a final export can write roughly 0.35 TB per arm.
Gate execution on measured disk/memory feasibility; do not prune existing runs
or provision storage automatically. Conservative proposed storage/write limits
are 400 GB retained and 1 TB writes per attempt, 800 GB retained and 2 TB writes
per arm, and 2.4 TB retained/6 TB writes for the phase. These are caps, not
estimated actual footprint or a request to allocate them. Optimizer-update
count alone is 30% of the earlier two-arm 1,000-update total; actual cost can
differ substantially because of checkpoint I/O and evaluation.

All proposed real-work plans must seal input/source identities, work/storage/
write caps and the full Block8 elapsed-observation/four-hour inactivity policy
before launch. None is being installed or run by this note.

## Conditional recommendation after the 768-case comparison

If both continuation recipes show broad operational regression, prioritize the
teacher-context audit and the commitment-width diagnostic before longer
training. If a recipe improves operational behavior, verify useful task quality
and replicate a promising comparison rather than immediately changing several
objectives. If results are mixed or imprecise, inspect paired domains, coverage
and blinded examples; a larger panel cannot repair weak correctness labels.

Only pursue selective support training if measured probability ratios and
history dependence make it a plausible intervention. An unchanged, already
inferior greedy token after lower KL may call for different supervision or
joint-generation training, not stronger confidence damping. A useful one-token
commitment result would motivate a separately controlled adaptation curriculum;
it would not justify replacing the hierarchy without evidence.

The present evidence warrants saying that the model can memorize the held-in
blocks and optimize its distillation losses. It does not warrant saying that
more training will necessarily cure rollout failure, that the hierarchy has
failed as an architecture, or that latent names establish semantic concepts.
