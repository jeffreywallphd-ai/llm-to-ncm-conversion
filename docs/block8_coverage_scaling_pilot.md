# Hierarchical Block8 coverage scaling pilot

Status: completed2026-12-10. Both fixed1,000-update arms, all native/causal
controls, registered comparison, actual controller25538 exit0 and independent
aggregate closure pass. Native8 confirmation replay222/256 versus broader232/256
(+3.91pp,95% case interval[1.56,6.25]pp); the registered5pp practical gate fails.
Causal confirmation254/256 versus256/256 leaves a24-case broader native8 gap.
Short retention guard passes. All final outputs reach genuine EOS. Parameter
exports/fingerprints are verified; successful optimizer payloads are retired and
cannot resume. Actual8B optimizer restore remains untested. Prelaunch sourcece83
passed934 tests/3 optional skips and Ruff. See the
[completed report](block8_coverage_scaling_results_2026-12-10.md) for full results,
errors, preserved verification failure and limitations. The prospective protocol
below remains the record of this completed study.

Question: does increasing unique problem coverage from128 to512 improve unseen
full-eight-token generation under matched supervised-position and optimizer work?
The preceding diagnostic shows native8 fits128/128 held-in, but fresh sorting
scores0/32 versus23/32 with the same adapted backbone using causal AR. Correct-prefix
slot errors make block prediction a concrete target. Previous coverage gains
repeat across three paired seeds. No conclusion assumes this scaling will succeed.

## Fixed controls

Initialize both arms from the fixed reference expanded1,000-step export used by
the diagnostic, with fresh optimizers and identical initial outputs. Replay uses
its128 long training problems. Coverage uses those128 plus384 newly authored
problems:64 per family total, comprising16 retained and48 new. Preserve the same
eight long families, canonical templates, length contracts and short-replay pool.
Match family, prompt length, block-start/true-label length, terminal-anchor and short/long
exposures in sealed draw banks; unique problem values are the intervention.
Retain exactly eight committed tokens, physical8, all32 updates, all16 cumulative
latent losses, the full backbone and frozen teacher/codec. Use existing0.1 latent
and0.1 causal auxiliary weights and the preceding optimizer settings. No decoding
correction, threshold selection, smaller commitment or generated-prefix training.

Fix1,000 optimizer updates per arm. Report completed optimizer steps every50,
including existing step-time/ETA observations; four-hour inactivity checks replace
an absolute training-hour cutoff. Do not choose a favorable interim checkpoint.
New data preparation/teacher-code caching must be sharded and recoverable.

Both prompt/answer-length profiles are retained in the fourfold strata. The
implemented draw bank visits every canonical block of every broader-arm
problem once before repeating any. It fills the remaining fixed work from that
same block pool. Both arms receive identical long-family/start/true-tail/EOS
exposures, native/causal source-position counts and identical shared short draws, with four short/four long views per
update. This replaces the preceding program's mandatory one long terminal view
per update: at512 problems that allocation could leave some nonterminal blocks
unseen within1,000 updates. Matching is between the new arms; do not assume their
EOS or family schedule equals the earlier program's. The broader minimum is one
visit per true long position, verified before launch, with measured repetition
reported rather than a claim of equal visits per unique problem.

## Data and evaluation

Exclude known logical problem identities from the complete project inventory,
including all current diagnostic/evaluation problems, from newly authored training
and confirmation cases. Keep whole conversation/problem trees together. Within
declared wording pairs, canonical and alternate wording share the same group.
Preserve all exclusion references, candidate bounds, rejected cases and source
hashes. Validate authored gold functions in the pinned isolated harness before
model work. No generated Python may execute on the host. Freeze corpus, draw
bank, scorer, EOS, precision and training plans before launching either arm.

Use separate new development and final confirmation groups. Keep the new final
panel sealed until both fixed endpoints; no adaptive inspection or recipe choice
from its outcomes. Primary endpoint: native8 complete-answer correctness on
fresh canonical long problems, with genuine EOS and original strict formatting/
eight-test code criteria. Report family-stratified paired logical-group intervals,
sorting, branch/clamp failures and short retention. Dev checks at250/500/750/1,000
must use the fixed development panel. Final native1 and same-backbone AR are
diagnostic controls; native8 remains the target behavior. Record extra work and
the causal control's information advantage. No automatic winner or broad quality/
speed claim; obtain additional seed evidence before a major recipe conclusion.

## Implementation and admission requirements

Compose existing preparation, native training, isolated evaluation, tiled optimizer
and sharded recovery in `src/ncm_lab`. Register source-compatible recovery explicitly;
do not change old sealed executors or resolved plans. Every executable stage needs
finite per-run and enclosing work, source/answer/canvas, artifact-read/write,
retained-storage, retry, candidate-generation and sandbox budgets. Carry all failed
attempt charges. Preserve their receipts and configs. Exact caps and the final
confirmation size must be resolved and reviewed against actual available disk,
memory and work estimates before preparation/model launch; this document does not
authorize an unbounded policy.

Check retention feasibility with current free disk before choosing recovery/export
cadence. Keep a verified resumable full checkpoint for the active arm, preserve
final parameter exports and failed artifacts, and explicitly document any
successful intermediate payload retirement. Do not claim retired optimizer state
can resume or that an untested actual8B restore has been demonstrated.

Test actual tensors, masks/positions/labels, all32 updates, finite full-backbone
gradients, frozen targets, EOS, matched unique/exposure counts, case contracts,
and interrupted sharded recovery. Run full `python -m pytest` and `ruff check .`
after scientific implementation changes. Only then seal sources, perform actual
admission and launch/monitor sequentially on the Spark. Continue debugging within
declared caps. Full results determine whether to retain coverage, test a block-loss
intervention, or investigate a measured retention regression.


## Resolved execution and resource contract

CLI: `scripts/run_block8_coverage_scaling.py --parent <completed-diagnostic> --output <new-root> --execute`.
It composes authoring, isolated QA, frozen targets, initial native evaluation,
replay, broader coverage, both locked confirmations, both same-backbone causal
controls and comparison, in that order. `--monitor` reports preparation stages
and existing step progress. Confirmation requires completed receipts for both
fixed endpoints; a publication without a closed receipt cannot unblock a stage.
A failed publication is retained in its owning attempt before a successful retry
replaces the root pointer. Interrupted optimization restores sharded model,
moments, RNG, schedule and exposure state; failed checkpoints remain intact.

Quality evaluation explicitly rebuilds the complete native context for every
proposal, in the checkpoint's BF16 dtype and math SDPA, without a KV cache. Native
commit1 is diagnostic and still computes physical8/all32. Causal controls also
rebuild their prefixes with math SDPA and frozen parameters. This uses the same
native prompt-only full-context API as training; it does not assert that all
training kernels are numerically identical. The earlier cached BF16 gate remains
failed and its tolerances are unchanged. These new measurements must not be
pooled with the prior FP32/cached study or used to claim a speedup. Actual decoder
traversals and all32 updates are checked during evaluation.

The new prospective free-disk floor is30GB, preserving the original settings'
20GB floor and every earlier experiment's50GB contract. With an82.5GB full state,
replacement needs two complete recoveries simultaneously. Final export follows
verified commit and pruning of the superseded active recovery, so the additional
staging bound is max(two recoveries, one recovery plus one export), plus64MiB.
An earlier arm's16.5GB final export and failed states remain charged against actual
free disk and the retained-tree caps. The observed starting free space was about
213.8GB; the second arm's declared peak is about181.5GB plus metadata/targets,
leaving the30GB floor. Actual admission rechecks parameters, memory and free disk
before each training attempt and every storage operation. This is a declared
bound, not a new measured8B recovery result. Failed states can prevent a retry;
no failed payload is removed or credited as free space.

| Resource | Per attempt | Per stage | Main phase aggregate |
| --- | ---: | ---: | ---: |
| Work units | 200,000 | 400,000 | 1,000,000 |
| Source positions | 80,000,000 | 160,000,000 | 400,000,000 |
| Answer/canvas positions, each | 1,000,000 | 2,000,000 | 6,000,000 |
| Retained bytes | 180,000,000,000 | 200,000,000,000 | 200,000,000,000 |
| Write bytes | 1,200,000,000,000 | 2,400,000,000,000 | 2,500,000,000,000 |

Each stage has at most two attempts and16MiB worker logs. A conservative read
reservation is2TiB per training attempt or128GiB per other stage, with2TiB per-
attempt/10TiB phase caps. It includes checkpoint verification, fingerprints,
loads and bounded target rereads; failed attempts retain their full reservation.
Independent metadata verification reserves2GiB/invocation, at most128 invocations
and256GiB aggregate. Inventory input is at most64 manifests,16MiB each and256MiB
combined; read/parse passes are bounded separately in preparation.

Authoring is a separate two-attempt phase with400,000 work units per attempt /
800,000 aggregate,1M source and answer/canvas positions per attempt /2M aggregate,
64MiB retained per attempt /128MiB aggregate and256MiB writes per attempt /512MiB
aggregate. Long authoring has at most10,000 candidates per family; short authoring
4,096 per family. The corpus is capped at2,000 records/16MiB. All preparation,
read, failed-attempt and main-phase ledgers remain separate and finite; they are
part of final enclosing verification. The final confirmation has256 fresh long
problems; fresh short retention has128 and development has256 long problems.

No policy in an old sealed experiment is changed. Full regression and actual
admission must finish before real preparation/model launch. Further source fixes
require a new source fingerprint and appropriate repeated validation.
