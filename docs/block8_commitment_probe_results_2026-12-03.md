# Two/four-token feedback probe — 2026-12-03

The experiment completed all five jobs successfully by 21:27 UTC, with one
attempt per job and no optimizer updates. It produced 256 new responses from
the original step-20,000 and offline-500 exports and compared them with 256
immutable prior one/eight-token responses on the same 64 conversations.

**Two-token commitment is the strongest intermediate setting tested, but useful
block generation remains unreliable.** Four-token commitment introduces more
repetition, malformed language, incorrect quantities and broken code. One-token
feedback remains the clearest diagnostic reference. These results support a
controlled block-coordination adaptation experiment while retaining the hierarchy;
they do not establish a successful eight-token generator or an architectural limit.

All conditions compute the complete eight-slot native canvas and all 32 physical
hierarchy updates. Only the declared prediction prefix enters the causal text
cache. Discarded-slot EOS cannot stop decoding. There is no drafter, teacher
verification or autoregressive correction. The model, codec and tokenizer remain
fixed; offline-500 is the existing 500-update continuation from the 20k weights.

## Core observations

Each condition has 64 responses and a common 256-emitted-token cap. Widths marked
with an asterisk are reused prior controls, not fresh replications. Generation
times are sums across the 64 prompts and exclude model loading.

| Export | Tokens committed | Identical run ≥32 /64 | Periodic span ≥32 /64 | Genuine EOS /64 | Scalar reference agreement /15 | Python syntax /8 | Generation minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 20k | 1* | 0 | 1 | 37 | 2 | 7 | 33.53 |
| Original 20k | 2 | 1 | 6 | 38 | 2 | 2 | 16.17 |
| Original 20k | 4 | 7 | 20 | 31 | 0 | 0 | 8.61 |
| Original 20k | 8* | 30 | 39 | 25 | 0 | 0 | 4.74 |
| Offline 500 | 1* | 0 | 1 | 40 | 3 | 7 | 33.65 |
| Offline 500 | 2 | 1 | 6 | 36 | 1 | 2 | 16.40 |
| Offline 500 | 4 | 11 | 23 | 29 | 0 | 0 | 9.40 |
| Offline 500 | 8* | 35 | 38 | 26 | 0 | 0 | 4.68 |

The primary endpoint counts at least 32 consecutive identical token IDs. The
secondary periodic endpoint detects a repeated token pattern with period 1–8,
at least two complete cycles, and a contiguous span of at least 32 tokens. It can
include punctuation/formatting and misses longer-period or semantic repetition.
Neither endpoint measures useful task completion. There were no empty answers.

Median emitted lengths for widths 1/2/4/8 were 120.5/122/256/256 for original
and 142.5/153.5/256/256 for offline. EOS therefore does not mean equivalent content
or equal opportunities for repetition. Scalar reference agreement lacks verified
gold across all 15 eligible prompts; Python syntax is not functional correctness.

Two-token output has near-one-token stopping and short-period repetition rates,
alongside a pronounced code-quality drop. Four-token output improves the declared
long-run endpoint relative to eight tokens but retains substantial degeneration.
The observed time/call tradeoff does not select a useful deployment policy.

## Declared paired contrasts

Differences are commit-two/four minus commit-eight within each checkpoint.
The four predeclared contrasts use 10,000 shared reference-length-stratified
whole-conversation bootstrap draws, approximate 98.75% intervals, exact McNemar
tests and Holm adjustment across the four tests.

| Export / contrast | Difference, percentage points | Approx. 98.75% interval | New / removed long runs | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Original: 2 minus 8 | −45.31 | [−59.38, −31.25] | 0 / 29 | 1.12e−8 |
| Original: 4 minus 8 | −35.94 | [−50.00, −21.88] | 1 / 24 | 3.10e−6 |
| Offline: 2 minus 8 | −53.13 | [−64.06, −40.63] | 0 / 34 | 4.66e−10 |
| Offline: 4 minus 8 | −37.50 | [−53.13, −21.88] | 2 / 26 | 3.10e−6 |

Four-token decoding introduced new failures on some prompts despite its lower
aggregate rate. These exploratory intervals condition on the old development
cohort and fixed exports. Repeated inspection, reused controls and one training
seed per recipe prevent confirmatory population, seed-robustness or architecture
claims. No formal equivalence to one-token decoding was tested, and there is no
semantic-quality winner between the two checkpoints.

## Independently derived math and isolated code checks

Before launch, exact prompt-ID hashes bound the binomial answer `(7,21)`, the
block-count answer `6`, and eight trusted tests for one Caesar-cipher function.
Math agreement follows the frozen final-line parser; valid alternative
presentations can be missed, and the metric does not validate all reasoning.

| Export | Commit width | Gold final-answer agreement /2 | Cipher function evaluation |
|---|---:|---:|---|
| Original 20k | 1* | 0 | 8/8 tests passed |
| Original 20k | 2 | 1 | Not executed: syntax error |
| Original 20k | 4 | 0 | Not executed: no closed code block |
| Original 20k | 8* | 0 | Not executed: no closed code block |
| Offline 500 | 1* | 1 | 8/8 tests passed |
| Offline 500 | 2 | 0 | Not executed: syntax error |
| Offline 500 | 4 | 0 | Not executed: no closed code block |
| Offline 500 | 8* | 0 | Not executed: no closed code block |

Only the two prior one-token functions were admitted and executed. Both passed
the eight lowercase-input tests inside isolated Bubblewrap namespaces. Code
admission failures remain untested/unknown functional outcomes, rather than
fabricated zero-of-eight execution results. Static inspection nevertheless shows
that the new cipher answers contain invalid or incomplete code. All binomial
responses omit the requested final pair; the two passing math records are the
original two-token and offline one-token block-count answers.

This code check evaluates an extracted standalone function through the positional
API `(message, offset, direction)` under a narrow AST/call policy. It excludes
module setup and demonstrations and does not cover general Python or uppercase
inputs. A functional pass cannot validate a claimed example output: the earlier
review found incorrect demonstrations even for these passing one-token functions.
No model-generated Python executed in the host environment. Namespace isolation,
AST admission, executable hashes and per-invocation resource limits are recorded
in [the frozen protocol](block8_commitment_probe.md).

## What the selected examples show

An unblinded AI inspection covered all 24 new answers for the six previously
selected prompts, using rubrics frozen before launch. This is descriptive, not
human review or a population-quality estimate.

- **Fiction:** all four new answers fail the requested navy treason/sabotage
  scene. Original two-token output instead repeats an off-task wasp sentence.
  Its long phrase illustrates repetition outside the period-eight detector.
- **Binomial math:** two-token output has more readable structure but still
  makes algebra/exponent errors and fails to give the two requested numbers.
  Four-token output corrupts notation and wording further. This is not only
  an output-cap problem or correct reasoning awaiting a final answer.
- **Code:** both two-token functions contain the invalid statement
  `if += alphabet:`. Four-token answers have malformed/incomplete code and long
  repetition. Reduced identical-token runs do not establish executable code.
- **Block counting:** original two-token output completes the correct total six.
  Offline two-token output computes the distributed total but stops before the
  remaining total. Four-token output corrupts quantities and arithmetic; the
  offline response finishes with eleven.
- **Short responses:** two-token medical/movie answers retain recognizable
  risk/rationale language with degraded grammar. Four-token versions are more
  garbled or looping. No clinical correctness was validated.

These examples make the remaining within-block coordination problem concrete.
The hierarchy can still produce substantially better text with one-token
feedback, while even committing two predictions yields broken exact grammar.
The experiment does not determine whether training/data changes alone
can close that gap or isolate which internal hierarchy component needs adaptation.

## Validation, cost and recovery

The full offline CPU suite passed **771 tests, with three skipped**; Ruff passed.
Focused checks exercised actual tensors, positions/cache geometry, all hierarchy
updates, committed/discarded EOS, frozen parameters, reserved work, sealed-source
workers, interrupted-case recovery, gold scoring and real namespace software
fixtures. Software fixtures are separate from these real inference observations.

A bounded final audit verified source/configuration identities, all 256 new and
256 control case records, exact paired rosters, cache lengths and proposal/work
counts, EOS, 24 task-check records, closed attempts and matching aggregate ledgers.
It found no discrepancies. There were no real retries, source corrections, model
downloads, codec fitting, generator updates or locked-test accesses.

The four new conditions used 29,466 native/cache calls. Analysis added 10,000 CPU
bootstrap units and two isolated code invocations: 39,468 charged units total.
Visible-position charges were 7,056,017, and answer/canvas charges were 116,840.
Worker elapsed observations summed to 3,110 seconds, approximately 51 minutes
50 seconds; new generation alone totaled approximately 50 minutes 34 seconds.
Retained experiment files were approximately 4.75 MB at the audit observation.
All stayed within the sealed work/storage/write caps and four-hour inactivity
policy, with no absolute-hour cutoff.

Generation times and call counts concern these serial observations, with different
stopping/length behavior and reused prior controls. They are not an external
autoregressive baseline or a controlled architectural speed claim. Every policy
still pays for all eight native prediction slots.

## Recommended next experiment

Keep one-token inference as the quality diagnostic and use **two-token
coordination as the starting point for a controlled adaptation pilot**, preserving
the eight-slot hierarchy and frozen codec. Start from the original 20k checkpoint
for a clean comparison and retain offline-500 as a fixed reference; this panel
does not establish that its extra 500 updates yield a better new-policy model.

First gate the intervention on **complete-answer overfitting with actual rollout
feedback**, not only independently teacher-forced blocks. Include exact short
answers, code, genuine EOS and appropriate prefix offsets. If that gate succeeds,
test a small, predeclared adaptation/curriculum toward four/eight-token commitment,
with one-token quality anchors and evaluations at all four widths. Change one
training mechanism at a time. Build a separate adequately scored development
comparison with broader independently checked math, isolated trusted code tests
and completion/instruction rubrics before a longer run.

Four-token output is not ready as a quality-preserving replacement, and this
evidence does not motivate more codec training or a long unchanged eight-token
continuation. No further training experiment has been launched by this report.

Evidence: [protocol](block8_commitment_probe.md),
software validation (`docs/block8_commitment_probe_validation_2026-12-03.json`, local artifact),
observations (`docs/block8_commitment_probe_observations_2026-12-03.json`, local artifact),
artifact audit (`docs/block8_commitment_probe_final_audit_2026-12-03.json`, local artifact),
raw comparison (`runs/block8_commitment_probe/20261203-width2-4/results-compare.json`, local artifact)
and selected-example notes (`runs/block8_commitment_probe/20261203-width2-4/qualitative_notes.json`, local artifact).
