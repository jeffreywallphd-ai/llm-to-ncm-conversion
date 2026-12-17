# Completed four-mode hierarchical Block8 diagnostic — 2026-12-09

Full-eight-token generalization remains the main measured limitation. The same
adapted backbone scores247/256 fresh canonical long problems with causal AR,
versus220/256 with native eight-token commitment. Physical8/commit1 also scores247.
All modes fit the128 actual long training examples, apart from one original-Qwen
AR sorting failure. Correct-prefix probes locate errors within native proposals,
especially their later slots. These results support keeping the hierarchy while
testing broader problem coverage with the eight-token objective held fixed.

## Complete-answer outcomes

Every outcome uses the original strict answer contract and genuine EOS. Code
requires the requested standalone format and eight pinned isolated function tests.
All3,072 answers reach genuine EOS. There are768 conversations in512 logical
groups; the two fresh-long wording variants share256 underlying problems.

| Cohort | Native8 | Physical8/commit1 | Adapted causal AR | Original Qwen AR | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-in long | 128 | 128 | 128 | 127 | 128 |
| Fresh long, canonical wording | 220 | 247 | 247 | 253 | 256 |
| Paired fresh long, new wording | 217 | 245 | 244 | 239 | 256 |
| Fresh short | 99 | 112 | 115 | 99 | 128 |

Primary native8-minus-adapted-AR effect is**−10.55 percentage points**, with
registered family-stratified paired95% case interval**[−12.89,−8.20]**: zero gains
and27 losses over256 fresh canonical problems. The paired wording cohort also
shows27 losses and zero gains, but is dependent evidence on those same problems.
Native8-minus-native1 is−10.55 points on canonical and−10.94 on new wording.

Adapted-AR minus original-AR is−2.34 points on canonical long problems, interval
[−4.69,+0.39], and+1.95 on new wording, interval[−1.56,+5.47]. These do not prove
equivalence or absence of backbone regression. Adapted AR improves short outcomes
by16 cases, while the canonical long loss concentrates in sorting. Broad backbone
collapse is not supported by these cohorts. Native1 changes prefix refresh and
proposal work together; its improvement does not isolate a mechanism or establish
a quality-matched speed benefit. All16 registered contrasts are retained.

## Error concentration

| Fresh canonical family | Native8 | Physical8/commit1 | Adapted AR | Original AR | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sorting16 | 0 | 23 | 23 | 29 | 32 |
| Clamp function | 29 | 32 | 32 | 32 | 32 |
| Branch function | 31 | 32 | 32 | 32 | 32 |
| Each of five other long families | 32 | 32 | 32 | 32 | 32 |

The remaining families are chain/list functions, copying32 values, fields8 and
JSON16. All16 held-in sorting examples pass at native8. Every fresh canonical
strict native8 failure has at least one incorrect prediction in the canonical
correct-prefix oracle. Exposure to an already-wrong history is therefore
insufficient as the sole explanation. This does not exclude additional rollout
effects or identify an architectural cause.

The following posthoc family view averages within conversation before averaging
over the32 sorting problems; each slot has192 valid reference observations.
Correct-prefix probes include earlier gold blocks, with no future labels entering
the native forward API. Ordinary causal scoring additionally sees earlier gold
tokens inside each block, so its information advantage must remain explicit.

| Native slot | Fresh sorting correct-prefix accuracy | Mean conversation NLL |
| --- | ---: | ---: |
| 1 | 100.00% | 0.0033 |
| 2 | 97.40% | 0.0696 |
| 3 | 95.83% | 0.2824 |
| 4 | 92.19% | 0.4084 |
| 5 | 91.15% | 0.4368 |
| 6 | 85.94% | 0.6167 |
| 7 | 90.63% | 0.4285 |
| 8 | 82.81% | 0.7748 |

Across all256 canonical long problems, native slot1 is100% and slot8 is96.67%;
adapted causal slot8 is99.80%. Aggregate token scores hide the sorting failure.
All32 native sorting failures first diverge in slots2–8. These lexical deviation
positions are descriptive, not independent samples or causal attributions.

Rewording reduces native8 by three cases, native1 by two and adapted AR by three.
Original AR loses14 net cases, including12 chain-function failures and two sorting
losses. A template effect is consequently not specific to the hierarchy. Native8
short failures remain in arithmetic, reverse and sum; retain their exact counts
and instruction-format criteria in subsequent retention checks.

## Execution, precision and independent verification

The fixed checkpoint is reference seed20261206 expanded update1,000, selected by
rule before evaluation. Its source BF16 fingerprint isef098441…; matched FP32
execution isae52efc8…. All four modes use FP32 math SDPA with TF32 disabled.
No optimizer updates, codec updates or target regeneration occur in this study.
Native proposals preserve physical8, all36 backbone layers and all32 hierarchy
updates. AR controls never correct or select native answers.

The failed BF16 raw-logit gate remains preserved. A separate numerical calibration
motivated the explicit FP32 successor; it did not relax tolerances or explain
quality errors. All96 full-study cache comparisons pass before answers, with no
argmax disagreements or outside-tolerance logits. Full software validation passed
897 tests, three optional skips and Ruff; three existing fork warnings remain.

Actual model session73331 exited0. Four independent mode audits verify all768
cases each, including contracts, token decoding, EOS, strict scores, oracle labels,
true tails, geometry and numerical identities. Stored isolated outcomes are
verified without running generated Python on the host. The final aggregate audit
verifies3,172 result artifacts and recomputes all16 contrasts/80,000 bootstrap
replicates. It checks closed elapsed/work/write ledgers, actual calls, retained
storage, log caps and the carried failed BF16 attempt.

Current work is242,068 budget steps:160,662 actual backbone traversals,1,406
isolated code checks and80,000 bootstrap work. The separate failed BF16 attempt
adds three traversals/steps,211 source positions and16 answer/canvas positions.
The first aggregate verifier incorrectly omitted isolated scoring from its work
identity and failed. Its source, attempt and512MiB read reservation remain
preserved. The corrected second CPU verifier passes within the same two-attempt/
1GiB aggregate read allowance; model outcomes, research attempts and caps did not
change. This was a verifier accounting error, not a model rerun.

Authoritative root:
`runs/block8_commitment_diagnostic/20261208-four-mode-fp32-r3`.
Use `results-diagnostic.json`, the completed attempt's `analysis.json`/`receipt.json`,
`validation/completed-study-audit.json`, all four completed-mode audits and
`validation/completed-descriptive-results.json`. The latter family/slot analysis
is explicitly posthoc. Failed predecessors and immutable resolved settings remain.

## Next decision

Select a bounded fourfold coverage pilot from this same fixed export, with fresh
optimizers in both arms: replay the existing128 long problems versus a512-problem
bank containing those128 plus384 new problems, balanced across the same eight
families. Keep the task mixture, canonical wording, eight-token commitment,
all32 updates, frozen teacher/codec, loss weights and supervised-position budget
matched. Use1,000 fixed optimizer updates per arm, with interim development checks
and a separate fresh final confirmation panel. This is the next selected design;
implementation, full tests, admission and launch remain pending.

This tests whether the generalization gain from earlier coverage expansions
continues beyond16 examples per long family. Complete held-in fit, repeated
coverage gains across three seeds and errors on new values support this choice.
The slot measurements make a block-objective ablation the next alternative if
coverage plateaus. Keep later-slot correctness, complete sorting outcomes and
short-task retention visible; do not accept a gain obtained only by reducing
commitment. Current fresh diagnostic problems are now observed development evidence
and must be excluded from the new training/confirmation banks.

The [next pilot design](block8_coverage_scaling_pilot.md) records its controls and
implementation requirements. These synthetic shared-family tasks do not establish
broad instruction quality, unseen-family or length generalization, novelty or
production speed. Paired case intervals exclude training-seed uncertainty. The
standing experimental goal remains active.
