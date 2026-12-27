# Block8 earlier-position separation results

Both fixed 768-update fits, 7,164 ordinary evaluation passes and 15,360
ordered-child diagnostic canvases completed. The independent raw audit
and separate Astra 6.3 xhigh results review passed. The review recommends
withholding promotion of the early-position component and retaining
physical eight, commit eight for subsequent experiments.

## Matched intervention

T and E start from the identical P step-1,500 checkpoint with fresh
optimizer state and identical ordered practice. Each trains the original
251 selected tensors, containing 814,839,840 parameters. Both retain all
36 original blocks, 32 hierarchy updates, 16 cumulative-code losses and
the prompt-only forward interface. The intervention adds zero parameters.

Both duplicate the final hidden parent after original block eight.
Blocks 9–23 use rotary offsets (6,6) in T and (6,7) in E, with the same
duplicated-key mass correction and physical shapes. The children retain
individual paths while receiving the original shared coarse bridge.
Both use 232 answer-row layer inputs and 184 compact update cells per
native canvas. P uses 217 answer-row layer inputs. This matches T and E
for the trained positional comparison.

The practice package reuses all 2,199 frozen target rows and 768 ordered
eight-view batches per arm. Each sees 42,940 valid labels and 1,728 true
terminal anchors. Selected backbone and hierarchy peak rates are 2e-6
and 2e-5, with 20 warmup updates, cosine decay to 0.1 and clip one.
Native CE, 0.1 codec loss and 0.1 causal anchoring retain their definitions.
Full-size numerical calibration and both exact sharded continuation
proofs passed before fitting. [Experimental Decision Record](experimental_decision_records/EDR-0011-block8-early-position-separation.md).

## Complete sequences and language

A complete sequence family requires both siblings correct through genuine
EOS. Independent and doubled partition the movement bank. Native emits
eight positions in one traversal. Causal uses the same fitted backbone
with one emitted token per call. The original Qwen, P, D and S rows are
explicit identical-contract reuses. T and E contribute fresh measurements
on previously inspected development panels.

| Profile | Sorting /64 | Movement /64 | Independent /32 | Doubled /32 | Total /128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen causal, reused | 55 | 21 | 11 | 10 | 76 |
| P native, reused | 17 | 0 | 0 | 0 | 17 |
| D native, reused | 33 | 38 | 9 | 29 | 71 |
| S native, reused | 35 | 43 | 13 | 30 | 78 |
| T native | 33 | 37 | 10 | 27 | 70 |
| E native | 34 | 36 | 10 | 26 | 70 |
| T causal | 62 | 62 | 30 | 32 | 124 |
| E causal | 63 | 63 | 31 | 32 | 126 |

The primary E−T contrast has two gained and two lost independent
families. Its nominal 95% interval is −4 to +4 families. By movement
length, T→E is 1→1, 3→2, 3→3 and 3→4 out of eight families. Both admit
all 64 individual independent prompts. The registered requirements of
eight net gains, E at least 20/32, positive lower bound and improvements
at three lengths fail. The pooled contrast has seven gains, seven losses
and a nominal interval of −7 to +7 families.

The producer's primary strata include task, edit and movement length.
The proposal specifies movement length. The raw-audit qualification
records both. Independent movement has constant task and edit on this
roster, so both partitions give the same interval. The independent
review reproduced this correspondence.

T's 53-family gain over P approaches D's 54-family gain with the original
trainable parameter set. The shared practice and continued optimization
therefore remain central explanations for the earlier improvement.
T and E each trail S by eight pooled families on these tracking cases.
One fitting seed supplies limited evidence about differences between
training procedures.

| Profile | Long /64 | Short /32 | Legacy sorting /32 | Code /32 | EOS /96 | Arithmetic /11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen causal, reused | 63 | 28 | 31 | 32 | 96 | 7 |
| P native, reused | 43 | 26 | 12 | 31 | 96 | 6 |
| T native | 53 | 26 | 22 | 31 | 96 | 6 |
| E native | 55 | 26 | 23 | 32 | 96 | 6 |
| T causal | 64 | 28 | 32 | 32 | 96 | 8 |
| E causal | 64 | 28 | 32 | 32 | 96 | 8 |

Both new fits pass the declared same-mode language, functional-code,
EOS, late-label and arithmetic guards. Native late-label accuracy is
1,771/1,793 for T and 1,770/1,793 for E. The comparisons bind actual
prior L and the matched historical checkpoints. Original Qwen contributes
1,194 reused contracts from pinned Qwen3-8B revision
`b968826d9c46dd6066d109eabc6255188de91218`. Its causal decoding and
training history differ from the native profiles. Matched training
controls and independent confirmation remain necessary for stronger
architecture-attribution claims. [Baseline contracts](base_qwen_baseline.md).
[Publication comparison design](block8_publication_comparison.md).

## Ordered-state dependence and final-pair accuracy

The primary localization cohort has 198 unequal final-action pairs on
later independent movement canvases. A pair fails when either greedy
action is wrong. A collapse predicts equal IDs for unequal true actions.
The equal-action control has 58 separate occasions.

| Weights and condition | Unequal failures /198 | Collapses | Wrong actions /396 | Equal failures /58 |
| --- | ---: | ---: | ---: | ---: |
| T intact, sham or exchange | 34 | 25 | 42 | 0 |
| T with early rotary positions | 28 | 6 | 39 | 3 |
| T original folded route | 34 | 24 | 43 | 0 |
| E intact or sham | 32 | 20 | 42 | 5 |
| E child exchange | 88 | 76 | 99 | 0 |
| E with tied rotary positions | 54 | 48 | 59 | 2 |
| E original folded route | 58 | 51 | 64 | 2 |

E repairs ten and worsens eight unequal occasions relative to T, avoiding
two failures and five collapses. The nominal clustered interval for the
avoided failure rate is −3.13 to +5.45 percentage points. Both make 42
wrong actions. E adds five equal-pair failures against two allowed, and
adds four earlier-position errors. Localization misses the registered
twelve-failure and eight-collapse reductions.

E's exchange response is substantial. Intact execution avoids 56 failures
relative to exchange, with a nominal interval of 19.02 to 37.75 percentage
points. It avoids 22 relative to tied rotary positions, with an interval
of 5.88 to 16.67 points. All 32 equal-weight family margin differences
favor intact over exchange. The mean is 3.6945, with a nominal interval
of 3.1005 to 4.3208. T has an exact exchange null. These measurements
establish functional dependence on the ordered hidden difference under
the declared interventions.

The complete use conjunction fails its numerical qualification. At E
weights, the tied and original folded routes agree on 11,767/11,776
supported IDs, but unequal failures change from 54 to 58. The absolute
four-failure difference exceeds the declared limit of three. T agrees on
11,773/11,776 IDs and has zero net failure change. The folded bound and
the measured accuracy contrast retain their original definitions.

At fixed T weights, switching to early positions avoids six unequal
failures. That exceeds the frozen-geometry precaution's 80% threshold
against the positive two-event trained contrast. The 6/2 ratio is
unstable. A separate frozen-route free-decoding experiment is required
before interpreting a deployment benefit or an adaptation benefit.

The post-audit reporting supplement recounts all 15,360 sealed packets
and exposes full task/slot, digit-only, independent, doubled, equal,
within-canvas and cross-canvas tables. Its counts reconcile with all
audited condition aggregates. The independent reviewer checked all 413
supplemental paired entries. New intervals use 5,000 shared stratified
whole-family draws per cohort with seed 20261227. Zero-opportunity
families remain in the draws and undefined denominators are explicit.

Sorting shows 16→15 failures on 242 unequal final digit pairs and two
failures each on 14 equal pairs. Exchanging E's children increases unequal
sorting failures from 15 to 70. On 320 doubled-movement pairs, T's frozen
early-position switch increases failures from five to twelve. Functional
dependence and the normal-accuracy comparison therefore give different
information across these distributions.

## Structured solving and genuine choices

| Profile | Sudoku /8 | Graph /8 | Maze /8 | ConceptARC /4 |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen causal, reused | 0 | 2 | 0 | 0 |
| P native, reused | 0 | 4 | 0 | 0 |
| T native | 0 | 4 | 0 | 0 |
| E native | 0 | 4 | 0 | 0 |
| T causal | 0 | 4 | 0 | 0 |
| E causal | 0 | 4 | 0 | 0 |

All four new profiles miss the four-suite improvement criterion.
Original Qwen admits three graphs and no Sudoku or table-maze answers
under the frozen direct-answer contract. The complete-score difference
against Qwen is entirely graph. Historical separately causal-trained
controls also score 0, 4, 0 and 0 on matching older tasks.

T and E complete one and three Sudoku copies out of eight. Exposed solves
are 2/4 and 3/4, while free missing-digit accuracy is 116/328 and 104/328.
Correct-history replay reaches 240/328 and 244/328. Both miss the free
118-digit floor and adequate copy admission. Each native profile admits
two ConceptARC tasks and solves none, missing the 3/4 admission floor.
Both preserve graph accuracy and table-maze admission/progress. Their
solver-protection conjunctions fail.

| Native profile | Joint opening firsts /32 | Correct firsts /128 | Correct twos /128 | Through /64 | Joint eights /64 | Complete routes /128 | Directed pairs /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P, reused | 15 | 99 | 86 | 9 | 0 | 3 | 0 |
| D, reused | 6 | 87 | 82 | 5 | 0 | 1 | 0 |
| S, reused | 6 | 86 | 83 | 6 | 0 | 2 | 0 |
| T | 7 | 87 | 84 | 6 | 0 | 1 | 1 |
| E | 10 | 91 | 83 | 7 | 0 | 1 | 0 |

E meets relative nonregression against T. Neither recovers P's registered
opening skill. E drops eight correct first moves at action two, against
five allowed. T's single complete directed pair and E's zero remain far
below the twelve-pair rail criterion. Maze progress is 44/64 and 48/64,
compared with P's 48/64. Comparisons to the older concentrated 18/64
baseline retain their separate historical interpretation.

## Operations and qualification

The scientific source passed 1,268 full-suite tests, 44 dedicated actual
tensor cases, 111 focused geometry/resume cases and Ruff. The full run
had 21 optional skips and three existing warnings. Eighteen flag-gated
tensor cases passed in the dedicated cohort. Three CUDA-specific
software tests were skipped. Actual full-size calibration and both
selected-state continuation proofs supply their own measured evidence.

The first E evaluation load stopped before any case was scored at the
40-GiB physical/CUDA-free admission floor. Verified sharing of 289
byte-identical frozen shards with P recovered about 14.5 GB. The same
scientific source resumed with 55,502,512,128 bytes free. Both fixed fits
and all completed records were preserved. The 56-GiB allocator ceiling,
36/40-GiB cgroup envelope, zero worker swap, host thresholds and four-hour
inactivity checks governed the successful completion.

The first CPU audit stopped on an incorrect preparatory predecessor
driver binding. Its qualified retry used the authoritative closed R5
auditor. All 19 reachable helper definitions and the scientific analysis
functions matched the qualified versions. Failed audit, qualification
and observation-reader receipts remain recorded. The successful audit
rechecked all target tensors, complete weight payloads, training and
recovery traces, resource ownership, raw outcomes, diagnostics and
registered decisions. It performed zero model calls and zero generated
code executions. The additional task/slot reporting performed zero new
model calls and preserved the producer report and registered verdicts.

## Decision and evidence identities

The primary, localization, numerical-use, breadth, cross-task, solver
protection and overall component criteria fail. Language guards,
substantial shared continuation and near-D recovery pass. The separate
review supports retaining the common practice package provisionally,
measuring the frozen-geometry precaution and continuing evidence-led
Block8 work. Fresh8/fresh16 transition evidence remains required.
[Per-scale recipe ledger](training_recipe_ledger.md).
[Scaling plan](block_size_scaling_plan_2026-12-11.md).

One fitting seed and repeatedly inspected development families constrain
the inference. Event occasions, siblings and replayed positions share
families. The intervals are nominal and unadjusted for multiple
comparisons. Stronger claims require independent confirmation and the
declared architecture/training controls.

| Artifact | SHA-256 |
| --- | --- |
| Scientific source | `17a3eacd8036601cbb78c7d07bee9bd757fa36609918a1b7c368355d86a4feb7` |
| Resolved plan | `0922bf6a38b4682e0a29b1c8a54f0fc36aa8e53cc7e899f6434b0127d6e468e9` |
| Producer report | `539ddf3c3806e8ac40dc93d1eedeb689e3e85272f91308226d0916be5753bfef` |
| Independent raw audit | `030abb5bf1206ba0fdb765d224ac3ae89abc6af80ce7eb9371757f7d1abd8163` |
| Raw-audit qualification | `74baac24c10197f635e7b86d0d14c9f123a847af1bc5da1e59ec9af3e13d1519` |
| Task/slot reporting supplement | `14e68d39fd1de43959434308a10038c1b14983a8a5dbd464979ba693a861aa14` |
| Separate Astra results review | `9caf4bc023e0c5276e90e9d2732d38bfe44b2a1ff0d886651f2d145679013308` |
| Separate review receipt | `a7cb9309c1d599d1958a5b65d593ede1eb5c1d250d8da7c0573dc28e6d7f4053` |
