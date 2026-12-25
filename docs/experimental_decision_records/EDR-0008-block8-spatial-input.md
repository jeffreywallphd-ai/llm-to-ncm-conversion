# EDR-0008 — Block8 spatial input and crossed-format execution

Status is Completed. The fixed endpoint, crossed matrix and raw audit
closed on 2026-12-25.

## Decision and scientific purpose

Accept the separate Astra 6.3 xhigh planner's representation experiment
after the closed EDR-0007 audit and results review. Train one new fixed
1,500-update endpoint from uniform1000 using a reversible table of maze
rooms, coordinates and open corridors. Cross the new endpoint and the
closed Exposure endpoint over raster and table inputs. Measure local
binding, changed remote walls, adjacent emissions and complete execution.

This test offers a substantial information gain at one additional fit.
Both preceding native models solved the same 2/128 short routes and
0/64 paired exact first eights. Both selected only 7/44 away openings
correctly. Same-weight causal decoding preserved repeated adjacent moves
more reliably and shared the spatial errors. The tested state coefficient
added no goal-solving benefit. Test addressable spatial input before
assuming a correct internal route.

A new block-interaction mechanism becomes more informative after reliable
first decisions coexist with native sequence errors. A broad certified
operation curriculum or learned relational encoder becomes more informative
if explicit local topology yields only local shortcuts. Matched causal
fine-tuning and a retrained hierarchy ablation remain attribution
requirements for stronger architectural claims. Repeating coefficient,
exposure or renderer sweeps has lower priority after this test.
[Closed evidence](../block8_goal_state_results_2026-12-24.md).

## Initialization and one changed training factor

The new endpoint P and historical Exposure E start independently from the
same uniform1000 weights with fresh optimizers. E has already completed
the identical semantic schedule. Verify that identity before reusing it.
The initial weight fingerprint is
6219038e9f5ecf9bea1174819cbe8925e58c4bc507995adae47f00cce9070f52.
E's fixed fingerprint is
956ca08d3fcf5ca9fd656e21b062a2ad2444e84f35d6b2b311b2c29e14cfcb8d.

Preserve the 1,500 ordered updates of eight views, 12,000 total views,
79,669 valid labels, 3,889 genuine EOS anchors and all original answer IDs,
offsets and masks. Change all 494 maze training prompts, including five
dormant rows. The other 1,193 rows remain byte-identical. Verify the
semantic exposure digest
3d68bdd89814fc72d2081b76003605f5af88b833228363345593a61f8bcc847d.

Use physical8, commit8, latent width384, four initial queries, the original
4-to-8 resolution schedule, 36 backbone layers and all 32 hierarchy updates.
Train the same 72 Q/V matrices and 179 hierarchy tensors, totaling
814,839,840 parameters. Keep activation checkpointing, BF16 deterministic
execution, stochastic optimizer writes and the original optimizer,
scheduler, seeds, batch and clipping policy.

The objective is native CE plus 0.1 times all 16 cumulative codec losses
and the 0.1 causal anchor. Retain the zero-coefficient state graph when
reusing the matched implementation. Any direct zero-state path must pass
loss and selected-gradient parity against that graph before use.
Do not add a positive state coefficient.

Native source positions are 5,347,808 and anchor source positions
5,319,477, about 19% above E in total. Semantic exposure is matched.
FLOP equality is unmeasured. Maximum native training length remains 2,329.
Persist step 10 and every 250 updates, including the fixed final endpoint.

## Reversible public input

Render only the public maze cells, start and goal. Emit a fixed-order row
for every odd interior room, with zero-based cell coordinates and four
N/E/S/W columns containing an open direction or X. State that one move
is one cell and rooms are two cells apart. Repeat the start room's ports
and state the goal coordinates. Use the exact text, spaces, ordering and
chat wrapper in the accepted proposal.

The renderer receives no reference route, distance, selected branch,
dynamic state, continuation cursor or answer length. Independently invert
the table to the identical public grid and endpoints. Check opposing
ports, closed perimeter, every room and coordinate, then re-render.
All 494 training and 228 original evaluation maze records pass the
planner's geometric witness. Preserve the 12 route-only copy/fit prompts
without adding hidden boards or duplicate table cases.

The 494 new prompt contexts require fresh frozen teacher/codec targets.
Verify and reuse the other 1,193 original row contracts. Check eight actual
alignment witnesses, absolute answer offsets, future-token invariance,
true EOS and tensor shapes. Target codes and labels stay outside the
prompt-only forward.

Independent preparation must reproduce the following canonical digests.

| Witness | SHA-256 |
| --- | --- |
| 494 sorted training IDs and table prompt IDs | 2fb35af36a52f22183b1742b4e919f1c5d358739027ab4bd32e3ff8750e05ec6 |
| 216 original evaluation IDs and table prompt IDs | c505e3ebbd2466cf1baeaed0fa8ee17fa4a062b65a29011b735ecb969b756525 |
| 216 unchanged answer-ID arrays | 4acae609f1d07b0aa00b253568822858aca2263f017eab891dce2f5170115076 |
| Added 64 ordinary-fit member IDs | 7c5630ec978ab5d62599d3dfc2d8f0bc5df5d5e8b87751f8404e14e490108352 |
| 39 selected wall switches | 21089927f131f7cbcb59aea0243b332b8237414889822a504d84e181bd746853 |
| Switches with both prompt and answer IDs | 47aabad60ff4184d9ac4d2a9594b1500313945a67f0797dc4586de64f46d8701 |

## Crossed evaluation and diagnostic data

Evaluate E/raster, E/table, P/raster and P/table. Native free is primary.
Include correct-block-prefix replay and same-weight causal free. Use the
existing uncached Math SDPA BF16 greedy non-thinking policy and its
context, blocked-token, genuine-EOS and output limits. A native canvas
has one original traversal. Every result binds the checkpoint, semantic
case, representation, actual prompt, source and resource contract.

Keep all 420 original questions. Add two nonfocal training pairs in each
of 16 strata, selected by the proposal's frozen hash rule, giving 32
ordinary-fit pairs plus the original eight focal pairs. Keep exposed fit
separate from held-out generalization.

Derive all 39 wall switches solely from topology and independently
certified routes. Opening and closing one corridor preserve endpoints,
their incident ports and shortest path length while changing the correct
first direction. Apply the exact deterministic enumeration and blocked-root
rules. All table pairs have equal token length and four changed token IDs.
Only nine raster pairs have equal token length. Pair each switch with
its source family. These cases overlap 39 of the 64 development families.
They provide dependent diagnostic evidence.

| Endpoint | Fresh passes | Exact core reuses |
| --- | ---: | ---: |
| P in three modes on 842 prompt sequences | 2,526 | 0 |
| E in three modes on 422 new sequences | 1,266 | 1,260 |
| Pinned base Qwen causal on 422 new sequences | 422 | 420 |
| Total | 4,214 | 1,680 |

Carry complete audited historical context with 9,096 reuses only when its
full ownership chain verifies, including those 1,680 core rows once.
Otherwise label historical summary citations separately. Measure each
changed Qwen contract once and carry matching results forward.

All four required suites, language, sorting, functional code, arithmetic
and genuine EOS remain in the evaluation. Show the unchanged-raster
legacy panel and the separately named table view. No route-only copy
prompt gains a hidden maze. Bind original semantic IDs through any
representation-qualified storage key and verify the bijection.

## Development decision gates

- Primary P/table execution requires at least 122/128 admissions, 8/64
  paired exact first eights, six net gains over each E/raster and E/table,
  positive net in both pivot strata and three detour-family successes.
- Partial progress requires a one-move mean paired-prefix gain and six
  net through-turn pairs over both controls, with two opening and two
  later gains. Report it separately from complete solving.
- Ordinary exposed fit requires 60/64 admissions, 8/32 paired exact eights,
  12/32 through-turn pairs and three J8 successes in each pivot stratum.
  With adequate admission, at most 2/32 J8 and fewer than 6/32 through
  classify failure to acquire execution at this dose.
- Remote sensitivity requires 74/78 admissions, 6/39 jointly exact
  two-move openings, four net gains over both controls, positives at
  both sizes and two successful pairs containing an away opening.
- Local binding requires 122 admissions, 110 legal openings, 16/44
  correct away openings including 5/17 with an open toward distractor,
  74/128 correct first moves and twelve net gains over E/raster.
- Report dropped correct first moves, adjacent equality at all four
  transitions, common-correct cases across modes, exact prefixes and
  wall versus open-branch errors. Equality alone has a trivial constant
  baseline. Use the proposal's registered coordination-gap flag.
- Complete solving requires 8/128 individual solves, six net over both
  controls, two paired solves, a long solve and an away-at-pivot solve.
  Keep the original wall-transfer and legacy maze-progress gates.
- Require the original graph, exposed Sudoku and free/correct-prefix
  Sudoku floors, eight legacy maze admissions and three ConceptARC
  admissions. Keep five-point same-mode retention, one-point late-language
  retention and the native/causal arithmetic floors. Report every guard.
- A provisional maze-input component needs fit, primary and complete
  solving, remote sensitivity, both legacy transfers and all candidate
  protections. A cross-suite claim additionally requires the original
  four-suite gain. The failed historical Exposure guards stay visible.

Use 5,000 whole-family resamples at seed 20261224. Preserve complete
four-cell tuples for interactions, original size/distance/pivot/detour
strata and family dependence for switches. Report paired gains, losses,
ties, nominal intervals, sparse support and one-seed limitations.
Independent confirmation and matched trained architecture controls remain
requirements for stronger claims.

## Finite implementation and resource admission

Compose shared implementation in src/ncm_lab. Freeze the executable and
resolved plan after witnessed preparation. Full pytest and Ruff, actual
tiny-Qwen geometry and gradients, all 32 updates, all 16 frozen target
losses, label/EOS alignment and normal-entrypoint metadata admission must
pass before GPU work. Then verify exact fresh-process selected-optimizer
recovery through updates two and three at maximum and mixed geometries.
Verify exports before eligible successful recovery retirement.

| Scope | Prospective enclosing limits |
| --- | --- |
| CPU preparation | Two attempts, 2 GiB reads, 256 MiB writes/retained artifacts, 65,536 files, 50,000 candidates, 100 million solver nodes, 10 million tokenizer positions, 7,200 seconds aggregate |
| Software validation | Two host attempts, 10,800 seconds each and 21,600 aggregate, eight GiB live scratch, 48 GiB writes and 256 GiB reads aggregate |
| Scientific fit | 1,500 updates, one diagnosed resume with at most 250 replayed updates, 14,000 native/anchor/backward traversals per counter across fit attempts |
| Frozen targets | 494 new rows and eight witnesses, 544 teacher calls per attempt, 1,088 aggregate, verified cache carry on resume |
| Fresh evaluation | 4,214 required, 4,480 including bounded repair, 250,000 traversals and 140 million source positions aggregate |
| Whole worker workflow | 320,000 work steps, 220 million source positions, 1.6 million answer/canvas positions, 256 GiB writes, 36 GB incremental live storage |
| CPU comparisons and audits | One diagnosed repeat per phase, aggregate 40 million solver/replay nodes, 320 million resampled family selections, eight GiB reads, 512 MiB writes, zero model calls |

The immutable accepted proposal specifies per-attempt and per-model
subcaps. Enforce them alongside enclosing limits. Stage evaluation is
split into P's 420 old questions, P's 422 new questions, E's 422 new
questions and original Qwen's 422 new questions. Do not reset consumed
caps after a failure.

Use one GPU worker and its independently bound guardian, 56 GiB CUDA,
36/40 GiB cgroup high/max, zero worker swap and 16/12/8 GiB host
thresholds. Use four-hour durable-progress inactivity checks during
full execution. Observe elapsed time and update step ETA every ten steps.
Bound guardian observations at 200,000 per service attempt and 300,000
aggregate. Do not impose a fixed elapsed cutoff during progressing fits.

The prospective full envelope needs 75,339,934,592 free bytes, including
36 GB worker growth, eight GiB validation scratch, 0.75 GB other CPU
receipts/archives and a 30 GB reserve. Recount actual retained bytes,
atomic overlaps and external growth before admission. The last measured
free space was 76,219,473,920 bytes after verified closed-export sharing.
Verified archival of closed software fixtures may improve headroom.
An export retry can exhaust storage even when an attempt remains.

Use the established AST-admitted sandbox and trusted fixture under the
actual worker profile. The previously rejected additional host namespace
diagnostic remains unexecuted. Preserve that limitation and its receipt.
It supplies no new isolation evidence. Generated programs remain inside
the repository's isolated scoring entrypoint.

## Outcome branches and recipe learning

Credible protected solving and remote sensitivity lead to independent
generator and seed replication with trained architecture controls.
Strong E/table with little P/table increment favors a presentation effect.
Local-only gains lead to broad operation learning or relational propagation.
Reliable first decisions with native sequence losses lead to a task-general
block-interaction test. Good exposed fit with poor held-out execution leads
to a transfer study. Weak fit and binding prompt a wider strategy review.
Retention, resource or software failures require their own diagnosis.

End the renderer-tuning sequence after this discriminating test. Record
actual outcomes and supported components in the recipe ledger. Continue
at physical8. Fresh8 and fresh16 from pinned Qwen, and subsequent measured
scaling toward 512, remain gated on execution, transfer and feasibility.

## Frozen prelaunch evidence

The results review has SHA-256
6293ab19b845f5a2149a74819a25f24ce0ed40d393b6e521919a2e0f2d78c8c5.
The separately accepted full proposal has SHA-256
941641068676f5a9f6dc11e7a9de2b88a0683499e0f1ddb594d67cbc82727768.
Its preprocessing and tokenizer checks are software witnesses.
Model outcomes were pending at the accepted snapshot.

## 2026-12-24 implementation admission

Preparation reproduced the frozen training, evaluation and wall-switch
witnesses. Its encoding check was corrected to preserve the existing
language tracking format, with the failed attempt's usage carried forward.
The complete software comparison fixture covers 4,214 fresh bindings and
9,096 audited historical context bindings.

A prospective long-loop check found that expanded per-action Boolean
lists could produce a 23.196 MB report. Lossless binary flag strings reduce
the conservative report proxy to 13.920 MB, including two MiB of padding,
within the sixteen-MiB reader allowance. Correct-history reporting covers
later blocks, slot alignment and genuine terminal EOS separately for
held-out, focal-fit and ordinary-fit queries.

The source-only operational rebind preserves the completed data artifacts,
semantic schedule, optimizer, forward geometry, fixed endpoint and decision
gates. Its source delta is restricted to analysis and preparation routing.
All earlier preparation and validation usage carries into the enclosing
budgets. The earlier full test was stopped after 2,138.40 seconds for this
repair. Full regression passed 1,158 tests with eight skipped and three
existing fork warnings in 5,087.32 seconds. Five actual tiny-Qwen tensor
checks and repository-wide Ruff pass on the same source. The guarded
workflow launched into target construction. Full-size recovery, fitting
and evaluation were pending at that admission.

## 2026-12-25 outcomes and recipe decision

All eleven workflow stages, the 1,500-update fit, 4,214 fresh passes
and lifetime-bound guardian closed successfully. Exact full-size
selective continuation through updates two and three passed at native
geometry 2,329. Raw audit reproduced the report and verified the actual
frozen target tensors, scoring, replay geometry and ownership chain.
The separate Astra 6.3 xhigh results review completed. Its SHA-256 is
9f854a3c5317dc526443eba66958878ac29954394cb6c59c9858ed8c08a8fc97.

P/table native yields 128/128 legal openings, 99/128 correct firsts,
0/64 paired exact eights and 3/128 complete goal routes. The legacy
maze-prefix transfer gate passes, with 48/64 capped non-revisiting moves.
Ordinary exposed fit is 0/32 J8 and 4/32 through-turn pairs. Remote
switches give 1/39 exact two-move pairs. The partial gate misses its
later net gain against E/raster, and local binding misses the open-toward
distractor floor at 3/17. Complete solving and protected sorting, Sudoku
and ConceptARC criteria fail. Recipe promotion and width progression
remain conditional.

The post hoc label-only witness fixes odd choices and ignores duplicate
slots. It finds zero held-out and ordinary-fit pairs with all odd choices
correct. State-dependent branch choice therefore needs explicit attention
alongside the measured native duplicate losses. The evidence activates
the broader operation-learning or relational-computation branch of this
EDR, with task-general interaction as another substantive alternative.
The separately dispatched planner will compare those opportunities.

Current freshness is supplied by audited stage owners. P has 2,526 fresh
passes, E 1,266 fresh and 1,260 exact core reuses, and original Qwen 422
fresh and 420 exact reuses. The frozen report's legacy aliases inherit
historical parent freshness fields. The separate ownership supplement
qualifies them. Its metadata-only retained-capacity failure is preserved
and carried into the completed repair. Raw model outcomes retain their
frozen report and audit references.
[Detailed results](../block8_spatial_input_results_2026-12-25.md).
[Updated recipe notes](../training_recipe_ledger.md).
