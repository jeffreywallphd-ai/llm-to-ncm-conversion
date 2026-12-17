# Structured evaluation: common-initial native8 profile

Interim result, 2026-12-15. The original causal and common-initial native profiles
have closed independent profile audits. Five profiles remain; the common-initial
causal profile is running. This is not the final experiment comparison or a
successor selection.

| Suite | Complete task roots | Semantically correct roots | Genuine EOS queries |
| --- | ---: | ---: | ---: |
| Sudoku | 0/64 | 0/64 | 23/64 |
| Graph search | 25/64 | 25/64 | 64/64 |
| Maze planning | 0/64 | 0/64 | 18/64 |
| ConceptARC | 0/86 | 0/86 | 120/258 |

ConceptARC success requires all three test queries of a task, rather than treating
them as independent tasks. Both development format controls fail (0/2); these
controls are excluded from the primary puzzle table.

All 64 Sudoku outputs fail JSON parsing; 41 also lack terminal EOS. All 64 maze
outputs fail action formatting; 46 lack EOS. ConceptARC has 255 JSON parsing
failures and three grid-shape failures, with 138 queries lacking EOS. Graph search
stops correctly throughout; its remaining failures are 29 wrong targets and ten
answer-format errors. Parsing/stopping and solution errors must be distinguished.

The [original Qwen control](block8_structured_original_control_2026-12-13.md) is at
whole-task floor across these strict suites. The current native profile has a
different checkpoint and adaptation history; its graph result does not isolate
the hierarchy's contribution. The matched same-weights causal result is still
pending. Neither the three suite floors nor the graph result establishes broad
LLM equivalence, semantic concepts, or a block-size scaling recipe.

The working-recipe implication is to retain format-admission and genuine-EOS
checks alongside semantic scoring, and to investigate the low results at8 before
moving to16. No particular repair or additional training duration is accepted
from this partial comparison. The next Experimental Decision Record must assess
the complete seven-profile panel and accumulated language/within-block evidence.

## Provenance and resource scope

The frozen plan is
`runs/block8_position_weight/20261211-position-loss-r1/structured/planning/plan.json`,
SHA256 `679e374368eae3ab8af84d9a077e69a1beec79d5ad8aa5e3080cfd11ed3ea6e7`.
The common-initial checkpoint is the adapted broader-coverage endpoint,
fingerprint `a7cb142a4d3b483a95dca60599760acab0bc35557ba719a7bdea9a58610c999f`.
It is not original Qwen or the bare20,000-step checkpoint. Physical/commit width8,
all32 hierarchy updates, uncached Math SDPA and the frozen direct-answer policy
are unchanged.

The independent audit is
`runs/block8_position_weight/20261211-position-loss-r1/validation/structured-audit-r2/receipts/common_initial-native.json`,
SHA256 `f6fe7b118b5c5ffad66c69aa2e10ab90b1cfc9964fc309c8343edfc5691f32d5`.
It decodes, validates and independently statically scores all452 committed cases,
checks task-root split separation and all four same-fingerprint initialization
records, and uses no new inference or generated-code execution. Four
initializations reflect recovery history, not four research seeds. No model
weight-file rehash or optimizer restore is claimed by this reporting audit.

Of this profile's452 cases,53 are explicitly reused from before the memory-policy
overlay and399 were generated under the bounded recovery policy. Their scientific
checkpoint/data/decoding contract matches. Do not pool their elapsed measurements
as one resource-policy benchmark. The overlay is
`recovery/guarded-resume-20261215-r1/case-resource-policy-map.json` under the run,
SHA256 `62a721ff1d8f578f4605449f81d5719a477d02bb1c230b0474434a5c40b5ef78`.

The final publication/raw-case/paired-statistics audit is prepared separately and
passes31 software fixture checks. It has not run the final comparison and will
require all seven profiles and their independent audits to close first.
