# Publication comparisons for the LLM–NCM hybrid

**Research question.** Can the hybrid solve more unseen structured tasks while
retaining general language and code capabilities? How much of any gain comes
from training exposure, block generation, or the hierarchical updates?

The [base Qwen register](base_qwen_baseline.md) anchors the comparison. Base
Qwen and the completed adapted profiles currently fail the easy format controls.
Before a confirmatory comparison, verify the response format on separate
development roots. Keep format validity, genuine EOS, and solution quality
visible in the result. Freeze the prompt, scoring and generation policy before
evaluating the confirmation roots. [Current structured results](experiment_summary.md#structured-control-comparison).

## Comparisons that answer distinct questions

| Condition | What it contributes |
| --- | --- |
| Original pinned Qwen3-8B, standard causal decode | Measures the starting model on the same cases. Reuse a closed result on an identical evaluation contract. |
| Ordinary Qwen3-8B, independently fine-tuned with standard causal supervision | Measures how much the same task and language-rehearsal data can improve a conventional LLM. Start from the same pinned weights as the fresh hybrid, with matched training exposure. |
| Hierarchical Block8, trained from the same pinned Qwen3-8B | Tests the hybrid recipe, committing eight tokens per block with all 32 hierarchy updates. Match the causal arm's training data and retention exposure. |
| Matched, retrained Block8 hierarchy ablation | Estimates the contribution of the hierarchy within the block architecture. Preserve the eight-slot canvas, eight-token commitment and one backbone traversal. Match training and shared objectives, and report differences in parameters, auxiliary supervision and computation. |
| Causal decoding of the hybrid's trained backbone | Diagnoses retention and the effect of decoding the same learned backbone causally. The independently trained causal arm answers the separate fine-tuning question. |

**Training exposure.** Match conversation roots, ordering or sampling schedule,
answer tokens and EOS exposure, language/code rehearsal, update budget, trainable
backbone, and the number of tuning trials. Record hierarchy-specific targets and
losses as recipe differences. Where exact matching is impossible, state the
difference and report training/inference work and memory. A difference between
the tuned causal model and the hybrid measures the effect of their complete
recipes. The retrained Block8 ablation narrows the mechanism claim.

If tailored data becomes a central claim, consider a factorial comparison. Train
both architectures on a matched general-data mixture and on a puzzle-plus-rehearsal
mixture at the same exposure budget. Compare the effect of puzzle exposure within
each architecture, then the difference between those effects. Keep the original
Qwen scores as the common anchor. Stage this stronger design after a lower-cost
development result justifies the extra training.

## Cases and confirmation

- Use the same admitted cases and output contract for each model. Keep whole
  Sudoku solutions, graph and maze roots, and all ConceptARC queries together.
  Use development-only copying and simple solution checks to verify shared format
  admission. Report wrong solutions, invalid formatting and failed stopping
  separately. Count ConceptARC success by complete task. [ConceptARC benchmark](https://arxiv.org/abs/2305.07141).
- Measure in-distribution performance and transfer to held-out task families,
  rules, difficulty or representations. Freeze an independent confirmation set
  before inspecting candidate outputs. Track repeated panels by name and record
  public benchmark exposure limits.
- Measure general instruction following, language quality, functional code and
  retention on held-out cases outside the puzzle curriculum. Use broader general
  evaluation for a broad retention claim. Match prompts and scoring, and report
  quality alongside resource costs. [HELM evaluation design](https://arxiv.org/abs/2211.09110).
- Preregister a meaningful improvement margin for puzzle outcomes and acceptable
  loss margins for language and code. Report paired whole-root effects and
  intervals, use matched training seeds for confirmation, and size panels from
  expected discordant outcomes. Record actual training exposure, model calls,
  token budgets, latency and memory alongside scores.

The architecture claim needs a gain against the separately fine-tuned causal
control and evidence from the matched Block8 ablation. A gain shared with tuned
causal Qwen supports the data or supervision recipe. A gain with material general
capability loss identifies a trade-off. A confidence interval spanning both useful
gains and losses calls for more evidence before a claim.

Use small pilots to choose the promising comparison and reuse matching completed
controls. Run the more expensive matched arms and independent confirmation at
the publication gate. Record the design and exact artifact contracts in an
[Experimental Decision Record](experimental_decision_records/README.md). Preserve
the required Block8 improvements and fresh Qwen initialization for the later
[scaling gate](block_size_scaling_plan_2026-12-11.md).
