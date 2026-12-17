# Base Qwen evaluation baseline

**Status update for the current experiment:** Base Qwen3-8B completed all 452
structured cases. It solved **0/64 Sudoku, 0/64 graph search, 0/64 maze planning,
and 0/86 ConceptARC tasks** under the registered direct-answer protocol.
ConceptARC had 13 correct individual queries out of 258. Both development
format checks failed. The other profiles' progress is reported separately.
[Current comparison](experiment_summary.md#structured-control-comparison).

| Suite | Complete tasks | Queries with genuine EOS |
| --- | ---: | ---: |
| Sudoku | 0/64 | 11/64 |
| Graph search | 0/64 | 0/64 |
| Maze planning | 0/64 | 0/64 |
| ConceptARC | 0/86 | 258/258 |
| Development format checks | 0/2 | 0/2 |

ConceptARC requires all three queries for each root to pass. The evaluation used
the original `Qwen/Qwen3-8B` weights and tokenizer at revision
`b968826d9c46dd6066d109eabc6255188de91218`, with non-thinking prompts, greedy
one-token causal decoding, BF16, uncached Math SDPA, and genuine EOS required.
The graph outputs miss the required answer format and reach the token limit.
The maze answers make illegal moves, and the completed Sudoku boards violate
constraints. These results describe the measured prompts, format and generation
limits. [Original-control audit and error breakdown](block8_structured_original_control_2026-12-13.md).

## Language and code context

On the earlier four-mode diagnostic, base Qwen scored 253/256 on fresh canonical
long answers, 239/256 on their new-wording counterparts and 99/128 on fresh short
answers. Those are historical results on a distinct panel. The current
position-loss language comparison uses an adapted common-initial reference.
Its matching base-Qwen results are unmeasured. [Historical language and code comparison](block8_commitment_diagnostic_results_2026-12-09.md), [current language comparison](block8_position_weight_language_results_2026-12-12.md).

For publication, compare the hybrid against independently fine-tuned causal
Qwen and a retrained Block8 hierarchy ablation on matching confirmation cases.
[Publication comparison design](block8_publication_comparison.md).

## Status reports and reuse

Include the base-Qwen row in interim updates and final outcome tables, even when
its results carry over. Label carried-forward results **reused**. Reuse an
audited result when the model and tokenizer, admitted case roster and prompts,
decoding and precision, context and output limits, and scoring match. Otherwise
measure base Qwen once on the new contract. When a matching result is pending,
use that label and show any relevant historical result with its own panel name.

The [machine-readable baseline](../configs/evaluation/base_qwen_control_v1.json)
gives status readers the result directly. Its plan, result and contract hashes
identify the audited local evidence.
