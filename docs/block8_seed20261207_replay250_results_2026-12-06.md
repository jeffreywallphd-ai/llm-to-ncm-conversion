# Seed replication: first replay250 evaluation — 2026-12-06

Status: interim; training continues to the fixed1,000-update endpoint. Expanded arms and the second new seed remain pending. This is not the primary replication result.

| Model / snapshot | Long dev /256 | Code /128 | Sorting /32 | Short retention /128 | Long EOS /256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common650 start | 191 | 100 | 0 | 44 | 256 |
| Reference seed20261206, replay250 | 209 | 124 | 0 | 91 | 256 |
| Seed20261207, replay250 | 207 | 121 | 0 | 90 | 256 |

The new replay arm improves16 long cases (+6.25 percentage points) and46 short cases (+35.94 points) from common650. Descriptive paired case intervals are[2.73,10.16] and[30.47,41.41] points, respectively. Its short score90 remains six below the original step20,000 native prior's96 on this same retention panel. These case intervals exclude training-seed variation and are not sequential hypothesis tests.

Relative to the first seed's replay250, the new arm has two fewer long successes and one fewer short success. At this interim point the shuffled draw prefixes differ: the reference consumed11,752 labels/1,071 EOS anchors and the new seed11,703/1,073. Both have2,000 native views; exact whole-bank exposure equality is required at1,000 updates. This is a descriptive trajectory comparison, not an isolated rounding effect, an independent dataset replication or the expanded-minus-replay endpoint contrast.

## Problems in the actual outputs

All384 cases end with genuine EOS. Substantive failures remain despite the last sampled training text CE of0.0000453:

- Sorting:0/32 correct. All32 outputs parse as integer sequences, but none is ascending and none preserves the reference multiset. Only16 contain the required16 items.
- Copying:30/32 correct. Every output has32 items; two have incorrect values.
- JSON:24/32 correct. All32 parse; five contain15 instead of16 values, and three further cases have incorrect content.
- Code:121/128 pass the complete functional task. Four failures are syntax errors and three are executable functions with wrong constants or thresholds. Examples include86 becoming8 and813 becoming803. The seven failures occur in branching, list and clamp tasks; all32 chain functions pass.

These patterns recur under the new training randomness and show why tiny sampled gold-prefix loss does not establish accurate complete answers. The observations do not isolate the cause of the errors or establish an architectural floor.

## Validation and decision

All384 current cases plus both starting panels were checked for hashes, immutable case contracts, roster/group identities, decoded token text, EOS, genuine lengths, physical eight-slot geometry and all32 hierarchy updates per block. Aggregates and narrow task correctness were independently recomputed from stored isolated-test outcomes. No generated Python was executed by this analysis. Frozen target tensors and all768 starting inference cases were already verified bit-identical to the parent.

Continue both new seed pairs exactly as preregistered. Retain every fixed1,000 endpoint, report per-pair effects and their three-pair mean/range, and do not pool repeated conversations or select a best checkpoint. Expanded-data repeatability cannot be judged while the expanded arms remain untrained. No new training extension or recipe change is warranted from this interim snapshot.

## Evidence

- Actual scheduled audit: `runs/block8_seed_replication/20261206-fixed-bank-r1/validation/evaluation-20261207-replay-0250.json`.
- Read-only content diagnostics: `runs/block8_seed_replication/20261206-fixed-bank-r1/validation/content-20261207-replay-0250.json`.
- Original matched-update reference: `docs/block8_coverage_replay_eval250_2026-12-05.json`.
- Frozen protocol: `docs/block8_seed_replication.md`.
