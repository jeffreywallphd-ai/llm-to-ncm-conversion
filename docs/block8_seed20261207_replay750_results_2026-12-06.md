# Seed20261207 replay750 — 2026-12-06

Status: interim; the fixed1,000-update endpoint and expanded-data contrasts remain pending.

| Snapshot | Long /256 | Code /128 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: |
| New seed, replay250 | 207 | 121 | 90 | 384 |
| New seed, replay500 | 208 | 125 | 91 | 384 |
| New seed, replay750 | 209 | 125 | 92 | 383 |
| Reference seed, replay750 | 207 | 125 | 88 | 383 |

Only one additional long case succeeds since500: `coverage-copy32-27`. No earlier long success is lost. Short gains on `linear-39` and `sort-34` are offset by losing `divide-39`, giving one net short gain. This is modest movement across another250 updates, with no sorting success on the32 long sorting cases.

Sorting outputs all parse, but only13 have16 items and none preserves the input multiset. Two are ascending, with incorrect content. Copying is29/32; JSON is23/32. The same three code errors remain: branch47's `x x`, list27's extra comma, and clamp66's803-versus813 threshold.

A stopping regression appears in `coverage-json16-47`: an already incorrect answer at500 now repeats subsequences and reaches the registered128-token cap without EOS. This output is preserved as censored and incorrect. The other383 cases reach genuine EOS. The strict JSON success count stays23; stopping reliability has nevertheless declined on this case.

All384 current cases and both starting-model evaluations passed independent hash, contract, roster, decoding, EOS, physical-eight-slot/32-update geometry and aggregate checks. Content parsing and exact paired case changes use stored isolated outcomes and execute no generated Python. Training has resumed; no software exception or model-source change was observed.

Continue all four fixed1,000-update arms. Do not extend training or select750 from these repeated development looks. Shared-family cases and interim shuffled prefixes limit these comparisons; exact draw-bank exposure equality applies at1,000. Seed-repeatability and the next intervention remain decisions for the complete paired endpoints.

Evidence is recorded in `validation/evaluation-20261207-replay-0750.json`, `content-20261207-replay-0750.json`, and `changes-20261207-replay-0500-0750.json` under `runs/block8_seed_replication/20261206-fixed-bank-r1`.
