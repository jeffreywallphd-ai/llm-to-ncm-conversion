# Seed20261208 replay750 — 2026-12-07

Status: interim plateau in long development accuracy. Training continues to the
registered1,000-update endpoint; the expanded arm and final paired test remain
pending.

| Current seed, commit8 | Long /256 | Code /128 | Short /128 | EOS /384 |
| --- | ---: | ---: | ---: | ---: |
| Replay250 | 184 | 107 | 88 | 384 |
| Replay500 | 205 | 123 | 89 | 383 |
| Replay750 | 205 | 123 | 90 | 383 |

The unchanged long total conceals one gain, `coverage-code_list-27`, and one
regression, `coverage-code_clamp-48`. List code reaches32/32 while clamp falls
29→28. Branch remains31/32, chain32/32, copying26/32, fields32/32 and JSON24/32.
Remaining code failures are two syntax errors and three functional test failures.

Short retention gains multiply38, area34 and area35 and loses sort33 and sort35,
net+1. All32 short code cases continue to satisfy the strict criterion. Short90
lies between the other replay750 scores88 and92; long205 is two/four below their
207/209. Different intermediate training prefixes still limit across-seed
interpretation.

Long sorting stays0/32. Eighteen outputs have16 items, down from19 at500; one is
ascending, down from seven. None preserves the reference multiset. Secondary
structure metrics therefore regress despite unchanged primary accuracy. JSON47
remains incorrect and censored at128 tokens; the other383 answers reach genuine
EOS. Preserve that output and the registered cap.

All384 current cases, both starting evaluations, hashes/contracts/rosters/tokens,
EOS, physical-eight-slot/all32-update geometry and recomputed strict aggregates
pass independent auditing. Secondary parsing and exact case changes pass without
executing generated Python. Recovery700 is committed. The earlier250-trace
investigation remains separately scoped; no new model or training change was
made for this analysis.

The250→500 improvement and500→750 plateau both remain part of the result. Keep
the fixed endpoint and every seed; neither extending this run nor selecting a
development checkpoint is justified by this repeated look. The next intervention
remains conditional on the complete paired endpoints and diagnostics.

Evidence under `runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-replay-0750.json`: full case/aggregate audit.
- `content-20261208-replay-0750.json`: structure and code failures.
- `changes-20261208-replay-0500-0750.json`: individual improvements and regressions.
- `observed-step-20261208-replay-0750.json`: completed optimizer750 observation.
- `report-sources-20261208-replay-0750.json`: report provenance.

The [protocol](block8_seed_replication.md) is unchanged. These development cases
do not establish broad quality, isolated causes or final seed-repeatability.
