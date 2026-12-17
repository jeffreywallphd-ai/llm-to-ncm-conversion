# Seed20261208 replay500 — 2026-12-07

Status: halfway interim result; the original1,000-update endpoint and expanded
arm remain pending. No training, scoring or endpoint policy was changed after
the weaker250 observation.

| Replay snapshot, same dev/retention cases | Long /256 | Code /128 | Short /128 |
| --- | ---: | ---: | ---: |
| Seed20261208,250 | 184 | 107 | 88 |
| Seed20261208,500 | 205 | 123 | 89 |
| Reference20261206,500 | 207 | 124 | 87 |
| Seed20261207,500 | 208 | 125 | 91 |

The current seed gains24 long cases and loses three since250, net+21. Its
clamp score rises17→29, chain29→32, branch30→31 and copying21→26. JSON stays24
with two gains and two losses. Branch47 regresses to the recurring `x x` syntax
error. Remaining code errors include malformed expressions and wrong numerical
constants. The improved aggregate does not erase these regressions.

All three short functions with duplicated closing fences at250 now meet the
strict criterion. Three short sorting cases also improve, but five arithmetic
cases regress: three area cases, one multiplication and one linear case. Short
retention therefore rises by only one,88→89, still seven below the original
20,000-update prior's96 on the same panel.

Long sorting remains0/32:19 outputs have16 items and seven are ascending, but
none preserves the reference multiset. Copying still has six failures. JSON has
eight failures, including `coverage-json16-47`, which was already incorrect at250
and now repeats to the128-token cap without EOS. Preserve that censoring and
failure. The other383 answers reach genuine EOS. Its strict JSON count remains24
despite this stopping regression and the offsetting individual case changes.

All384 current cases and both starting evaluations pass independent hash,
contract, roster, decoded-token, genuine-EOS, physical-eight-slot/all32-update
geometry and strict aggregate checks. Secondary parsing and exact same-case
changes pass. Analysis uses stored isolated test outcomes and executes no
generated Python. The earlier bounded250-trace/recovery investigation found no
inspected invariant failure; it is not repeated or extrapolated to a new full
recovery test here. At optimizer500, recovery400 was committed; the controller
started writing recovery500 after this complete evaluation.

This seed has moved closer to the other halfway snapshots through the unchanged
training schedule. Preserve the weaker earlier result as well as this improvement.
The final endpoint, seed-repeatability assessment and this seed's expanded-data
effect remain unmeasured; no longer run or checkpoint selection follows from
this development look.

Evidence under `runs/block8_seed_replication/20261206-fixed-bank-r1/validation`:

- `evaluation-20261208-replay-0500.json`: full case/aggregate audit.
- `content-20261208-replay-0500.json`: structure, code failures and capped output.
- `changes-20261208-replay-0250-0500.json`:24 long gains/3 losses and repaired short-format cases.
- `observed-step-20261208-replay-0500.json`: completed optimizer500 observation.
- `second-replay250-invariants.json`: separately scoped earlier investigation.
- `report-sources-20261208-replay-0500.json`: report provenance.

Continue the [unchanged protocol](block8_seed_replication.md). Reused shared-family
development cases do not establish broad quality, isolated causes or seed robustness.
