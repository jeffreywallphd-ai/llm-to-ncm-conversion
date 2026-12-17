# Original Qwen structured control: provisional results, 2026-12-13

Only the original-Qwen control, one of seven fixed inference profiles, has
completed. The hierarchical checkpoint and both trained candidates still require
native and same-weights causal evaluation. These results describe this bounded
direct-answer interface; they do not establish an architecture comparison or
general inability to solve these tasks.

The pinned Qwen3-8B control uses BF16 CUDA, greedy uncached Math SDPA, the sealed
non-thinking prompt template, no search or repair, and fixed suite horizons.
Complete success requires both a correct entire task and genuine EOS. Sudoku,
graph and maze tasks each have 64 test roots. ConceptARC has 86 admitted test
tasks, each with three output queries that must all pass together.

| Suite | Complete test roots | Semantically correct test roots | Queries ending with genuine EOS |
| --- | ---: | ---: | ---: |
| Sudoku | 0/64 | 0/64 | 11/64 |
| Graph reachability | 0/64 | 0/64 | 0/64 |
| Maze planning | 0/64 | 0/64 | 0/64 |
| ConceptARC | 0/86 | 0/86 | 258/258 |

ConceptARC has **13 correct individual queries out of 258**, but no task passes
all three. Those queries are not independent tasks. The two development-root
copying/one-blank format controls also score **0/2** and are excluded from the
primary test counts.

An independent private recount verifies all 452 saved records, their hashes,
fixed model fingerprint, input/plan contracts, decoded text against generated
token IDs, reference EOS/lengths, reported traversal geometry, static task scores,
root grouping and training-root separation. It reads 32.11 MB across 462 files
in 1.49 seconds, without any model calls. Its software check passes 31 checks,
including altered metadata rejection and acceptance of a legal non-shortest maze
path. Detailed parser exception messages retain producer provenance; independent
outcomes and error categories are recounted. Puzzle uniqueness and full symmetry
or graph-isomorphism certification are not newly established by this audit.

A separate bounded inspection selects ten deterministic examples, rather than a
new representative sample. It confirms that the inspected prompts already contain
the expected closed `<think>` prefix for non-thinking mode. The observed problems
include both output-interface failures and incorrect reasoning:

- All 64 graph answers violate the single-label output contract and hit the
  128-token horizon without EOS. The inspected shortest/deepest examples produce
  explanatory traversal prose instead of the requested label. Their canonical
  references require only 3–4 tokens. These failures cannot be interpreted as a
  clean measure of reachability reasoning alone.
- All 64 maze answers contain illegal moves and reach the 136-token cap without
  EOS. Both inspected path-length extremes repeat `N,E,S,W` until truncation;
  their first northward move enters a wall. This is a planning failure as well
  as a stopping failure.
- Sudoku has 53 JSON-format failures, all without EOS at the 200-token cap.
  Both copying controls emit fenced, spaced JSON and truncate before finishing
  the matrix, although their compact references require 164 tokens. The
  one-blank control also echoes its zero in the inspected output. Eleven test
  boards finish as JSON with EOS, but every one violates row, column and box
  constraints. A longer cap alone would not establish correct solving or fix
  fenced-output rejection.
- ConceptARC has 184 wrong-cell queries, 58 wrong-dimension queries and three
  grid-shape format failures, alongside the 13 correct queries. Every query ends
  with EOS. Formatting and stopping therefore do not explain most ARC failures.

The current scores, prompts, horizons, parser and raw outputs remain unchanged.
The original model's failure on copying controls makes these results a weak
foundation for claims that a hierarchical model solves reasoning better. No
such comparison or successor choice is made while the other six profiles run.
Public ConceptARC pretraining overlap is unknown, and the admitted subset must
remain explicit.

These observations support keeping a **format/EOS admission diagnostic on
development roots** among the next 8-token options, with enough declared space
for legitimate serialization, while retaining separate constraint and
gold-prefix diagnostics. Changing output interfaces or adding a reasoning-budget
AR condition would create a new, explicitly labeled comparison. It would not
repair this frozen result retrospectively. The previously researched
[conditional options](block8_conditional_objectives_2026-12-12.md) remain
unselected pending all seven profiles. Weak structured results still require
investigation and improvement tests at eight tokens before moving to sixteen.

Authoritative artifacts under
`runs/block8_position_weight/20261211-position-loss-r1/validation/`:

- `structured-audit-r2/receipts/original-causal.json`, SHA256
  `41df32d721a85af2d19ff5471489e01856a4482e05aab2b1c1acee0820359a74`.
- `structured-audit-r2/receipts/selfcheck.json`, SHA256
  `485e2a07577a83fbc64badb5f49737ecc09638419c87df2e2a0b45c1f96a0657`.
- `original-interface-inspection-r1/completed.json`, SHA256
  `7eb6eab22087c8c8c03ab87c0acd309a5f23a5b61ace37d3d12e49adbdb6d46f`.

R1's failed audit assumption about preparation-manifest versus dataset-file
references is preserved separately. The corrected audit and this inspection
carry all earlier allocations, with enclosing bounds of 35 analyses, 3.744 GB
reserved reads and 4920 seconds. Neither reporting task changes the 169-file
scientific package or launches any inference, download or generated-code job.
