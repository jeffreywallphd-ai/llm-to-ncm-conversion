# Information priorities after the completed latent-weight study

The unchanged study has now completed all18 jobs and its controller exits0.
Its all-block oracles and registered paired analysis support the leading loss
experiment below. The successor's implementation, finite protocol and validation
must still be completed before training; no new training is claimed here.

Evidence so far:

- Current native8 fresh long461/512 versus its same-weight causal508/512;
  sorting17/64 versus60/64. Decoding work and architecture paths differ.
- Low0.01 native fresh457/512 and185/240 short versus current461/512 and188/240.
  The primary effect is−0.78125pp, paired95% interval[−2.5391,+0.9766]pp.
  The coefficient reduction fails its registered practical-benefit criterion.
- Earlier correct-prefix diagnostics found later-slot errors despite strong
  first-slot accuracy; held-in full8 learnability passed. The completed all-block
  oracle finds current slot1/2 perfect448/448 and446/446, slot8 at404/408,
  and seven of eight first reference errors in slots5–8. No same-prefix
  prediction mismatches or all-oracle-exact/free-inexact cases are observed.
- Actual training already includes interior blocks. A new input-bank recount
  finds4000 long views:568 first,2862 middle,570 terminal;3584 unique long record
  windows. Short4000 views include447 middle windows. The earlier diagnostic's
  first/terminal sampling must not be mistaken for missing training coverage.
- Prior2→4→8 curriculum and width2/4/8 studies already ran; another unchanged
  curriculum or width scan would repeat established questions. Fourfold unique
  problem coverage previously helped, while unchanged on-policy KL regressed.

1. **Position-focused block supervision**, if updated oracle errors concentrate
   in later output slots. Compare the existing uniform content-token CE against
   one normalized later-position weighting. Keep total content/EOS contribution,
   all32 hierarchy updates/16 positive latent losses, teacher/codec, initialization,
   data/draws, label/EOS exposure and optimizer endpoint matched. Measure exact
   blocks/complete answers and first-error positions, not only mean token loss.
   This tests whether the current objective undertrains hard parallel positions.
   It is a candidate, not an implemented or validated improvement.
2. **Hierarchy contribution on structured tasks.** The next experiment must add
   Sudoku, graph search, maze planning and ConceptARC alongside existing language/
   retention metrics and the original-Qwen AR reference. Calibrate task difficulty
   and report whole solutions, constraints and path optimality. A separately
   matched, retrained hierarchy ablation can test architectural contribution;
   gate-off inference alone only measures reliance under a distribution shift.
   Uniformly near-zero scores would motivate matched task adaptation before an
   architectural conclusion. This does not make the next experiment puzzle-only.
3. **Unique-problem diversity at fixed work**, if correct-prefix held-in fit is
   strong but held-out block prediction remains weak across positions. A broader
   unique bank versus replay, with unchanged objective and matched labels/EOS,
   separates generalization limits from another loss/architecture change. Prior
   coverage gains motivate the question, not a guaranteed scaling outcome.

Keep physical8 and the hierarchy in the leading training pilot. Larger canvases,
additional fine-level communication and a new joint-block teacher objective become
more informative after the oracle localizes the remaining failures. Check exact
prefix/execution/head-projection parity, including partial tails, before attributing
free/oracle disagreement to exposure alone. Preserve failed outcomes and freeze
one intervention, independent confirmation and finite budgets before launch.

External research context: [K-Forcing](https://arxiv.org/abs/2606.10820v3) studies
single-pass joint multi-token generation with teacher distillation, supporting
the relevance of token dependence as a separate modeling question. Its method
is not evidence that a specific change will help this hierarchy. [Block
Diffusion](https://arxiv.org/html/2503.09573v3) also models conditionals within
blocks, using a different iterative architecture; it is not the proposed change
to the current single-traversal model.

Coverage evidence:
`runs/block8_latent_weight/20261210-latent001-r2/validation/training-observations/block-position-coverage-review-20261211.json`.
