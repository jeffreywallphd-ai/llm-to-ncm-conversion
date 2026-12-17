# Interpretation checks for the transfer diagnostic

These supplemental checks clarify the frozen analysis; they do not change any
primary score, model output, endpoint or cohort. Original and direct conditions
have completed, while curriculum and original AR remain pending. Treat any added
breakdown as exploratory, preserving the prespecified comparison alongside it.

- Raw slot summaries include valid partial blocks. Slot eight therefore excludes
  short answers that contribute to slot one. Show denominators, task/domain and
  length strata; also compute the same-slot comparison on complete eight-token
  reference blocks. Do not infer a positional deterioration from unmatched
  task mixtures or from padding labels.
- For answers fitting in one native block, eight-token errors occur before any
  generated block history is fed back. Separate this cohort from longer answers.
  Compare one/eight-token first predictions and the position of the first
  reference mismatch, while distinguishing token mismatch from semantic failure.
- On reference-matching cached histories, compare factual and oracle NLL as an
  implementation/numerical consistency check. Report survival denominators after
  EOS and valid formatting/code alternatives. Diverged-prefix NLL is a
  reference-continuation counterfactual, not proof that history caused a semantic
  failure or that an architectural loss floor has been reached.
- The original Qwen AR control has different weights from the adapted exports.
  It establishes a capability reference, not a weights-matched causal isolation
  of the hierarchy. A remaining ambiguity could motivate a later matched-backbone
  control; do not add conditions to this sealed run midway.
- Preserve strict exact-format arithmetic scoring. Separately identify
  mathematically equal single-number literals and explicit code-admission/test
  failure categories before attributing every strict-score failure to reasoning.
  Label any such robustness analysis separately and never overwrite the original
  outcomes or primary contrasts.

Broader data, training-seed replication, novel task families and actual
quality/latency measurements remain separate requirements for a major model claim.
