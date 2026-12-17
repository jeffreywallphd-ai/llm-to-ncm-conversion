# Independent core case audit and gold-prefix diagnostic

The audit passes all4,608 fresh native/causal case records,192 oracle records
and192 paired native development records. It independently verifies ownership,
input/checkpoint/fingerprint/plan contracts, rosters, stored scoring summaries,
token/EOS alignment, reported physical geometry and traversal/position counts.
All16 paired point effects and exact McNemar probabilities match the registered
comparison. Its bootstrap intervals remain the original published intervals;
this audit does not resample them or load a model.

| Fixed64-conversation development diagnostic | Initial | Uniform1000 | Later-slot1000 |
| --- | ---: | ---: | ---: |
| Correct gold-prefix reference tokens |3385/3404|3387/3404|3381/3404|
| Every oracle position equals reference |54/64|56/64|53/64|
| Free generation equals full reference |54/64|56/64|53/64|
| Free generation strictly task-complete |57/64|59/64|56/64|
| Observed same-prefix prediction mismatches |0/3269|0/3269|0/3165|
| Partial terminal views |40|40|40|

Reference-token equality is a diagnostic, not functional code correctness.
Some valid code alternatives differ from the literal reference, explaining
the higher task-complete counts. The oracle uses gold prior blocks and true
target lengths only outside the prompt-only forward call. All eight physical
query positions and32 updates are retained, including partial terminal views.
This study's3,404-position roster remains separate from the older3,408-position
diagnostics; these are reused development cases, not fresh confirmation.

| Physical slot | Initial correct/positions | Uniform correct/positions | Later-slot correct/positions |
| --- | ---: | ---: | ---: |
|1|446/447|447/447|446/447|
|2|444/445|445/445|444/445|
|3|432/432|432/432|432/432|
|4|431/432|431/432|429/432|
|5|422/424|423/424|422/424|
|6|408/410|408/410|409/410|
|7|404/407|403/407|402/407|
|8|398/407|398/407|397/407|

The last physical slot remains weaker despite the larger late-slot loss weight.
Uniform's three task-failing sorting cases first differ from reference at slots
6,7,7. Later-slot has six such sorting cases, first differing at1,2,4,6,7,8.
These are small descriptive subsets, with mixed lengths/families contributing
different slot denominators; they do not establish a general causal position
effect. First reference mismatches in code can also reflect an acceptable
alternative before a later failure, so they are not labeled semantic causes.

All oracle-exact conversations are also free-reference-exact, and no prediction
mismatch is observed across9,703 positions with identical prefixes. This
supplies no observed numerical/head-geometry explanation for this panel's
remaining failures. Errors already occur under correct prior blocks, including
the sorting failures; generated-history mismatch alone cannot explain them.
Subsequent propagation after the first wrong block remains possible. Zero
observed mismatches across40 partial tails per profile is a finite observation,
not universal equivalence of every head shape or execution path.

The fresh language result is unchanged: later-slot minus uniform−1.7578pp,
95% paired case interval[−4.1016,+0.3955]pp; all five retention guards pass but
the+5pp practical gate fails. This strengthens the reason to investigate native
within-block generalization rather than repeat the same weighting recipe.
Joint-output supervision and greater unique-problem coverage remain testable
alternatives, with the final choice conditional on the structured results.
For a reward-based objective, measure actual training rollout/constraint errors
first; tiny sampled token CE does not establish useful sequence-level learning
signal. No successor or16-token model is selected by this diagnostic.

Source and immutable receipt are retained under
`runs/block8_position_weight/20261211-position-loss-r1/validation/core-closure/`:
`audit.py`, `full-case-audit.started.json`, `full-case-audit.json` and the
prospective `policy.json`. The audit reads26,354,774 bytes/5,056 metadata files in
1.55s within256MB/5,500 files/240s. It performs zero additional model/solver or
generated-code calls and does not rehash16GB weight payloads or repeat full
optimizer restoration. Raw frozen outputs and failures remain unchanged.

The four structured suites continue under the same live controller. Original
Qwen initialized in101.79s. Public status snapshots update every50 saved cases;
23 saved cases were observed while the snapshot still said `profile_loading`/0.
My earlier inference that the first case was pending was incorrect. The external
observer now also counts bounded durable filenames and verifies the latest body
hash. The previous observer and incorrect observational notes remain preserved
with an explicit correction; all169 scientific source files still match the
phase-start snapshot. Model/data/inference/score contracts are unchanged.
The roster's first case is ConceptARC with637 prompt tokens and the frozen840
suite cap; this inspection identifies input order and a reservation, not current
token progress. No structured quality conclusion is claimed here; low results
still require investigation/improvement tests at8 before fresh16 scaling.

See [closed language comparison](block8_position_weight_language_results_2026-12-12.md),
[inspected figures](block8_position_weight_confirmation_progress_2026-12-12.md)
and [conditional research options](block8_conditional_objectives_2026-12-12.md).
