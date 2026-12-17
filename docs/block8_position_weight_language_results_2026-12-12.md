# Position-loss language comparison closes; structured evaluation running

All15 core jobs close, including both1000-update full8B arms, six fresh
native/causal profiles, three64-conversation development oracles and the
registered comparison. Later-slot weighting does not meet the practical
improvement criterion. The same controller continues the mandatory seven-profile
Sudoku, graph-search, maze-planning and ConceptARC phase; the overall experiment
is still running. The [independent case/oracle audit](block8_position_weight_oracle_audit_2026-12-12.md)
now passes all4,608 fresh and192 oracle records plus192 paired development records.

| Fixed profile | Native long /512 | Same-backbone causal long /512 | Native fresh short /240 | Causal fresh short /240 | Native sorting /64 | Causal sorting /64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common initial |460|511|177|207|21|63|
| Uniform1000 |461|510|176|206|25|62|
| Later-slot1000 |452|508|176|206|17|60|

Common initial is the adapted a7cb checkpoint, not original Qwen. The short
table excludes16 explicitly reused code_add holdouts; full native short totals
are193/256,192/256 and192/256. All three causal profiles also pass those16 reused
cases. Fresh parameters belong to existing synthetic families; these are not
unseen task families or independent training seeds.

The registered weighted-minus-uniform primary result is−9/512 (−1.7578125pp),
14 paired gains and23 losses. Its95% family-stratified paired conversation
interval is[−4.1015625,+0.3955078]pp, from5000 bootstrap resamples; nominal exact
McNemar p=0.1877416. The interval includes zero and does not include the target
+5pp improvement. Training-seed variance is unmeasured. The registered comparison
issues no automatic winner and does not recommend seed replication of this
intervention. Preserve the negative result rather than treating fitting loss
as a reason to extend the same weighting recipe.

All five registered retention guards pass their−5pp lower-bound criterion:

| Later-slot versus common initial guard |95% lower bound, pp|
| --- | ---: |
| Native full short |−3.125|
| Causal long |−1.3672|
| Causal full short |−1.5625|
| Native fresh short |−3.3333|
| Causal fresh short |−2.0833|

Passing preservation guards does not supply a positive native treatment effect.
Both candidate causal references remain much stronger than their native paths.
Native-minus-causal long is−9.57pp for uniform (95% case interval[−11.52,−7.62])
and−10.94pp for later-slot ([−12.89,−8.98]). Every native success is also a causal
success on this cohort. Sorting accounts for37 of uniform's49 net long-case
differences and43 of later-slot's56; strict long code is245/256 and244/256
native versus256/256 causal. Different factorization and decoding work prevent
attributing these gaps solely to the hierarchy or claiming a speed advantage.

The two arms share the starting fingerprint, fresh optimizer policy, actual8000
views,49747 supervised positions and3420 terminal anchors. Full32 hierarchy
updates and16 positive latent losses remain. EOS/true lengths/targets stay
outside the prompt-only forward API. The existing fitting bank includes middle
windows. Redistributing late-slot CE has not resolved unseen block commitment;
this is not evidence that more unique tasks, another joint-output objective or
the architecture itself cannot work.

The initial and two candidate gold-prefix oracles have closed. Independent
slot/prefix analysis finds3385/3387/3381 correct of3404 reference positions and
zero observed same-prefix mismatches. Oracle-exact and free-reference-exact
counts are54/56/53 of64; reference equality is separate from functional code
correctness. The next model choice must account for the structured measurements. Conditional
research options are recorded [separately](block8_conditional_objectives_2026-12-12.md).
No successor or16-token model is launched here. Low structured scores must be
investigated and improvement experiments run at8 before the fresh8/fresh16 gate.

The structured plan schedules seven profiles, each with452 admitted cases:
450 test rows and two format controls. Profiles are original-Qwen causal,
common-initial native/causal, and each fixed candidate native/causal. This is
the first measured structured phase for these checkpoints; prepared training
rows have not been used for task-specific training. Public ConceptARC pretraining
exposure remains unknown, and its three queries are grouped by task for analysis.
No structured quality conclusion is available at this handoff.

Evidence: the owning comparison report is
`runs/block8_position_weight/20261211-position-loss-r1/attempts/compare/20261212T181022Z-d368cd9f/report.md`,
SHA256 `4f68745321e736bbaeacef78a9e501cad0899251164a931fe839c964aeab854b`.
`validation/core-closure/metadata-intake.json` independently binds the closed
comparison owner/plan, causal profile metadata and oracle manifests; it reads
3.80MB/21 metadata files. The separate `full-case-audit.json` now verifies all
fresh causal/native and oracle records, paired point effects and exact McNemar
values; neither intake nor audit recomputes the reported bootstrap. The earlier
native2304-case audit remains. The prospective core-closure policy carries all prior audit/figure/probe costs, up to16 analyses,
1.376GB reserved reads/1620s. No new model, solver or generated-code work occurs
in the intake. Successful inference exports remain; successful optimizer payloads
were retired after verified export and are not hot continuation checkpoints.

See [shared fixed endpoints](block8_position_weight_fixed_endpoints_2026-12-12.md),
[native progress and inspected figures](block8_position_weight_confirmation_progress_2026-12-12.md)
and the [frozen protocol](block8_position_weight_pilot.md).
