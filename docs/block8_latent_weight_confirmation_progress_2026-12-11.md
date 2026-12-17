# Latent-weight confirmation: measured progress

Both fixed1000-update arms and their exports are closed. The unchanged controller
now evaluates the sealed512 fresh long conversations and256 short holdouts. The
short panel comprises240 fresh parameter problems plus16 explicitly reused
code_add evaluation holdouts; fresh-only and full-panel retention remain separate.
These are new parameter instances in shared synthetic task families, not broad
language evaluation or independent training-seed replication.

| Closed profile | Long complete /512 | Fresh short /240 | All short /256 | Sorting /64 | Long strict code /256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial native8 | 457 | 187 | 203 | 13 | 252 |
| Current0.1 native8 | 461 | 188 | 204 | 17 | 252 |
| Low0.01 native8 | 457 | 185 | 201 | 16 | 249 |
| Initial causal | 511 | 211 | 227 | 63 | 256 |
| Current0.1 causal | 508 | 211 | 227 | 60 | 256 |
| Low0.01 causal | 508 | 212 | 228 | 60 | 256 |

Initial refers to the common a7cb starting checkpoint, not original pretrained
Qwen. All768 initial native8 cases reach genuine EOS. Copy, fields and JSON each
score64/64; four long code failures remain and sorting scores13/64. Short reverse
is0/16 and sum3/16. The initial measurements establish a baseline; comparisons,
registered paired intervals/guards and all-block diagnostics remain pending.
Do not compare raw counts across the512-case confirmation and256-case reused dev
panels or choose an intervention from this baseline alone.

A new bounded stdlib reader independently verifies closed evaluation ownership,
both fixed training endpoints, pinned execution source, actual checkpoint
fingerprint, the full sealed768-root roster, native8/all32 or causal geometry,
processed-position accounting, EOS, references/contracts and stored strict scores.
It separately reports240 fresh short and16 reused code_add cases. There is no
model, reference-program or candidate-code execution in the reader.

Software validation passes all six existing tiny-Qwen metadata profiles and18
inconsistency/fixture/open-owner rejections under192MiB virtual-address headroom,
reading2.51MB in0.066s. Those are software fixtures, not quality evidence. Focused
Ruff checks the exact two new files. The first Ruff startup fails under an overly
small256MiB virtual-address cap; that failed attempt is preserved. The remaining
attempt passes with8GiB virtual headroom and17.0MiB measured peak child RSS,
without source changes or resetting work/time/output allowances.

Real confirmation-reader attempt1 of12 passes for initial native8:11792999
metadata bytes/792 files/29443 generated positions. Actual frozen source remains
fa; the new metadata sidecar does not change the model workflow. The controller
completed low0.01 native confirmation. Current0.1 closes at461/512 long,
188/240 fresh short and204/256 full short; all768 reach genuine EOS. Against the
common initial, these are four more long cases (+0.78125pp), one more fresh short
(+0.41667pp) and one more full short (+0.390625pp). Sorting improves13 to17/64;
code totals remain252/256 with family tradeoffs. These are descriptive counts;
the registered paired intervals/guards remain pending. Real metadata recount
attempt2 of12 passes:12078378 bytes/793 files/29419 positions.

Low0.01 also closes:457/512 long,185/240 fresh short and201/256 full short;
all768 genuine EOS. Compared with current, the observed primary long difference
is−4/512 (−0.78125pp), fresh short−3/240 (−1.25pp) and full short−3/256
(−1.171875pp). Low has one fewer sorting success and three fewer strict code
successes. Compared with initial, sorting gains three while code loses three,
leaving long totals unchanged. Fresh short loses two net cases: three fewer
sorting successes offset one extra multiplication success. These point estimates
show no native8 benefit from reducing latent weight; paired intervals/guards,
causal controls and all-block diagnostics remain pending. Reader attempt3 of12
passes12081579 bytes/793 files/29425 positions, without model/code execution.
The initial same-backbone causal confirmation now also closes:511/512 long,
211/240 fresh short and227/256 full short; sorting63/64, code256/256 and all768
genuine EOS. Under identical starting weights, native8 is54 fewer long complete
answers (−10.546875pp),24 fewer fresh short (−10pp) and24 fewer full short
(−9.375pp). Fifty of the54 long-count difference comes from sorting and four
from code. This is an observed decoding/recipe gap with different work and
architecture paths, not isolated hierarchy causality or an equal-compute test.
The common checkpoint is a7cb, not original pretrained Qwen. Reader attempt4 of12
passes11069073 bytes/792 files/29399 positions.

Current0.1 causal also closes:508/512 long,211/240 fresh short and227/256 total
short, all768 genuine EOS. All long families except sorting remain64/64;
sorting is60/64 versus initial63/64, explaining the three fewer long successes
(−0.5859375pp). Fresh/full short totals are unchanged, with one division gain
and one sum loss by family counts. Current native8 is47 fewer long complete
answers than its same-weight causal control (43 net sorting/four code), and23
fewer fresh short; this remains a substantial descriptive decoding gap with
unequal work. Reader attempt5 of12 passes11354792 bytes/793 files/29399 positions.
Low0.01 causal also closes508/512 long,212/240 fresh short and228/256 full
short, sorting60/64, code256/256 and all768 genuine EOS. Against current causal,
long totals match and short gains one net case; against initial causal, long
loses three net sorting cases and short gains one net case. Reader attempt6 of12
passes11357766 bytes/793 files/29390 positions. All six confirmation profiles are
now independently recounted; all-block oracles are running and registered paired
analysis remains pending. No final successor is selected from counts alone. Heavy shared-source/tensor tests
for the separate four-suite workflow remain deferred until all GPU stages finish.

Evidence:

- `runs/block8_latent_weight/20261210-latent001-r2/results-confirm_initial.json`
- `runs/block8_latent_weight/20261210-latent001-r2/validation/confirmation-evaluations/confirm_initial.json`
- `runs/block8_latent_weight/confirmation-reader-source-contract-20261211.json`
- `runs/block8_latent_weight/confirmation-reader-selftest-20261211/completed-selftest.json`
- `runs/block8_latent_weight/confirmation-reader-ruff-20261211/completed.json`
