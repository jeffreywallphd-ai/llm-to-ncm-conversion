# EDR-NNNN — Experiment title

Status: Draft
Date:
Completed predecessor / immutable result references:
Independent results review (Astra 6.3 xhigh):
Independent experiment proposal (Astra 6.3 xhigh):
Accepted snapshot reference, once frozen:
Training-recipe version / scale affected:

## Evidence and opportunity

What did the completed experiment and relevant earlier experiments establish?
Include negative results, uncertainty and scope limits. What important capability
gap or unresolved explanation remains? Separate data/interface/resource defects
from model behavior. Which earlier ideas should be retained, ruled out or revisited?

What is the largest credible leap in capability or understanding now available?
Consider broader data, supervision, mechanism or training-design opportunities
before a narrow optimization. State what evidence would justify expecting only
small marginal gains at the model's present maturity.

## Candidate experiments and choice

| Candidate / question | Plausible capability benefit | What success or failure teaches | Cost / feasibility | Select or defer, and why |
| --- | --- | --- | --- | --- |
| Broader opportunity | | | | |
| Alternative explanation / intervention | | | | |
| Narrow diagnostic or tuning option, if relevant | | | | |

Chosen hypothesis and main changed factor:
Why this test offers the best next advance in learning:
If narrow, which larger uncertainty or improvement it unlocks:
What would cause a broader strategic reassessment:

## Frozen experimental contract

- Baseline/candidate initialization, checkpoint fingerprints and code/runtime.
- Physical block size, commit size, hierarchy updates and actual inference policy.
- Grouped train/dev/test roots, data/teacher/codec pins and exposure accounting.
- Matched controls and any intentionally unmatched work or initialization.
- Pinned base Qwen causal row, its exact evaluation contract, and its measured,
  reused, or pending status. Link [the baseline register](../base_qwen_baseline.md).
- When testing attribution, independently fine-tuned causal Qwen, matched
  training exposure, and a retrained Block8 hierarchy ablation. State which
  claim the comparison can support. [Publication design](../block8_publication_comparison.md).
- Optimizer, losses, schedule, seeds, fixed endpoint and checkpoint selection rule.
- Within-block/gold-prefix and complete-answer evaluation, including genuine EOS.
- Language, code, retention and all four structured suites; root-level statistics.
- Tracking/reused versus independent confirmation and training-seed limits.
- Practical success/noninferiority criteria and meaningful failure categories.
- Finite work, storage, write, retry and elapsed/inactivity policies.
- Per-GPU-process CUDA ceiling, cgroup limits, guardian and validated host reserve.
- Bounded feasibility/software gates and save/restore/continuation evidence.

## Outcome-dependent next actions

| Outcome | Interpretation still supported | Next action | Recipe consequence |
| --- | --- | --- | --- |
| Meaningful improvement with guards retained | | | |
| Null / negative result | | | |
| Mixed gains or retention regression | | | |
| Infrastructure, format or admission failure | | | |

## Dated outcome and recipe update

Fill after closure; preserve the accepted snapshot. Link immutable results,
audits and actual resource measurements. Explain what changed in understanding
and whether the broader strategy needs revision. Mark recipe changes adopted,
retained, rejected or unresolved and update the per-scale recipe ledger.

Final reproducible recipe steps should contain only justified production stages
and validation gates. Keep exploratory detours as evidence, not mandatory reruns.
