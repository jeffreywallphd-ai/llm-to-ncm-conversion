# Block8 memory failure and guarded recovery

The December 15 recovery exhausted host memory. Its user-service journal records
an OOM kill at15:30:55 UTC and terminal `oom-kill` at15:32:05. Before that event,
MemAvailable reached zero. The host boot ID remained the15:06 boot; this later
event is a verified process kill, not another verified host reboot. The reason
for the earlier host reboot is unproven. All505 committed evaluation cases
(452 original,53 common-initial native) were rehashed and retained unchanged.
The three interrupted attempts and their charged work remain preserved.

## Protection and operating procedure

The independent guardian in `src/ncm_lab/runtime/memory_guard.py` stops only the
bound experiment service. It uses verified owned cgroup membership and PID
handles, with these initial inference-recovery settings:

- Stop after two one-second observations below12GiB host MemAvailable.
- Stop immediately below8GiB; record an internal warning below16GiB.
- Enforce56GiB CUDA allocator memory and40GiB cgroup memory, with worker swap
  disabled. These ceilings limit use; they do not preallocate that memory.
- Bind the worker to the guardian's lifetime. Loss of the guardian also stops the
  worker. The guard runs outside the worker's cgroup.
- Apply the CUDA ceiling in each GPU-owning process. The setter does not propagate
  to children. This recovery verifies that all15 core publications are closed;
  spawned core workers only verify them, while the bounded parent owns inference.
- Preserve diagnostics, failed/interrupted journals and committed cases after a
  stop. Diagnose active tensors versus reserved memory and host pressure, test a
  bounded repair, then resume under the remaining declared work/retry allowance.

These requirements are recorded in AGENTS.md for subsequent work. Future phases
must justify their own CPU/CUDA ceilings against measured demand; the inference
ceilings are not a demonstrated optimizer-memory budget. The full evaluation
retains four-hour durable-progress inactivity checks and finite non-time budgets,
with no absolute hour limit. The transient services do not survive a host reboot.

## Validation

129 focused guard, host-memory/admission, monitoring and exact-resume-registration
tests pass in38.76s; root Ruff passes. One earlier collection failure imported the
primary checkout through the shared venv; it remains recorded. The successful
run explicitly sets PYTHONPATH to this worktree.

Actual Linux software tests verify that simulated low RAM terminates its sleeping
target while a separate sentinel stays alive, and that stopping a guardian stops
its dependent sleeping worker. No real host pressure or model work is used for
these termination tests.

A bounded GB10 software probe exercises changing allocation sizes under the same
6.426GB ceiling and compares identical seeded BF16 Math SDPA outputs:

| Allocator | Peak active GB | Peak reserved GB | Allocation retries | Output comparison |
| --- | ---: | ---: | ---: | --- |
| Native default | 0.906 | 6.405 | 1 | Identical hash |
| Native expandable segments | 0.906 | 0.929 | 0 | Identical hash |

This is software evidence for the synthetic allocation pattern, not a model
quality claim. Expandable segments target fragmentation from changing allocation
sizes, as described in [PyTorch's allocator documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).
The actual installed runtime is Torch2.13.0+cu130 on GB10. Earlier failed helper
digest/fraction checks and their full allocated budgets remain preserved.

## Full-model diagnostic

The original169-file scientific executor `5cf3bc753446…` is byte-identical and is
loaded from its immutable executor snapshot. The new guardian lives in the current
operational package. No model weights, hierarchy updates, prompts, masks, EOS
rules, answer caps, attention backend or cache policy change. The resource overlay
explicitly selects expandable segments and the enforced ceilings.

| Actual common-initial native case | Prompt tokens | Generated tokens | Calls | Peak active GB | Peak reserved GB | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Previously committed parity case | 2813 | 35 | 5 | 19.262 | 19.405 | Exact cached tokens, genuine EOS |
| Previously interrupted case | 2861 | 840 | 105 | 20.981 | 21.125 | Completed at frozen output cap |

The diagnostic runs110 native forwards in total. Minimum observed available host
RAM is98.511GB. Its closed phase owner is completed, and the guardian closes
normally after the worker exits. A startup test also verifies that a64MiB request
is rejected under a32MiB allocator ceiling before loading weights. Capping at840
is a censored model answer, not task success. No score is changed or inferred from
this memory test.

All recovery artifacts are under
`runs/block8_position_weight/20261211-position-loss-r1/recovery/`:

- `resume-20261215-r2/resource-failure.json`: confirmed resource failure.
- `memory-guard-smoke-20261215-r1/`: target isolation and lifetime dependency proofs.
- `allocator-probe-20261215-r2/`: bounded synthetic controls and failed prior scope.
- `bounded-diagnostic-20261215-r1/diagnostic-result.json`: full-model result,
  SHA256 `1d1d01aceede9a158f464f06beb94d2d59067cdc5f6eff752f3a5195b4fbf14a`.
- `guarded-resume-20261215-r1/`: gated original-workflow resume configuration,
  guardian, resource overlay and all505 prior case-file hashes.

The diagnostic does not consume the original evaluation's final retry. That
retry is launched only after verifying the closed diagnostic and all15 core
publications. Its original scientific plan stays sealed and all three prior
attempts' work is carried forward. New and historical cases have the same
checkpoint/data/decoding contract, with reuse explicitly recorded. Raw producer
elapsed totals may span memory policies; do not interpret those mixed totals as
a uniform performance comparison. Use the resource-policy map before any such
analysis. The remaining structured profiles and original8-token quality work
are still required before a successor or fresh16-token experiment is selected.

At16:20 UTC, the guarded original evaluation has advanced from53 to57 committed
native cases. The first new case is the formerly interrupted840-token case; its
tokens match the successful diagnostic exactly. A separate recovery receipt
rehashes all505 earlier files unchanged, confirms all prior phase work is carried,
and observes the guardian healthy with98.3GB host RAM available. This proves
resumed execution past the failure point, not completion of the seven profiles.
