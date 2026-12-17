# Completed actual full-state recovery gate

The actual two-process gate restored the full8.25B model, FP32 AdamW moments,
private/global RNG and training/scheduler state exactly, then completed another
full-backbone update. The independent metadata closure passes. This establishes
one measured recovery/continuation on this Spark configuration; it is not a
quality, speed, peak-memory or uninterrupted-trajectory equivalence result.

## Measured state

| Quantity | Saved step1 / freshly restored | After continued step2 |
| --- | ---: | ---: |
| Model parameters | 8,250,600,480 | 8,250,600,480 |
| FP32 optimizer moment elements | 16,501,200,960 | 16,501,200,960 |
| Optimizer parameter tensors | 578 | 578 |
| Private stochastic-rounding draws | 8,250,600,480 | 16,501,200,960 |
| Finite hierarchy gate gradients in the update | 32 | 32 |
| Unclipped gradient norm | 0.0675194 | 0.1166412 |

The saved payload contained82,508,452,341 bytes in1,388 shards. The sealed save
worker measured the resident state both before and after writing and found exact
equality. A distinct process then hashed and loaded all shards, restored every
FP32 moment and RNG state, and matched all four resident hashes before step2.

| Resident component | Saved / loaded SHA256 prefix | Continued SHA256 prefix |
| --- | --- | --- |
| Model | `c0f1e921e0ea` | `00c6fc65ca7a` |
| Optimizer, including private rounding state | `04374d8f3621` | `203e006691f3` |
| Global RNG and sampler | `9cca52c80934` | `9cca52c80934` |
| Training / scheduler | `b9bc59f9a764` | `bf12542289ed` |

Full hashes and tensor descriptors are in the native results and checkpoint
manifest. The unchanged global RNG hash is compatible with deterministic
forward operations; the separately recorded private optimizer stream advances.
The continued model hash changes and all32 gate gradients are finite. Gradient
presence does not mean every individual scalar gradient is nonzero.

## Operational history and limits

The original save uses sourceb61b2650. The first restore attempt fails admission
before model loading because it reserves two additional full checkpoints for a
job that writes no new full state. The reviewed sourcefa4758ae corrects only
restore disk admission, source dispatch and compact plan serialization; its
strict AST guard preserves model/data/objective/optimizer logic. It passed978
full software tests, three optional skips and Ruff before the actual restore.
The immutable plan/resolved configuration and original failed attempt remain.

The second restore is the same uninterrupted worker from attempt
`20261210T122516Z-1b91b278`. It has a long quiet interval and later completes
without being killed or restarted. A separate four-MiB GPU probe initially
fails allocation. Targeted clean-cache advice on the owned checkpoint frees
31.6GB; the identical probe then passes, as does a separate exact-small-RNG
probe. These observations establish the small allocation improvement, but do
not identify the call responsible for the full worker's wait or establish a
controlled causal explanation for its eventual completion. No root setting,
global cache flush or checkpoint payload write occurs. The administrator
debugger request becomes unnecessary.

Observed save/restore job elapsed times are695.97s and2866.25s. The restore
overlaps operational probes and CPU software validation and includes the quiet
interval; these are not isolated performance benchmarks. Four-hour inactivity
and finite non-time budgets remain unchanged. No extra attempt or retry-policy
exception is implemented or consumed.

Admission retains107,007,205,760 bytes of declared full gradient/optimizer/
activation memory against119,699,120,128 bytes of then-known capacity, plus
the30GB free-disk floor and64MiB additional restore metadata. These are admission
estimates; the program does not record a new actual CUDA peak. Save and quality
training keep the original two-atomic-checkpoint staging requirement.

## Independent closure and disposition

`validation/recovery-audit/completed-audit.json` passes on its first actual
attempt, reading21,050,577 bytes in4,537 bounded work units. It independently
rehashes sealed source and metadata, binds owning closed publications/receipts
and the operational revision/admission, checks equal worker-measured resident
hashes, full FP32 moment descriptors, finite continuation and successful
retirement. It does not reread live tensors after worker exit, independently
replay the source AST guard or claim equivalence to an uninterrupted CUDA run.

After the restore result closes, the retirement worker verifies every saved
payload hash and removes only this successful disposable gate's payload.
Manifests, hashes, the retirement marker and all failed outcomes remain.
The gate checkpoint is intentionally no longer resumable. Both quality arms
still initialize from the same original broader a7cb142a parameter export with
fresh optimizers; gate parameters never initialize them. Their own checkpoint
and recovery contracts are unchanged.

The controller proceeds to the common-initial development evaluation. Neither
new quality arm has trained at the time of this gate report. A separate
observational source candidate is under full CPU validation and has not replaced
the running fa executor.

Run root: `runs/block8_latent_weight/20261210-latent001-r2`.
Authoritative evidence: `results-recovery_save.json`,
`results-recovery_restore.json`, `results-recovery_retire.json`, their owning
receipts, `executor-current.json`,
`validation/executor-registration.json`, and
`validation/recovery-audit/completed-audit.json`.
