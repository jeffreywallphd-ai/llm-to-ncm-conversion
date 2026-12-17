# Intermediate text commitment with the full native hierarchy

This inference-only workflow implements the next decision from the completed
conditioning/commitment experiment. Two fixed exports, original step 20,000 and
offline 500, each generate on the same 64 development conversations with commitment
widths 2 and 4. All eight prediction slots and all 32 physical hierarchy updates
remain active on every proposal. Only the committed prefix enters the text cache;
EOS in a discarded slot is ignored. The last proposal requires `8−width` extra
query positions beyond the emitted-token horizon.

The experiment produces 256 new responses at a 256 emitted-token cap and binds the
256 exact prior one/eight-token responses for these models as immutable controls.
The old observations are reused explicitly, not presented as fresh independent
replication. There is no codec fitting, generator training, teacher correction,
model download, new locked-test access or external autoregressive baseline.

## Frozen analysis

The four primary contrasts are run-at-least 32 consecutive identical-token rate,
commit 2/4 minus commit 8, separately for the two exports. Use 10,000 shared,
reference-length-stratified whole-conversation bootstrap draws, approximate 98.75%
intervals and four exact McNemar tests with Holm adjustment. Zero discordance
receives a conservative nonzero interval. All four new conditions complete before
comparison. No checkpoint or automatic quality winner is selected.

Secondary checks include genuineEOS, empty/capped responses, lengths, reference
agreement and Python syntax. A separately declared periodic-token endpoint detects
contiguous runs of at least 32 tokens with period 1..8 and at least two complete
cycles. It is still a token-pattern proxy, not semantic correctness; patterns such
as indentation or punctuation may qualify. It was added because the preceding
qualitative review found multi-token loops missed by identical-token runs.

Before launch, bind two independently derived math checks and one code task by
their exact prompt-ID hashes. The math answers are `(7,21)` for the binomial
problem and 6 for block counting. Final-answer agreement uses the last nonempty
line: both numbers for the pair, last numeric value for the scalar. Numbers-only
format compliance is separate. This narrow parser can miss valid alternative
presentations and does not validate reasoning; there are only two gold prompts.

The Caesar-cipher task has eight trusted lowercase-input tests covering left and
right shift, wraparound, spaces/punctuation, zero/full/large offsets and an empty
message. Tests call the positional API `(message, offset, direction)`. Admit only
one closed Python code block containing the named function,
with bounded AST structure and a narrow safe-call subset. Do not run demonstrations
or top-level statements. Unsupported forms are unknown, not fabricated failures.
Passing tests concerns the extracted function, not the truth of claimed example
outputs or quality of the full answer.

Generated functions execute only inside a Bubblewrap container with separate user,
PID, mount and network namespaces, a cleared environment, read-only `/usr` and
`/lib`, no home directory and a private temporary filesystem. AST admission rejects
imports, introspection, file/process calls and arbitrary calls. Pin the Bubblewrap
and Python executable hashes. Per invocation:2 CPU seconds (3 hard),6 wall seconds,
512 MiB address space,1 MiB file-size limit,32 file descriptors, no core dump and 16 KiB
output cap. Infrastructure failures remain unknown and stop the comparison for
inspection. Never execute generated Python in the host environment.

Six previously selected development prompts receive explicit completion rubrics:
complete naval fiction scene; concise complete binomial result; cipher function
and consistent demonstration; completed block total; coherent safe medical
framing; rationale followed by the movie yes/no answer. Any supplementary AI review
is descriptive, uses the frozen rubrics, and is not a population-quality estimate
or human review. Earlier model outputs for these prompts have already been seen.

## Bounds and recovery

There are five serial jobs: four generation conditions and one comparison. At
worst, new generation needs 49,408 prefill/native/cache calls, plus 10,000 CPU
bootstrap units and at most eight isolated code invocations. Each job allows at
most two reviewed attempts. Per attempt caps are 40,000 work units,40 million visible
positions,300,000 answer/canvas positions,512 MiB retained storage and 1 GiB logical
writes. Per-job aggregate caps double these. Experiment caps are 120,000 units,
120 million visible positions,1 million answer/canvas positions,2 GiB storage and 4 GiB
writes. Worker logs are capped at 8 MiB each. Real execution preserves 50 GB free disk.

The full Block 8 four-hour durable-progress inactivity guard remains enabled;
elapsed time is observed without an absolute-hour cutoff. Completed case records
are atomic, hashed and reused on resume. Failed receipts and charges remain. A
scientific/source correction requires preserving the old experiment and creating
a new sealed plan; transient retries use the same frozen source. All source,
cohort, model, old-control and quality contracts are immutable.

## Commands

Model-free preparation:

```bash
./.venv/bin/python -u \
  scripts/run_block8_commitment_probe.py \
  --parent runs/block8_mechanism/20261203-fixed500 \
  --quality runs/block8_commitment_probe/preparation-20261203/quality.json \
  --output runs/block8_commitment_probe/20261203-width2-4
```

Execute/resume the prepared plan:

```bash
./.venv/bin/python -u \
  scripts/run_block8_commitment_probe.py \
  --output runs/block8_commitment_probe/20261203-width2-4 --execute
```

The agent launch uses the primary checkout as `NCM_REPO_ROOT`, an explicit worktree
`PYTHONPATH`, offline Hugging Face settings and one GPU. Progress is case/step based
in `progress-JOB.json`, per-job logs and `launch.log`. Fixtures test software only.
