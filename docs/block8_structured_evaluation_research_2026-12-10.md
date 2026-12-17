# Structured reasoning evaluations for the embedded Block8 hierarchy

Research recommendation, 2026-12-10. No new evaluation, data generation, model
download, training, benchmark or code execution was launched for this report.
The running latent-weight experiment and its sealed endpoints/panels are unchanged.
The recommendations below are prospective hypotheses, not measured capabilities
of our model or an executable protocol.

## Recommendation

Add **standard 9x9 Sudoku and short-answer graph reachability/search first**,
while preserving a separate general-language capability panel. Then add one
path-planning or graph-coloring task. Use ConceptARC as a later test of
abstraction and composition, after format/length handling is reliable. A small
suite that separates constraint solving, search and output reliability will be
more informative than immediately collecting many unrelated puzzle benchmarks.

The desired evidence has two axes: close-to-AR language/task capability, and a
reproducible structured-reasoning advantage at a stated training and inference
budget. Neither axis follows from the name “concept,” a hierarchy, pooling, or
good token accuracy. The current sorting deficit is a reason to add controlled
structure tests, not evidence that the hierarchy already has the intended benefit.

| Priority | Evaluation | What it tests | Primary outcome | Engineering burden and main caution |
| --- | --- | --- | --- | --- |
| 1 | Standard 9x9 Sudoku; 4x4 only for admission/sanity | Mutually dependent assignments and global constraints across a multi-block answer | Fraction of entire boards valid, clue-preserving and complete | Low-to-moderate: parser/validator are simple; uniqueness, difficulty and symmetry-safe data lineage require care |
| 2 | ProsQA-style graph reachability with controlled depth, branching and distractors | Search/composition with a short answer, reducing long-output confounds | Correct reachable target or balanced reachability label, with genuine EOS | Low-to-moderate: graph generator and trusted BFS oracle; group isomorphic graphs and their queries |
| 3a | Mazes/shortest-path planning | Long-horizon decisions, dead ends and global path consistency | Valid goal-reaching path; shortest-path success reported separately | Moderate: topology/difficulty splits and action serialization; accept equivalent paths |
| 3b | Graph k-coloring; a compact alternative to 3a | Global consistency without a unique reference solution | Entire valid coloring using at most k colors | Low-to-moderate: reliable SAT/feasibility labels and isomorphism grouping; no post-generation repair |
| 4 | ConceptARC, then carefully scoped ARC tasks | Transfer of spatial rules, abstraction and unseen compositions | Exact output grids, grouped by task and concept | Moderate-to-high: long grid serialization, task-level leakage and small effective sample size |
| Later | PlanBench Blocksworld/Logistics, including renamed-domain variants | State tracking, action prerequisites and planning transfer | Executable plan reaches goal under trusted transition rules | Moderate-to-high: PDDL/validator integration and trace budgets; ordinary Blocksworld may be too easy for strong reasoning baselines |

These are proposed priorities and effort bands, not measured implementation times.
The task-specific literature below motivates them; it does not establish that our
eight-token model will win.

## What the published results do and do not support

The original **Next-Concept Modeling** paper directly motivates Sudoku. Its
25M generator reports fully solved-board rates of 99.5/96.5/86.1% at 40/35/30
provided clues, using12 hierarchy levels; the cited25M greedy AR figures are
14.6/5.1/1.0%. Those AR figures are inherited from another paper. Original NCM
refines a representation of the whole board across levels, permitting revisions.
Our embedded Qwen hierarchy instead produces and irrevocably commits successive
eight-token blocks in one backbone traversal each. Thus these published numbers
are external context, not a matched comparison, our expected scores, or proof
that the original result survives block commitment. [Original NCM, section4.4
and appendixD.3](https://arxiv.org/html/2610.14162v1#S4.SS4).

HRM and TRM motivate Sudoku, mazes and ARC as tests of latent computation. TRM
reports87.4% on Sudoku-Extreme,85.3% on Maze-Hard,44.6% on ARC-AGI-1 and7.8% on
ARC-AGI-2, using task-specific models, repeated latent/answer refinement, deep
supervision and substantial augmentation. These are not fixed one-traversal
Qwen blocks, and their reported comparison does not measure the benefit of our
specific hierarchy. [TRM paper, sections4–5](https://arxiv.org/html/2510.04871v1#S5).

AR is not inherently unable to solve Sudoku. A NeurIPS2024 study reports94.21%
fully correct puzzles after causal Transformers are trained on logical solving
steps. The training procedure and dataset differ from the NCM study. This is
exactly why an answer-only AR control and a separately budgeted reasoning-trace
AR control are both useful; weak direct-answer AR alone is insufficient for a
general superiority claim. [Shah et al.,2024](https://papers.nips.cc/paper_files/paper/2024/hash/67b31ca159553d5593e62d7b998d63ea-Abstract-Conference.html).

Coconut supplies a particularly useful complementary task: ProsQA expresses
graph relationships in language and requires identifying a reachable target.
Its latent method repeatedly feeds hidden states back into the model, and its
paper compares it with answer-only and CoT baselines. Benefits on that setup
motivate a graph-search probe, not an assumption that our latent updates perform
BFS or inherit the same benefit. [Coconut paper, section4](https://arxiv.org/html/2412.06769v4#S4).

Graph-coloring research finds both difficulty and problem-framing effects in
several2025-era LLM/reasoning baselines, even on small graphs. This supports
varying graph structure and wording instead of relying on one prompt template;
it does not establish that every current AR model is weak on this task.
[Heyman and Zylberberg,2025](https://arxiv.org/abs/2502.07087).

## Sudoku: proposed evaluation contract

**Start with standard9x9 puzzles and independent whole-board verification.**
Use4x4 puzzles for format admission, scorer tests and a tiny held-in learnability
check; do not present4x4 success as evidence of hard reasoning. A fully supplied
board and a one-blank board are useful copying/format controls, not reasoning
benchmarks. Keep these controls separate from the puzzle score.

For each9x9 candidate, a trusted, non-generative validator should require exactly
81 values in 1..9, correct dimensions, unchanged clues, and all row/column/box
constraints. Primary success is the **entire board**, not average cell/token
accuracy. Report parsing failure, clue violations, row/column/box violations,
premature EOS and truncation separately. Also report unknown-cell accuracy,
because counting supplied clues can make a poor solver look accurate. Accept any
valid completion when puzzles are intentionally non-unique; otherwise verify
unique solvability during preparation with a bounded solver that stops after
finding two solutions. A unique reference cannot simply be assumed from a file.
Following the current workflow, strict completion also requires genuine EOS
within the fixed horizon; report semantic board validity separately. Parsing
must enforce the predeclared output contract instead of silently extracting a
correct board from arbitrary extra or truncated output.

For comparability with the original NCM task, include40/35/30-clue strata. Treat
clue count as a distributional variable, not a complete difficulty definition:
also stratify by a pinned solver's declared strategy/backtracking measure and
report its exact version/settings. Add sparse-clue or extreme puzzles only after
the basic distribution has a useful non-floor success rate. Predeclare whether
the task is solving standard puzzles or inferring unfamiliar variant rules;
those require different scorers and training support.

**Split before augmentation.** All clue masks, digit relabelings, valid
row/column/band/stack permutations, transposes and prompt versions derived from
the same puzzle/solution source must remain together. A generator that starts
from one cyclic completed grid and only permutes it cannot establish
generalization to new structural solution classes. Group by source solution and
known generator ancestry, then audit symmetry equivalence across splits with a
trusted method. Digit renaming alone is not full Sudoku canonicalization; do not
claim a complete orbit audit from a partial normalization. Exact canonicalization
or conservative grouping should be budgeted explicitly rather than enumerating
an enormous symmetry group naively.

The Sudoku-Extreme dataset card states unique solutions and mathematically
inequivalent train/test puzzles, with hardness rated by tdoku backtracking. Those
are source claims to preserve and audit for any extracted subset, not a reason
to randomly re-split augmented examples. Its builder applies Sudoku-preserving
digit and structural shuffles. [Dataset card](https://huggingface.co/datasets/sapientinc/sudoku-extreme),
[official preprocessing](https://raw.githubusercontent.com/sapientinc/HRM/main/dataset/build_sudoku_dataset.py).

**Freeze the output representation before scoring.** A full row-major board is
closest to the published Sudoku task. A missing-cells-only representation can
separately diagnose clue-copying errors, but is a different interface and must
not silently replace the primary one after looking at results. Fix separators,
row boundaries and allowed edge whitespace. Do not use a grammar/constraint mask,
solver correction, best-of-many filtering or clue overwriting in the primary
native evaluation. A repair-assisted condition, if later studied, needs its own
label and charged compute.

Qwen subword tokens are not Sudoku cells: adjacent digits, spaces and newlines
can change token counts and block boundaries. Measure actual tokenizer lengths
for all input/output formats before a launch. An eight-token block may span
several cells or cut across a row; never call it an eight-cell block. Reserve
room for the longest legitimate answer and EOS under the same cap for all models.
Do not silently inherit a generation horizon sized for the current short tasks,
or drop hard puzzles because their answers are longer. A second serialization
can be a predeclared sensitivity diagnostic applied to every model; choosing
each model's best format posthoc is not a fair primary comparison.

## Complementary task contracts

**Graph reachability/search.** Begin with directed graphs or ProsQA-style natural
language relations; vary shortest-path depth, branching, distractor count and
dead-end structure independently of superficial prompt length where feasible.
Use unseen graphs and disjoint name/wording variants, with all queries on one
graph grouped. Balance labels/options, randomize their positions, and include
unreachable distractors so guessing the first named target cannot work. Trusted
BFS supplies labels; a generated proof path is optional diagnostic output, not
required for scoring a correct final answer. Short final answers test whether the
first eight-position canvas can use the whole prompt to solve a compositional
problem. They do **not** by themselves demonstrate reliable long multi-block
generation; this is why Sudoku should accompany them. The official Coconut
repository includes ProsQA data and answer-only/CoT/latent configuration options.
[Official implementation](https://github.com/facebookresearch/coconut).

**Mazes.** Vary maze size, shortest-path length, branching and misleading corridors;
group each topology and its rotations/reflections/start-goal variants. A compact
action sequence is easier to validate than a long copied grid. Simulate the
actions with trusted code: every move is legal and ends at the goal. Report
shortest-path success and excess path length separately from simple valid
completion. Accept alternative valid/optimal paths instead of matching one
arbitrary reference. A bitmap/path-mask interface is closer to HRM/TRM; changing
it to action text makes a related task, not a literal reproduction of their
reported score. The official HRM builder imports Maze-Hard and applies optional
dihedral augmentation. [Builder](https://raw.githubusercontent.com/sapientinc/HRM/main/dataset/build_maze_dataset.py).

**Graph coloring.** Start with known-solvable k-coloring and accept every assignment
that colors all vertices with at most k labels and gives unequal labels to each
edge's endpoints. Exact match to one reference coloring would incorrectly reject
many correct answers. Group graph isomorphisms, vertex renamings and color-name
permutations. Difficulty should vary graph size/density and structural traps,
not just color count. A later satisfiable/unsatisfiable decision panel needs an
independently bounded exact oracle; failure to find a coloring is not an
unsatisfiability certificate. Be explicit when generated graphs have a planted
coloring, and audit that construction for easy label/partition shortcuts.

**ConceptARC/ARC.** ConceptARC has16 groups,10 tasks per group and three test
inputs per task. This is useful for concept-wise transfer, but its160 tasks are
not480 independent tasks. Score all test outputs for a task together, including
dimensions, and retain task/augmentation families across splits. Its published
design targets abstraction and generalization rather than a single aggregate
accuracy. [Official corpus](https://github.com/victorvikram/ConceptARC),
[paper](https://arxiv.org/abs/2305.07141).

Predeclare attempt count: our primary comparison can use one answer, while any
official multi-attempt score must be reported separately with matching rules and
compute. Public ARC/ConceptARC material can be in pretraining or prior experimental
training; call it a public benchmark, not newly unseen data. New compositions,
color/size shifts and manually checked generator-held-out tasks would provide
stronger transfer evidence. Do not infer semantic latent concepts from success
on a benchmark named ConceptARC. The ARC repository explicitly warns against
repeated tuning on evaluation tasks. [ARC-AGI-1](https://github.com/fchollet/ARC-AGI).

**Planning later.** PlanBench has established Blocksworld/Logistics-style
evaluation infrastructure. Use a trusted state-transition or plan validator,
checking every action precondition and final goal; exact trace matching is
inappropriate. Include renamed/obfuscated domain versions as a transfer axis.
The official leaderboard already has strong reasoning-model performance on
ordinary Blocksworld, so choose difficulty from blinded development results,
not a claim that AR necessarily fails. Keep direct plans, bounded CoT plans and
verifier-guided repair/search as distinct conditions.
[Official PlanBench repository](https://github.com/karthikv792/LLMs-Planning).

## Fair controls and the inference-compute question

| Control | What it answers | Limitation |
| --- | --- | --- |
| Native hierarchical8, fixed eight-token commitment | Does our deployed generation path solve the task? | Multiple blocks remain irreversible; no whole-board revision is available |
| Same adapted weights, ordinary causal AR decoding | Is capability present in the backbone but lost on the native path? | This changes attention/position geometry and training-use alignment; it does not isolate hierarchy causality |
| Original pinned Qwen AR, same task interface | What capability does the unadapted backbone already have? | Different adaptation history; by itself it is not a matched training control |
| Independently AR-fine-tuned Qwen from the same common start | Does the whole hierarchical training/generation recipe beat a conventional matched learner? | Needs a separately designed training study; not authorized/launched by this research request |
| Budgeted AR CoT/reasoning and bounded sampling/search | Is any advantage over answer-only AR retained when AR receives explicit thinking compute? | More tokens, solver feedback or samples change the question and must be charged/reported |
| Published NCM/HRM/TRM reference, if feasible later | How does the task relate to established non-AR/latent methods? | Different architecture, task specialization, training, representation and revision budgets; literature numbers are not locally matched measurements |

For a training comparison, match the common starting backbone, training puzzle
roots, supervision availability, true-label/EOS exposure, splits, optimizer
selection opportunity and seed pairs as closely as feasible. A native model
given answer-only labels versus AR trained on solver traces tests a complete
system recipe, not architecture alone; reverse asymmetry is equally problematic.
Count frozen codec/teacher acquisition and training separately rather than hiding
that cost. Keep all references/labels/masks/teacher codes outside the native
prompt-only forward API. Do not introduce a custom baseline in place of the
established AR control; an eventual matched hierarchy ablation would be an
additional mechanism study, not the principal comparison or a change to this run.

Publish two inference views rather than claiming a single notion of “fair”:

1. **Matched direct-answer policy:** same puzzle prompt and output contract,
   precision, context allowance, answer horizon, deterministic/sampling policy,
   EOS handling, attempts and absence of tool feedback. Report the actual compute
   required by each path; equal answer tokens do not mean equal work.
2. **Budgeted quality–compute comparison:** separately cap and charge total
   backbone traversals, processed positions and available FLOP estimates, output
   plus scratchpad tokens, samples, verifier calls and end-to-end latency/memory
   on the same hardware. Give AR a declared CoT/search budget; repeated latent
   methods receive their declared latent iterations. A direct native output
   compared with unbounded AR thinking is a different operating point, while a
   fast direct native score versus deliberately starved AR cannot support a
   broad reasoning claim. Use a predeclared finite ladder, not adaptive retries
   until a desired winner appears.

Preserve the current uncached mathematical attention policy for matched
correctness comparisons unless a new independently validated policy is sealed.
For later practical speed claims, also measure each method's optimized supported
cache path under its own clearly labeled policy; forcing AR to recompute its
whole prefix is not representative of normal AR serving. Do not pool numerical
cohorts or infer speed from a count of model calls of different sizes. Our32
embedded hierarchy updates are not32 independent full-backbone evaluations.

A causal contribution claim ultimately needs a prospectively trained matched
mechanism control, not just zeroing a hierarchy at inference, which can create an
out-of-distribution network. A future flat/block-matched or hierarchy ablation
should retain eight-token commitment, initialization and task exposures while
accounting for added parameters and computation; capacity and compute matching
may require different controls. Give both recipes comparable optimization and
selection opportunities. A native-versus-AR gain shows an overall path/recipe
benefit; it does not establish that the hierarchical layers specifically caused
it. This would be a separately frozen and budgeted experiment under the standing
research authorization, not an extra permission gate. The present assignment is
research only; no hierarchy removal or active-run change is recommended now.

## Keep the language-capability side of the test

Retain the existing short-task and isolated-code panels as continuity checks,
but they are not broad LLM equivalence. Add a compact held-out instruction-
following panel and a separate natural-language task panel appropriate to the
base Qwen model, with a prespecified non-inferiority margin and blinded scoring.
Programmatically verifiable instruction following can reuse IFEval's structure;
that verifies constraints, not factuality or overall prose quality. Its official
implementation accepts prompt/response records and supplies instruction
checkers. [IFEval](https://github.com/google-research/google-research/blob/master/instruction_following_eval/README.md).

For the natural-language panel, choose a small frozen mix of grounded reading QA,
summarization and ordinary coding/instruction tasks rather than another puzzle
collection. Audit dataset terms and contamination before selecting actual items.
Use exact/trusted scoring where appropriate and a blinded paired human rubric
for semantic quality; a judge's format preference should not determine the main
claim. If a language-model likelihood diagnostic is included, distinguish
ordinary AR perplexity from any native conditional loss/pseudo-likelihood; they
need not be the same probabilistic quantity.

“Comparable on language and better on structure” should be a joint decision:
structured advantage on a frozen primary endpoint, language/retention guards,
and replication, all at the declared resource policy. No one aggregate average
should hide a major language or structured-family regression.

## A small staged addition, not a new benchmark sweep

**Admission:** later implement trusted parsers/validators and corruption fixtures;
measure actual tokenizer/context/output lengths; verify EOS/truncation semantics
and recovery without loading an extra8B worker alongside the current run. Use
4x4/fully supplied boards only to establish software/format handling. This report
does not implement those components or authorize model execution.
Candidate boards, graphs and plans must be parsed as data by trusted checkers;
generated Python remains confined to the existing pinned isolated code harness.
Before a future launch, declare finite per-run and aggregate preparation,
solver-work, model-call/token, retry and retained-storage caps, including rejected
cases and failures. Use the project's four-hour durable-progress inactivity
policy for large Block8 runs; this research is not a new absolute-hour training
limit. Report bounded-oracle admission failures rather than silently discarding
the hardest generated instances.

**Frozen capability pilot:** after the active study closes, a separately sealed
pilot could use64 independent9x9 puzzle roots,64 graph instances and64 language
items on each of native8, same-weights AR and original AR:576 model–case
evaluations. This is a bounded floor/ceiling and interface diagnostic, not a
well-powered5pp architectural comparison. Its total source/output positions,
storage, solver preparation and model-call caps must be estimated from actual
token lengths before execution. CoT/search would be a different budgeted phase,
not free retries on these same results.

If all9x9 conditions are at floor, first distinguish unsupported formatting or
missing task training from lack of architectural potential. A later tiny held-in
overfit check and matched puzzle adaptation are more informative than endlessly
extending a zero-shot leaderboard. They must use training/development roots,
leaving a new confirmation panel untouched. Conversely, if all controls are at
ceiling, increase difficulty using development data, not by inspecting test
failures and silently replacing cases.

**Confirmation:** select one primary structured family and freeze a larger
independent test plus language guards and a matched AR-training protocol before
the next training experiment. Hundreds to roughly a thousand independent puzzles
may be appropriate, but choose the number using observed development discordance
and a power calculation. Illustratively, for a paired binary score with20%
discordance, a5pp effect needs about628 independent pairs for an approximate
two-sided5% test with80% power;50% discordance would need about1568. These normal
approximations use n≈(1.96+0.84)^2×discordance/0.05^2 and are planning estimates,
not a registered sample-size calculation.
Repeated augmentations of64 roots do not produce that many independent pairs.

Use paired per-root success differences, stratified/clustered intervals by
difficulty/family, explicit gain/loss counts, and at least additional matched
training-seed pairs before claiming a stable recipe. Repeated model samples,
tokens, cells, graph queries and augmented views are nested observations, not
new training seeds or independent root tasks. Register the primary metric and
practical margin before confirmation, report all families/attempt budgets, and
avoid choosing the best checkpoint or serialization from the final panel.

## Availability, licensing and reuse burden checked2026-12-10

Repository licenses below describe the observed code/corpus repositories; they
are not blanket permission for every upstream puzzle source or checkpoint.
Preserve this repo's GPL-3.0 and all imported third-party notices. Pin versions,
record provenance and resolve unknown data terms before copying data into a
new workflow.

| Resource | Observed status/terms | Consequence |
| --- | --- | --- |
| [HazyResearch NCM](https://github.com/HazyResearch/ncm) | Code repository identifies MIT; its linked ncm-datasets card was not accessible through the research browser | Reuse algorithm/interface ideas with attribution; dataset license/provenance remains an acquisition prerequisite |
| [HRM](https://github.com/sapientinc/HRM) | Code repository identifies Apache-2.0 | Useful dataset-conversion references; no inference that all upstream Sudoku data share that license |
| [TRM](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) | MIT repository, currently archived/read-only | Pin a known revision; maintenance status matters; do not copy the model's training recipe/large augmentation counts blindly |
| [Sudoku-Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) | Public card provides source/uniqueness/split claims but no explicit license was visible in the inspected card | Resolve source-specific terms; prefer a provenance-controlled generated set if those terms cannot be established |
| [Maze-Hard](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k) | Public files, but no dataset card or license visible in the inspected page | Resolve terms/provenance before ingestion or use an owned procedural generator |
| [Coconut/ProsQA](https://github.com/facebookresearch/coconut) | Official repository identifies MIT and includes ProsQA data | Inspect the pinned data files and any upstream notices when selecting a subset; no need to run Coconut to reuse the task design |
| [ConceptARC](https://github.com/victorvikram/ConceptARC) | Official corpus repository identifies MIT | Preserve notices and task grouping; its public availability/pretraining exposure limit freshness claims |
| [ARC-AGI-1](https://github.com/fchollet/ARC-AGI) | Official repository identifies Apache-2.0 and warns against evaluation leakage | Keep development separate from final task scoring and declare official versus custom attempt policy |
| [PlanBench](https://github.com/karthikv792/LLMs-Planning) | Official repository identifies MIT | Audit separately imported planners/validators and domain notices; executable models are not needed for planning this addition |
| [IFEval checker source](https://github.com/google-research/google-research/blob/master/instruction_following_eval/instructions.py) | Apache-2.0 notice in official checker code | Reuse trusted checker code under its notices; verify selected prompt-data provenance separately |

**Do not make discontinued Sudoku-Bench variants the first dependency.** The
official SakanaAI repository now states the project is discontinued and its
source/project materials are unavailable. Its historical report remains useful
motivation, not an available maintained evaluation package.
[Current repository](https://github.com/SakanaAI/Sudoku-Bench),
[historical paper](https://arxiv.org/abs/2505.16135).

The separate Nikoli100 collection remains available as100 handmade standard9x9
puzzles under CC BY4.0, with requested Nikoli attribution. It could serve as a
small external holdout, not a large training source or a statistically decisive
suite by itself. Public puzzles/solutions and any viewed examples must not be
described as guaranteed unseen in backbone pretraining.
[Current dataset card](https://huggingface.co/datasets/SakanaAI/sudoku-bench-nikoli).

## What would count as evidence of value

- A replicated, paired improvement in entire valid solutions on frozen new roots
  at a declared inference/training budget, while the language/causal guards pass.
- Transfer across difficulty, renaming/serialization and generator families;
  success confined to one generator or familiar solution orbit is weaker evidence.
- A transparent quality–compute tradeoff when AR receives bounded thinking/search,
  rather than only a comparison with a weak answer-only policy.
- Mechanism evidence from a separately controlled hierarchy study, beyond a name,
  attention picture or one favorable puzzle family.

A native loss on these tasks is also valuable: it can reveal that whole-solution
revision or more latent computation, rather than hierarchy alone, was important
to published NCM/TRM results. Such an outcome would motivate a reviewed future
architecture experiment; it would not justify rewriting the current result or
adding hidden repair to the primary score.

## Research bounds and remaining uncertainty

Research used14 search queries and24 distinct primary-resource URL openings
(including one inaccessible data card), within caps of16 queries/24 resources.
A conservative bound on local text reads is under1MB, below20MB. The report is
bounded to64KiB. No datasets/weights were downloaded and no model/solver/generated
candidate program was executed. Only this Markdown file was written. No software/scientific
source changed, so this research-only deliverable does not claim a new pytest or
Ruff pass.

This is a targeted source review, not an exhaustive survey or a guarantee of
current best-in-class performance. Exact NCM-dataset terms, some upstream puzzle
rights, final tokenizer horizons, full8B evaluation costs and statistical power
remain to be resolved in a future concrete protocol. All proposed sample counts,
effort bands and successor branches are recommendations, not an amended active
experiment or authorization to start one.
