# Decision Log

A running record of the scientific and engineering decisions behind the Formalizer
model (informal natural-language math solutions → executable sympy code) and its
post-training pipeline (SFT + GRPO). The goal is to make the *why* behind each
direction — including things that were tried, rejected, or deferred — traceable for
the thesis write-up, not just the *what* (which git history already covers).

Entries are chronological (oldest first). Each entry is written close to when the
decision was actually made. Entries dated before this log existed (2026-09-19) are
reconstructed from `TODO.md` and commit messages, so they're necessarily thinner than
entries written contemporaneously from here on.

---

## 2026-07-22 — SFT prompt format and masking

**Context.** `SFTFormalizerDataset` (`src/trainer/sft.py`) needed to turn
(natural-language answer, sympy program) pairs into single sequences the decoder-only
`Transformer` could train on — the model expects one `idx` + a same-shape, pre-shifted
`targets`, with a flat per-position cross-entropy and no `ignore_index` support at the
time.

**Decisions:**
- Format each example as `<|bos|> <|user|> {answer} <|assistant|> {sympy} <|endoftext|>`,
  reusing the `<|user|>`/`<|assistant|>` special tokens that already existed in the
  tokenizer but had never been wired into any training example.
- Build the loss mask anchored on the `<|assistant|>` token position: mask everything at
  or before it (the prompt) plus trailing padding, keep the completion live. Masked
  positions get `target = -100`, and `F.cross_entropy` gained an `ignore_index=-100`.
- Truncation policy: never truncate away the completion. Rows whose completion alone
  (`<|assistant|> {sympy}`) doesn't fit in `context_size` are excluded from the
  train/val shuffle pool entirely, rather than risking a truncation that cuts the
  `<|assistant|>` anchor itself.

**Also fixed in this pass:** `SFTFormalizerDataset.__getitem__` returning a 3-tuple
(`query, sympy, code_output`) while the training loop unpacked 2 values; a missing
`split` arg in the `__main__` smoke test.

*(Reconstructed from `TODO.md`'s 2026-07-22 entry — see git history for the actual diffs.)*

---

## 2026-09-15 — GRPO scaffolding lands, reward function identified as the blocker

**Context.** With SFT training working, the GRPO stage (`src/trainer/grpo.py`,
`src/trainer/grpo_math.py`) was built out: `GRPOPromptDataset` (prompt-only, per-row
metadata carried through to reward scoring), the clipped-surrogate + KL-penalty loss,
group-relative advantage normalization, and the full rollout/train loop.

**Decision.** `RewardFn` (`src/rewards/base.py`) was deliberately left as just a type
alias — `(prompt_text, completion_text, metadata) -> float` — with no concrete
implementation and no base class, since it's the one piece of the pipeline meant to be
swapped freely per task. `GRPOTrainer` is fully wired and ready to train, but cannot
actually run until a real reward function exists. Logged as the "must do" item in
`TODO.md`.

---

## 2026-09-19 — Found and fixed a real bug: SFT completions never import sympy

**Symptom (reported by the user, not caught by any test).** The SFT-tuned model
generates sympy code using `sp.symbols(...)` etc. but never emits `import sympy as sp`
— the generated code doesn't run.

**Investigation.** Loaded the actual scraped shard
(`data/posttraining/metamath_sympy/metamath_sympy_shard_0000.parquet`) and checked: only
25/500 rows (5%) contain `import sympy as sp` anywhere in the `output` column; the rest
jump straight into `sp.symbols(...)`. This traces to the upstream source dataset
(`tfshaman/metamath_sympy_v1`, itself a MetaMathQA derivative) being inconsistent about
including the import line in its `[|Sympy|]` blocks — not to anything
`scrape_posttraining.py` was stripping out. Also confirmed no alternate import styles
(e.g. `from sympy import ...`) exist in the source data, so a single canonical-line fix
is safe.

**Decision: fix at the data-prep layer (`src/preprocessing/scrape_posttraining.py`),
not in the GRPO reward function.** `clean_sympy_output()` now prepends
`import sympy as sp` to the extracted code block when it's missing, before the
`<|endoftext|>` terminator is appended (idempotent — doesn't duplicate the import if
already present). Confirmed via inspection that `src/trainer/grpo.py`/`grpo_math.py`
never read the `output` column at all (GRPO only uses `answer` as the prompt and
`code_output` for reward scoring), so this fix only affects SFT and needed no GRPO-side
change.

**Decision: don't patch the already-scraped 500-row shard in place.** The user runs
training on a separate SSH machine with the full dataset; re-running
`make scrape-metamath-sympy` there (pulling the fix) was simpler and more correct than
maintaining a patched-in-place copy that could drift from what the scraper would now
produce from scratch.

**Decision: version-bump the SFT output path and mlflow experiment (v2 → v3) instead of
overwriting.** `SFTTrainer.train()` always fine-tunes fresh from the pretrained base
checkpoint (never resumes from a prior SFT checkpoint), so re-running with corrected
data doesn't need a "resume" step — but `scripts/train_sft.py`'s `FINAL_MODEL_PATH` and
the `mlflow.set_experiment(...)` name were still pointing at the same
`models/sft/formalizer_v2/` directory and `Formalizer_Finetuning_v2` experiment as the
buggy run. Since `resume_from_checkpoint()` picks "latest checkpoint by step number" in
that directory, leaving the path unchanged risked a fresh (correct-data) checkpoint
sitting next to a stale (buggy-data) one and being ambiguous later. Bumped both to `v3`,
following the same pattern already used once before for a similar reason
(`fef7e75 chore: change experiment name for v2 training`). This also has the side
benefit of keeping the v2 (no-import) model around as a baseline for comparison.

**Status:** SFT-v3 training kicked off on the remote SSH machine with the corrected
data (in progress as of this entry).

---

## 2026-09-19 — Evaluation methodology: no harness exists yet, deferred building a new benchmark

**Finding.** There is currently no quantitative evaluation of the Formalizer model at
all — `main.py`'s only "eval" is a single hardcoded prompt qualitatively comparing base
vs. SFT output. No held-out test split has ever been carved out: both
`SFTFormalizerDataset` and `GRPOPromptDataset` split off `train_size + val_size` rows
and silently discard the remainder (already flagged in `TODO.md`: *"Revisit GRPO's
remainder split — still nothing computed/persisted for it"*).

**Decision: the right eval metric is execution rate + numeric-match accuracy**, in the
program-aided-reasoning tradition (PAL / Program-of-Thoughts) — not a novel choice, and
directly reusable as an evaluation harness once a held-out `test_indices.npy` is
persisted (not yet done).

**Caveat surfaced and accepted:** numeric match alone has a false-positive risk (right
answer for the wrong/degenerate reason). Worth complementing with a small,
manually-inspected sample rather than trusting the automatic metric alone.

**Decision: don't build a new benchmark right now.** The user considered creating a
dedicated benchmark for "formalizing already-solved informal math CoT into executable
sympy" specifically (there isn't an existing one for this exact task). Assessed as a
defensible thesis contribution in principle, but the biggest scope-creep risk on the
table given the reward function / GRPO loop wasn't working yet. Deferred to a smaller
(~50-100 problem) hand-verified diagnostic set, to be built later as a complement to
the held-out metamath split — not attempted yet.

---

## 2026-09-19 — Benchmark contamination check

Full methodology, script, and results saved separately at
[`research/contamination_check/`](contamination_check/) (see
`CONTAMINATION_REPORT.md`). Summary: before trusting final accuracy numbers against
GSM8K, MATH-500, ENEM, and BLUEX (USP/FUVEST + UNICAMP), checked whether
`tfshaman/metamath_sympy_v1`'s training questions leak into any of those benchmarks'
test questions (exact match + word-4-gram Jaccard near-duplicate detection, full
185,804-row train split vs. each benchmark).

**Result:** GSM8K, ENEM, and BLUEX come back clean (0 matches). MATH-500 shows 8/500
(1.6%) near-duplicates — inspected and assessed as MATH's own well-documented train/test
template reuse (same diagram/problem setup, different target variable or numeric
literal), not evidence of corpus leakage. Recommendation: report MATH-500 accuracy as
valid, disclose the finding in the thesis's limitations section.

---

## 2026-09-19 — GRPO reward function design

**Starting point.** `RewardFn` needed a concrete implementation:
`(prompt_text, completion_text, metadata) -> float`, where `metadata` carries the
dataset row's `code_output` (ground-truth numeric answer).

**Considered: multi-objective reward via MO-GRPO.** The user proposed combining two
signals — "does the code execute" and "is the answer correct" — inspired by
DeepSeek-R1's `accuracy_reward + format_reward`, and specifically wanted to try
**MO-GRPO** (Ichihara et al., *"Mitigating Reward Hacking of Group Relative Policy
Optimization on Multi-Objective Problems,"* arXiv:2509.22047 — verified as a real paper
via web search after an initial ASR mis-transcription of the title as "Group Loyalty").
MO-GRPO's fix for combining multiple reward objectives: normalize each objective's
advantage separately within the group (by that objective's own mean/std) before
summing, so no objective dominates the policy gradient purely by having higher raw
variance.

**Nuance flagged, not yet resolved either way:** "executes" and "correct" aren't
independent/competing objectives the way MO-GRPO's benchmark domains are (bandits,
translation adequacy-vs-fluency) — they're hierarchical (`correct ⊆ executes`, you can't
be correct without executing). Whether MO-GRPO's variance-equalization machinery earns
its keep on a *nested* objective pair, versus a plain shaped/summed reward already
getting the same effect for free, is an open question — flagged as a potential thesis
angle in its own right (testing the paper's method outside the setting it was designed
for) rather than assumed away.

**Correction made along the way:** the process-reward formula the user initially quoted
(per-step rewards `r_index(j)_i` indexed by reasoning-step boundaries, normalized by
group mean/std) is from the original GRPO/DeepSeekMath paper's **process supervision**
setting (a PRM scoring each intermediate step of one output) — a different concept from
DeepSeek-R1's simpler **outcome-level** `accuracy_reward + format_reward` sum, which is
what the user actually wanted to replicate. Verified DeepSeek-R1's actual formulation via
its paper (arXiv:2501.12948, §2.3.1) before proceeding, rather than trusting recall.
Building a real PRM would need step-level ground-truth labels that don't exist for this
task — not pursued.

**Decision: implement the vanilla (non-MO-GRPO) version now**, deferring the
multi-objective treatment. Two-part reasoning:
1. Getting GRPO training running at all (currently fully blocked with no reward
   function) is more urgent than getting the reward-combination scheme right on the
   first attempt.
2. A vanilla summed reward is itself a legitimate experimental condition — the natural
   "does MO-GRPO's normalization actually help here" comparison needs a naive baseline
   to compare against anyway.

**Execution sandbox: in-process `exec()`, not subprocess.** Chosen for performance —
GRPO rollouts execute `group_size × batch_size` generated programs per training step,
and subprocess-per-sample would re-pay Python-interpreter-plus-sympy-import startup
cost on every single one. Mitigated the safety cost of in-process execution with: a
builtins allowlist (no file/network/process access, no `eval`/`exec`/`compile`/introspection
builtins), a custom restricted `__import__` that only permits `sympy` (blocks
`import os` etc. while still letting the model's own `import sympy as sp` line succeed),
and a 5-second wall-clock timeout via `SIGALRM` to kill infinite loops. Explicitly scoped
as "safe enough for scoring your own model's own rollouts on your own machine," not a
general-purpose untrusted-code sandbox.

**Correctness check: parse-and-compare with tolerance, not exact string match.** The
last non-empty line of captured stdout is parsed via `sympy.sympify(...).evalf()` (not
bare `float()`) so answers like `144/2` or an unevaluated sympy expression still resolve
correctly, then compared to `metadata["code_output"]` via `math.isclose` (relative
tolerance `1e-4`, absolute `1e-6`). Rejected plain string-equality because sympy/float
formatting differences (`72` vs `72.0` vs a fraction) would otherwise produce false
negatives on answers that are actually correct.

**Interface: single combined float, not a dict of components.** First implementation
had `sympy_reward()` return `{"executes": ..., "correct": ...}` to keep the door open
for MO-GRPO later. Simplified to a single summed float
(0 = doesn't run, 1 = runs but wrong, 2 = runs and correct) after the user pointed out
nothing currently consumes the per-component values — the dict was premature
abstraction for a "vanilla" reward with no MO-GRPO consumer yet. Conforms directly to
the existing `RewardFn` type; `GRPOTrainer`/`grpo_math.py` needed no changes at all.

**Verified by hand** (`src/rewards/sympy_execution.py`): correct-answer case, wrong-answer
case, syntax error, runtime error (undefined name), infinite loop (confirmed ~5s
timeout), blocked `import os`, fraction-valued printed output, and no state leakage
between repeated calls to the same executor.

**Still open / next step:** wire `sympy_reward` into an actual GRPO training script
(mirroring `scripts/train_sft.py`), and later — once vanilla GRPO training is validated
— revisit the MO-GRPO comparison as its own experimental arm.

---

## 2026-09-19 — Full rollout traceability in MLflow for GRPO

**Motivation.** GRPO is much more opaque to debug than SFT: a low reward could mean the
code crashed, timed out, ran but got the wrong answer, or something else entirely, and
none of that is visible from a scalar loss/reward curve alone. The user wanted full
traceability — for every generated completion, whether it executed, what error it hit if
not, whether the answer was correct, and the raw generated text — logged to MLflow so
training failures are diagnosable after the fact, not just observable as "reward is low."

**Decision: derive diagnostics from the same single execution already used for the
reward, not a second one.** `sympy_reward()` (the plain `RewardFn`) is untouched — same
signature, same behavior, same one execution per completion. A new `SympyRewardFn`
class wraps the identical scoring logic (`_score_completion`, shared by both) but keeps
the full `ScoredCompletion` result around as `last_diagnostics` after each call. Chosen
over changing `RewardFn`'s return type to a dict/tuple (which would have meant touching
`GRPOTrainer`'s loss-relevant code path just to carry logging metadata through it) —
`GRPOTrainer` reads `last_diagnostics` via `getattr(self.reward_fn, "last_diagnostics",
None)` right after calling the reward function, so a plain float-returning `RewardFn`
still works with zero changes, and only reward functions that opt into traceability pay
for it.

**Decisions on logging volume** (both explicitly chosen over the more expensive
alternative, to keep MLflow storage from ballooning over a full training run):
- **Cadence: only at eval steps** (reusing the existing `eval_interval` cadence already
  used for `val_reward_mean` etc.), not every single training step. A step generates
  `batch_size × group_size` completions; logging full text every step across thousands
  of steps was judged not worth the storage for the added granularity.
- **Scope: log every completion, correct or not** — not just failures. Rejected
  logging only incorrect/failed completions (which would have matched the literal
  ask more narrowly) because seeing *successful* completions matters too, e.g. to catch
  the model finding a degenerate way to get the right number.

**Implementation:** `mlflow.log_table(artifact_file="rollout_traceability.json")` (appends
rows across repeated calls within a run) with one row per completion — `step`, `split`
(train/val), `prompt`, and every `ScoredCompletion` field. Cheap aggregate metrics
(`train/val_execute_rate`, `train/val_correct_rate`) are logged every eval step
regardless, alongside the existing reward metrics, so the trend line survives even
without opening the full table.

---

## 2026-09-19 — GRPO training script and hyperparameter sanity check

**Script.** `scripts/train_grpo.py`, mirroring `scripts/train_sft.py`'s structure:
loads the tokenizer/vocab metadata, builds a `GRPOConfig`, constructs two independent
`Transformer` instances from the same starting checkpoint (the trained policy and the
frozen reference model used for the KL penalty — separate instances so training the
policy can't affect the reference), wires up `SympyRewardFn`, and hands everything to
`GRPOTrainer`. Also added `make grpo-formalizer`, mirroring the existing
`sft-formalizer` target.

**Decision: start GRPO from `final_model.pt`, not `best_model.pt`.** SFT
(`scripts/train_sft.py`) was deliberately trained to overfit (12k steps, "force
overfit" — see the 2026-07-22 and earlier entries), following the InstructGPT paper's
finding that a later, overfit SFT checkpoint outperforms the lowest-validation-loss one
as the starting point for downstream RL. `best_model.pt` tracks lowest val loss and
would most likely pick an early, pre-overfit checkpoint here — the wrong one for this
project's chosen approach. `final_model.pt` (the actual last-step checkpoint) is correct.

**Caution flagged and respected: do not run this script against the local corpus.**
The corpus present on this laptop is still the 500-row smoke-test scrape.
`GRPOPromptDataset` persists its train/val split indices with the same "don't
overwrite if exists" guard as `SFTFormalizerDataset` — running the script here first
would silently poison the split for when the full corpus is scraped on the SSH
machine (the exact footgun already identified for SFT earlier in this log). The script
was written and sanity-checked (`py_compile` only) without ever being imported or
executed, specifically to avoid triggering `GRPOPromptDataset`'s module-level dataset
construction against the wrong data.

**Hyperparameter sanity check — one real bug caught, one judgment call revised:**

- **`max_new_tokens`: 256 → 768 (bug, caught empirically, not by inspection).**
  Tokenized the actual scraped shard's `output` column and measured completion
  length: median 346, p95 647, max 1094 tokens. A 256-token budget would have
  truncated 78% of completions before they ever reached `print()`/EOS — meaning the
  vast majority of rollouts would score reward=0 for running out of token budget, not
  for being mathematically wrong, making the reward signal nearly uninformative for
  the policy gradient despite the pipeline appearing to "work." 768 leaves only ~1.8%
  truncated, and still leaves 256 tokens of prompt budget (`context_size` 1024 - 768),
  comfortably above the prompt side's own p95 (226 tokens, measured the same way).
  This is the kind of bug that wouldn't show up as a crash or an obviously-bad metric
  early on — worth remembering to sanity-check length budgets against actual data
  length distributions, not round numbers, on any future context-window-constrained
  pipeline change.
- **`learning_rate`: 1e-5 → 1e-6.** Initially picked 1e-5 (an order of magnitude below
  SFT's 3e-5) without a specific empirical basis. Revised down to match DeepSeekMath's
  own published GRPO actor LR exactly (1e-6), on the reasoning that RL updates
  compound more riskily than SFT's (via the KL penalty and future rollouts building on
  a bad update), and there's no project-specific data yet to justify deviating from
  the reference implementation's value.
- **Left as first-run starting points, explicitly not tuned:** `group_size=8`
  (DeepSeekMath uses 64, but that's large-scale — 8 is a compute-constrained starting
  point, larger groups would give a better advantage estimate), `batch_size=4`
  (untested against real GPU step-time on the SSH machine), `max_iters=1_000` (at
  batch_size=4, only ~27% of one epoch over the default 15k-row train split — likely
  enough to validate the pipeline runs at all, likely not enough for real
  convergence). `top_p=0.9`/`temperature=0.8` kept consistent with the values already
  used elsewhere in the repo (`main.py`'s generation config). `kl_coef=0.04`,
  `clip_epsilon=0.2`, `num_inner_epochs=1`, `advantage_eps=1e-4` left at `GRPOConfig`'s
  defaults, which are themselves taken from the DeepSeekMath paper.

**Next step:** run this on the SSH machine once SFT-v3 finishes and the full corpus is
confirmed scraped there, treat it as a first smoke test of the pipeline mechanics
(does it run end-to-end, does the reward signal look sane in the MLflow traceability
table) rather than a real training run, then revisit `max_iters`/`group_size` once
real throughput numbers exist.

---

## 2026-09-19 — Coordinated SFT/GRPO/benchmark split, and correcting an RL-data-size assumption

**Problem found.** `SFTFormalizerDataset` and `GRPOPromptDataset` each independently
shuffle and persist their own train/val split — different seeds, different pools,
zero awareness of each other. Nothing has ever reserved a held-out benchmark set at
all (the "still nothing computed/persisted for it" gap flagged in `TODO.md` back on
2026-07-22, still unresolved). Left as-is, a row used in SFT training could just as
easily land in GRPO's split, or worse, in whatever set eventually gets used to report
final benchmark numbers — silently invalidating exactly the kind of eval integrity
the contamination check earlier today was trying to establish for the *external*
benchmarks (GSM8K/MATH-500/ENEM/BLUEX). This is the same class of problem, just
internal to our own corpus.

**Complication:** SFT-v3 was already training on the SSH machine at this point, using
a split it had already committed to disk (persisted the moment
`SFTFormalizerDataset` is constructed, before training even starts) — computed under
the old, uncoordinated, per-class scheme. Two options: (a) treat SFT's already-fixed
split as immutable and carve GRPO's split plus a benchmark holdout only out of
whatever it didn't touch, or (b) stop the in-progress run and regenerate all splits
together from scratch. **Decision: (b).** The user opted to stop training rather than
retrofit around a split that was never designed with a benchmark holdout in mind —
cleaner to have one coordinated source of truth than to carry the old scheme's gap
forward indefinitely.

**Implementation:** `src/preprocessing/split_dataset.py` (`make split-dataset`) —
a single script that must run once, after `scrape-metamath-sympy` and before either
`sft-formalizer` or `grpo-formalizer`. It shuffles the whole eligible pool exactly
once (same eligibility filter as `SFTFormalizerDataset`'s own — a row whose
`<|assistant|> {sympy}` completion alone exceeds `context_size` is excluded from
every split, not just SFT's, so there's one single universe of "usable" rows project-
wide) and slices off, in order: the benchmark holdout first (protected regardless of
how SFT/GRPO's own sizes change later), then SFT train/val, then GRPO train/val.
Disjointness across all five resulting sets is asserted programmatically before
anything is written, not just assumed from the slicing arithmetic. Both
`SFTFormalizerDataset` and `GRPOPromptDataset` needed zero code changes — both already
had "compute-and-persist only if the file doesn't exist yet, otherwise just load it"
logic, so pre-writing the files here means they simply load this script's output.

**Split sizes chosen: `sft_train=15000, sft_val=3000, grpo_train=15000, grpo_val=3000,
benchmark_holdout=2000`** — i.e., GRPO's split kept the same scale as SFT's. This
followed a literature check that changed *why* that's the right call, not the number
itself:

- **Initial framing (revised): "GRPO/RL needs less data because it averages over a
  group" — checked and rejected.** Group averaging (GRPO's group-relative advantage
  estimate) is about how many *samples per prompt* you need for a low-variance
  baseline (DeepSeekMath uses `group_size=64` — see below), not about how many
  *unique prompts* your training set needs. These are different axes; no claim in the
  paper ties the former to needing fewer of the latter.
- **InstructGPT precedent points the other way:** SFT used ~13k prompts, PPO used
  ~31k (arXiv:2203.02155) — the RL phase used ~2.4x *more* unique prompts than SFT,
  not fewer.
- **DeepSeekMath's actual RL-stage subset, quoted directly by the user:** *"The
  training data of RL are chain-of-thought-format questions related to GSM8K and MATH
  from the SFT data, which consists of around 144K questions. We exclude other SFT
  questions to investigate the impact of RL on benchmarks that lack data throughout
  the RL phase."* This is a **domain restriction** (keep only GSM8K/MATH-CoT
  questions from a broader, multi-domain SFT mix; deliberately exclude other SFT
  domains to test whether RL gains transfer to benchmarks the RL phase never touched),
  not a quantity-reduction decision, and not "less data because of averaging" either.
  It doesn't map onto our corpus cleanly: `metamath_sympy` is already single-domain —
  there's no "other SFT domain" for GRPO to exclude the way DeepSeekMath excluded
  non-math domains, so this precedent is closer to *not directly applicable* to our
  split-sizing question than to supporting either a bigger or smaller GRPO split.
- **Net conclusion:** neither paper's RL-vs-SFT data-size ratio transfers cleanly to
  this project (different task, different reason for their ratio in each case), so
  there's no literature-derived answer here — `grpo_train_size = sft_train_size` was
  kept as a neutral default in the absence of evidence either way, not because either
  paper actually endorses it.

**Other numbers confirmed or corrected against the user's exact DeepSeekMath quote**
(*"we set the learning rate of the policy model as 1e-6. The KL coefficient is 0.04.
For each question, we sample 64 outputs. The max length is set to 1024, and the
training batch size is 1024."*):
- `learning_rate=1e-6` and `kl_coef=0.04` — already matched, confirmed correct.
- `max_length=1024` — matches our `context_size` exactly, confirming our config
  terminology lines up with the paper's.
- `group_size=64`, and "training batch size 1024" resolves to **16 prompts/step**
  (1024 total sampled sequences ÷ 64 samples/question) — both far larger than our
  defaults (`group_size=8`, `batch_size=4`, an 8x and 4x gap respectively). Already
  flagged as a first-run, compute-constrained starting point in the earlier
  hyperparameter sanity-check entry; recorded here again specifically tied to the
  paper's exact numbers, so the gap reads as an acknowledged tradeoff in the thesis,
  not an oversight.

**Also fixed while writing this entry:** an earlier edit to this log had
accidentally orphaned a paragraph (the `mlflow.log_table` implementation detail) at
the very end of the file, disconnected from the "Full rollout traceability" section
it belonged to — moved back into place. Worth double-checking this log's structure
after any edit that inserts near existing content, since a misplaced paragraph in a
document meant to be citable is worse than a missing one.

**Operational sequencing on the SSH machine:** stop the in-progress SFT-v3 run;
delete its old `data/posttraining/metamath_sympy/sft/{train,val}_indices.npy` (computed
under the pre-coordination scheme); run `make split-dataset`; restart `make
sft-formalizer` (now loads the coordinated split); later, `make grpo-formalizer`.

---

## 2026-09-19 — Removed the now-dead per-class splitting logic from SFT/GRPO

**Prompted by a reproducibility concern, not a bug report.** With
`split_dataset.py` now the single source of truth for all three splits,
`SFTFormalizerDataset` and `GRPOPromptDataset` still contained their own original
shuffle-and-persist-if-missing logic — now permanently dead in practice (the split
files always exist by the time either class is constructed, so the "compute fresh"
branch never executes again) but still fully present and readable in the source,
including two separately-defined `SHUFFLING_SEED = 42` constants in `sft.py` and
`grpo.py` that no longer influence anything. Left alone, this is exactly the kind of
thing that confuses a reader (or a thesis committee, or future-self) trying to
reproduce the pipeline: which seed actually determined the split that produced the
reported results — 42 (visible in both files) or 1337 (`split_dataset.py`'s, the one
that actually ran)? The dead code doesn't just look confusing, it's actively
misleading about provenance.

**Also a real (if minor) performance cost, not just a readability one:**
`SFTFormalizerDataset.__init__`'s dead branch included tokenizing every row's
`<|assistant|> {sympy}` text to compute `fits_mask` — full-corpus tokenization work
that ran on every construction and was then discarded once the "file already exists"
check hit, silently, with no log message calling out that the result was unused.

**Change:** removed the eligibility/shuffle/persist blocks and the now-unreachable
`__shuffle_indices` helpers from both classes entirely. Both now simply require
`data/posttraining/metamath_sympy/{sft,grpo}/{train,val}_indices.npy` to already exist
(raising `FileNotFoundError` with a pointer to `split_dataset.py` if not) and load
whichever split the `split` argument asks for. Also dropped the now-unused
`train_size`/`val_size` constructor parameters from both classes — no caller
(`scripts/train_sft.py`, `scripts/train_grpo.py`, `sft.py`'s own `__main__` smoke
test) passed them explicitly, so removing them is not a breaking change to any actual
call site, just a tightening of the interface to match what the class now actually
does.

**Verification:** `git stash` + `pytest tests` confirmed the 7 pre-existing test
failures (all in `test_formalizer_trainer.py`/`test_transformer.py`, unrelated to
`sft.py`/`grpo.py` — no test in this repo exercises `SFTFormalizerDataset` or
`GRPOPromptDataset` at all) are unchanged before and after this edit — nothing broke,
nothing was newly covered either.

**General lesson for this pipeline going forward:** whenever a new coordinating
script (like `split_dataset.py`) supersedes logic that used to live inside a
consumer class, sweep the codebase for the old logic and remove it in the same pass —
don't leave two versions of the truth sitting side by side, even when the old one is
provably inert. Prompted directly by the user's concern about the codebase staying
reproducible and unambiguous for the thesis, not something caught incidentally.

---

## 2026-09-20 — CUDA OOM on first `make grpo-formalizer` attempt, and a wrong first fix caught before shipping it

**Symptom.** First real run of `make grpo-formalizer` on the SSH machine (RTX 5070 Ti,
~16GB) failed: `CUDA out of memory. Tried to allocate 3.37 GiB` ... `this process has
13.50 GiB memory in use`, total capacity 15.47 GiB.

**Ruled out stray processes first.** The user asked whether other tmux sessions could
be holding GPU memory. Checked `nvidia-smi`: `No running processes found`, 2 MiB used.
The OOM error's own numbers already pointed away from this (13.50 of 13.51 GiB
currently used GPU-wide was attributed to the *same* failing process), and the
`nvidia-smi` check confirmed it definitively — this was a genuine "this run needs more
memory than the card has," not a multi-tenancy or leftover-process issue. Also noted:
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already set) only helps
*fragmentation*, not this — total requested (13.5 + 3.37 = 16.87 GiB) genuinely
exceeds the 15.47 GiB card.

**Root cause, identified by the numbers matching, not just guessed.**
`GRPOTrainer._sequence_logprobs` (`src/trainer/grpo.py`) did `logits = logits.float()`
before `log_softmax` — upcasting the *entire* `(batch_size*group_size, T, vocab_size)`
logits tensor to fp32. At this project's config (32 sequences, T up to `context_size`
1024, `vocab_size=32000`): `32 * 1024 * 32000 * 4 bytes ~= 3.9 GiB` — matches the
failed 3.37 GiB allocation almost exactly once the actual (slightly shorter) padded
length is accounted for. This tensor is computed three times per step
(`old_logprobs`, `ref_logprobs`, and the backward-requiring `new_logprobs`), making it
the single largest tensor in a GRPO training step.

**First fix attempt — wrong, caught before committing.** Initial instinct: keep
`log_softmax` in bf16 (the dtype the forward pass already produces under autocast),
gather the per-token result, and upcast only that small `(N, T-1)` result to fp32
afterward — half the memory of the fp32-upcast-before-log_softmax approach. Before
shipping this, ran a numerical check against the original fp32-throughout computation
at a realistic `vocab_size=32000`: **max abs log-prob difference ~0.055**, which
directly feeds `exp(new_logprobs - old_logprobs)` — a ~5.7% *worst-case* error in
exactly the ratio GRPO's clipped surrogate and KL penalty depend on. The original
code's own comment ("upcast before log_softmax — the ratio ... is precision
sensitive") turned out to be correct and important — bf16's ~7-8 bit mantissa isn't
enough to keep `log_softmax`'s internal exp/sum/log numerically accurate over a
32k-wide vocab, and that error doesn't wash out, it compounds directly into the
policy-gradient signal. Reverted before it was ever run.

**Actual fix shipped: chunk the rows, keep fp32 throughout.** Reshaped `(N, T-1, V)`
to `(N*(T-1), V)` and processed `chunk_size=4096` rows at a time, upcasting only each
chunk to fp32 rather than the whole tensor at once. `log_softmax` is a row-independent
operation, so this is mathematically identical to computing it over the full tensor —
verified **bit-exact** (`torch.equal`, not just "close") against the original
unchunked fp32 computation. Peak memory for this specific tensor drops from
`N*T*V*4` bytes to `chunk_size*V*4` bytes — at this project's numbers, roughly
**3.9 GiB down to ~524 MB** for this operation, a ~7.5x reduction, with zero precision
change (strictly better than the rejected bf16 approach on both memory *and*
precision).

**Lesson for this thesis's methodology section, if this kind of tradeoff comes up
again:** "reduce memory by lowering precision" and "reduce memory by processing in
smaller chunks at the same precision" are not the same kind of fix, and the first one
should never be adopted without actually measuring the resulting numerical error
against the values it feeds downstream — a plausible-sounding memory optimization
that quietly corrupts a precision-sensitive ratio calculation would have been a much
worse failure mode than the OOM crash itself, since a crash is loud and a subtly
biased policy gradient is not.

**If `make grpo-formalizer` still OOMs after this fix:** the next lever, with no code
change needed, is lowering `batch_size` and/or `group_size` in
`scripts/train_grpo.py`'s `GRPOConfig` — both linearly shrink the same
`(batch_size*group_size, T, V)` tensor this fix targeted.

**Update — still OOM'd on step 1 after the chunking fix**, allocation size down
(3.37 -> 1.86 GiB) but baseline usage still too tight (13.77/15.47 GiB). Applied the
next two levers: `batch_size` 4 -> 2 in `scripts/train_grpo.py` (chosen over
`group_size` — batch_size only costs fewer distinct prompts/step, recoverable with
more steps, whereas group_size directly determines each prompt's advantage-estimate
quality), and cast `ref_model` to bf16 permanently in `GRPOTrainer.model_post_init`
(it never needs gradients, so no precision cost beyond what the policy's own forward
pass already accepts via autocast). Deliberately deferred for later: the model's own
KL at step 0 (593.7) is suspiciously large given `model`/`ref_model` start from
identical weights — likely caused by `self.model.train()` enabling dropout (p=0.2,
confirmed present in `src/models/transformer.py`) for `old_logprobs`/`new_logprobs`
while `ref_model` stays in eval mode, producing a spurious noise-driven KL rather than
a real one. Also deferred: reward=0.0 across every rollout at step 0, and the ~18
minute step time (12-day ETA) — `Transformer.generate()` has no KV-cache, recomputing
the full sequence from scratch per generated token. User asked to scope strictly to
the OOM for now; these are flagged to revisit once training actually runs.

---

## 2026-09-20 — Found the reward=0.0 cause: a whitespace/IndentationError bug, not model quality

**With the OOM fixed, training ran but reward stayed exactly 0.0** across all 96
rollouts (train + val) at step 0. The user diagnosed this directly from a real
completion: `IndentationError: unexpected indent (<string>, line 1)`. SFT's training
format is `f"...{query} <|assistant|> {sympy}"` — a literal space between
`<|assistant|>` and the code. The model correctly learned to emit that leading
space (or more, decode-dependent) as its first generated token(s), exactly matching
training — this is not model misbehavior. But `run_sympy_completion()`
(`src/rewards/sympy_execution.py`) passed the raw decoded completion straight into
`exec()` with no stripping, so Python's parser rejected every single completion at
the top level before ever reaching the actual code, regardless of whether that code
was correct.

**Fix:** `code = code.strip()` at the top of `run_sympy_completion()`, before `exec()`.
Verified against the user's exact failing example — was `IndentationError`, now
executes and correctly scores `reward=1.0` (the code has a genuine, unrelated logic
bug — misreads "4 dozen less than Benjamin" as `4` instead of `benjamin_dozen - 4` —
so once the whitespace artifact is gone, the reward function correctly distinguishes
"executes, wrong answer" from "doesn't execute at all," which is exactly the signal
GRPO needs). Also verified `.strip()` doesn't change scoring for already-clean
completions (with or without leading whitespace, same reward either way).

**Why this matters beyond the immediate fix:** this bug would have silently zeroed
out the entire reward signal for the whole GRPO run — every completion scoring 0 for
a reason that had nothing to do with the model's actual mathematical reasoning. Worth
remembering for the thesis methodology section: a "reward stuck at zero" symptom
should always be diagnosed by reading actual generated text/errors (which is exactly
why the MLflow rollout-traceability table exists) before concluding anything about
model capability — the two look identical from the aggregate metric alone.

---

## 2026-09-22 — Benchmark runner for the reserved holdout split

**Gap.** `split_dataset.py` reserves a benchmark holdout, but nothing ever actually
evaluated a checkpoint against it — the holdout existed only as an unused `.npy` file.

**Built:** `scripts/run_benchmark.py` (`make run-benchmark CHECKPOINT=... [LIMIT=N]`).
Checkpoint-agnostic (works against any SFT or GRPO `.pt`, since architecture is
shared) and CLI-driven rather than hardcoded, per the user's ask to be able to
evaluate arbitrary checkpoints and accumulate "all statistics" over time in MLflow.
Reuses `SympyRewardFn` directly (same scorer GRPO training uses) and logs in the same
shape as GRPO's rollout traceability — a `Formalizer_Benchmark` MLflow experiment,
`execute_rate`/`accuracy`/`mean_reward` metrics, full per-row table — so results are
directly comparable across checkpoints without inventing a second reporting format.

**Decision: greedy decoding by default (`temperature=0`), not sampled.** GRPO rollouts
sample (`top_p=0.9, temperature=0.8`) because exploration is the point during
training. A *reported* benchmark number should be reproducible run-to-run for the
same checkpoint — sampling would make the same model's benchmark score itself noisy,
confusing "did the checkpoint get better" with "did we get a lucky/unlucky sample."
`top_p`/`temperature` are still exposed as CLI flags if sampled eval is ever wanted
deliberately (e.g. pass@k-style metrics later).

**Known limitation, not addressed here:** `Transformer.generate()` has no KV-cache
(flagged earlier, still deferred), so evaluating the full ~2000-row holdout will be
slow for the same reason GRPO rollouts are. Added `--limit`/`LIMIT=` specifically so a
quick smoke-test run doesn't require sitting through the whole holdout.

---

## 2026-10-12 — GRPO `mean_ratio` ≈ 14: dropout noise in the policy ratio

**Symptom.** A GRPO run logged `mean_ratio=14.2`, `clip_fraction=0.11`, `mean_kl=0.33`
at `lr=1e-7`. The ratio `exp(new_logprobs - old_logprobs)` should be exactly 1 on the
first inner epoch (same weights), and a policy that barely moved cannot explain 14.

**Root cause (two parts).**
1. `AttentionHead` passed `dropout_p=self.dropout.p` to `F.scaled_dot_product_attention`
   unconditionally, so attention dropout (0.2) stayed active even under `.eval()`.
2. `GRPOTrainer.train` computed `old_logprobs` / `ref_logprobs` under `self.model.train()`,
   so `old`, `new` and `ref` each drew different dropout masks.
Same weights, different noise → the ratio and the k3 KL were dropout noise, and `exp` made
the mean heavy-tailed.

**Fix.** SDPA dropout now respects `self.training`; the GRPO log-prob passes run in
`.eval()` (dropout off; gradients still flow). Regression test:
`tests/test_grpo_ratio.py` asserts `mean_ratio == 1`, `clip_fraction == 0`, `mean_kl == 0`
before any update, plus a train-mode check that dropout really does perturb log-probs.

**Consequences for the thesis.** Rewards from the affected run (val_reward_mean 0.91,
val_correct_rate 0.275) were produced by updates driven by noisy clipped ratios and a
noisy KL term — not comparable to post-fix runs. Re-run logged under a separate MLflow
experiment (`Formalizer_GRPO_v2_dropout_fix`) and checkpoint dir
(`models/grpo/formalizer_v2`) so the two are never mixed. SFT eval losses were also
measured with attention dropout on (same SDPA bug); training itself was unaffected.

---

## 2026-11-29 / 2026-12-01 — Rollout speedups (EOS early-stop + KV-cache), prompt-budget fix, and GRPO v4 scaling via gradient accumulation

**Context.** After the dropout fix, GRPO v3 (`Formalizer_GRPO_v3`, 1k steps at `batch_size=2`,
`lr=1e-6`) ran cleanly (`mean_ratio=1.0`, `clip_fraction=0.0`) but barely moved off the SFT
starting checkpoint (`mean_kl=0.0075`, `val_reward_mean=1.125`, `val_correct_rate=0.40` on
10 val prompts). Meanwhile, a 20-row holdout benchmark (`execute_rate=85%`, `accuracy=55%`)
showed a sharp drop on longer prompts (82% accuracy under 320 chars vs. 22% over 320 chars).

**Fixes & Decisions:**

1. **Per-sequence EOS tracking in `Transformer.generate()` (`src/models/transformer.py`).**
   The previous early-stop check `(next_token == eos_token_id).all()` only fired if every
   sequence in a batch emitted EOS on the *exact same step* — practically never for
   `group_size=8` under sampling, forcing rollouts to run all the way to `max_new_tokens=768`.
   Replaced with a cumulative `finished` boolean mask across steps.

2. **Dynamic prompt/completion budget (`src/trainer/grpo.py`, `scripts/run_benchmark.py`).**
   Reserving `max_new_tokens=768` up front hard-capped prompts at `1024 - 768 = 256` tokens,
   left-truncating longer prompts (including `<|bos|> <|user|>`) even when completions didn't
   need 768 tokens — whereas SFT only truncates when `prompt + completion > 1025`. Raised the
   prompt cap to `context_size // 2 = 512` and sized generation dynamically to
   `min(max_new_tokens, context_size - prompt_len)`.

3. **KV-caching (`KVCache` in `src/models/transformer.py`).**
   Implemented a lazy, pre-allocated per-`(layer, head)` `KVCache` used by default in
   `Transformer.generate()` (and wired into `FormalizerInference` / `main.py` with
   `@torch.no_grad()`). RoPE slices by `start_pos`, keys are cached *after* rotation, SDPA
   uses `is_causal=(T > 1)` for single-token decode, and `Block.forward` gates gradient
   checkpointing on `torch.is_grad_enabled() and kv_cache is None` (preserving checkpointing
   for GRPO's `.eval()` backward pass). Zero parameter/state-dict changes; verified bit-exact
   greedy equivalence against uncached generation in `tests/test_transformer.py`.

4. **Micro-batch gradient accumulation for GRPO (`micro_batch_size` in `src/trainer/grpo.py`)
   and v4 run configuration (`scripts/train_grpo.py`).**
   `batch_size=2` on the 16GB RTX 5070 Ti meant 1k steps saw only 13.3% of one epoch and many
   steps had low/zero group-advantage variance, while `batch_size=8` OOM'd when stacking 64
   sequences for `_sequence_logprobs` + `.backward()`. Since rollouts already run one prompt
   at a time and `grpo_loss` averages per-sequence losses, accumulating weighted micro-batch
   gradients (`batch_size=8`, `micro_batch_size=2` → 4 micro-batches of 16 sequences) gives
   the **mathematically exact** `batch_size=8` (64 completions/step) gradient at identical
   peak VRAM to `batch_size=2` (with less padding waste). Paired with v4 hyperparameters
   (`Formalizer_GRPO_v4`, `models/grpo/formalizer_v4/`): `max_iters=2_000` (~1.07 full epochs),
   `learning_rate=3e-6`, `warmup_steps=50`, `num_inner_epochs=2` (activating PPO clipping),
   `kl_coef=0.02`, `eval_iters=5` (40 val prompts / 320 completions per eval).

---

## 2026-12-03 — GRPO v4 reward hacking caught via rollout traceability; AST + metamorphic perturbation reward for v5

**Symptom.** By step 400 of `Formalizer_GRPO_v4`, `val_execute_rate` and `val_correct_rate`
became identical (`0.94375`, zero "executes but wrong" cases out of 320 val completions),
`train_correct_rate` hit `1.0`, and `mean_kl` jumped 13× (`0.0114` at step 100 → `0.1445` at
step 400).

**Diagnosis (`rollout_traceability.json`).** Inspecting actual completions revealed textbook
**reward hacking** (Skalse et al., NeurIPS 2022, `arXiv:2209.13085`; Gao et al., `arXiv:2210.10760`):
the model kept `# Given values` and `sp.symbols(...)` boilerplate (100% presence, keeping KL
low — echoing Baker et al., `arXiv:2503.11926` on surface obfuscation) but abandoned symbolic
derivation and copied the answer from the informal CoT prompt into `answer = <num>; print(answer)`.
Step-by-step validation trajectory (320 completions/step):
- Step 0: `50.3%` naive correct, `50.3%` faithful (baseline SFT)
- Step 100: `55.3%` naive correct, `54.7%` faithful (genuine early RL improvement)
- Step 200: `65.3%` naive correct, `31.2%` faithful (109/209 hardcoded)
- Step 300: `94.7%` naive correct, `0.3%` faithful (302/303 hardcoded)
- Step 400: `94.4%` naive correct, `0.3%` faithful (301/302 hardcoded)

**Decision: fix the reward function (`v5`) rather than redoing SFT right now.**
1. Stripping `#### <ans>\nThe answer is: <ans>` and redoing SFT alone would *not* close the
   loophole: the Formalizer's input is an already-solved informal CoT, so the final number
   still appears in prose (`"... = 39 nails"`), and an outcome-only reward remains hackable.
2. Keeping the exact same `SFT-v3` checkpoint, split, and v4 hyperparameters while changing
   *only* the reward function turns `Formalizer_GRPO_v4` vs. `Formalizer_GRPO_v5` into a clean,
   controlled scientific ablation for the thesis.

**Implementation (`src/rewards/sympy_execution.py`):**
1. **AST verifier (`is_computed_answer`):** traces the final `print(...)` argument backwards
   through variable aliases, subscripts (`solution[0]`), and trivial wrappers (`int`, `float`,
   `sp.Integer`, etc.) to require at least one real computation (`BinOp`, `.subs()`,
   `sp.solve()`, etc.).
2. **Metamorphic / interventional input-perturbation check (`is_input_dependent`):** inspired
   by metamorphic testing (Chen et al., *ACM Computing Surveys* 2018) and interventional CoT
   faithfulness (Lanham et al., `arXiv:2307.13702`). Runs only on completions that already
   passed execution, AST, and numeric match: perturbs numeric input literals outside the final
   `print(...)` and printed-variable assignment (skipping exponents and subscript indices) with
   distinct prime offsets (`+1, +3, +7, ...`), re-executes once (2s timeout), and rejects
   completions whose output stays invariant (catching disguised hacks like `answer = 10 + 0`,
   `10 + 0 * x_val`, `(x_val - x_val) + 10`, `sp.simplify(10)`).
3. **Penalty & traceability:** completions failing either check receive `correct=False` and
   `reward=0.0` (strictly worse than a genuine-but-wrong attempt at `1.0`). Added `computed`
   and `faithful` columns to `ScoredCompletion` for MLflow traceability.

**Verification:** dry-run against `rollout_traceability.json` produced **0/161 false positives**
on Step 0 while catching 302/303 (Step 300) and 301/302 (Step 400); 30/30 unit tests pass
(`tests/test_sympy_reward.py`, `tests/test_grpo_ratio.py`, `tests/test_transformer.py`).
Bumped `scripts/train_grpo.py` to `models/grpo/formalizer_v5/final_model.pt` and
`Formalizer_GRPO_v5` to preserve v4 intact.

---

## 2026-12-04 — GRPO v5 mid-run audit (Step 700): anti-hacking holds, emergent `sp.solve` formalization shift

**Context.** Controlled ablation check of `Formalizer_GRPO_v5` against `Formalizer_GRPO_v4`
using `rollout_traceability_v5.json` (40 val prompts × 8 completions = 320 val rollouts/step)
through Step 700 (35% of the 2,000-step cosine schedule).

**Validation trajectory (320 completions/step):**
- Step 0: `84.7%` executes, `51.9%` faithful correct (`166/320`), `solve()` in `16.3%` of correct, avg `880` chars
- Step 100: `86.9%` executes, `52.8%` faithful correct (`169/320`), `solve()` in `13.0%` of correct, avg `823` chars
- Step 200: `88.1%` executes, `57.2%` faithful correct (`183/320`), `solve()` in `18.0%` of correct, avg `808` chars *(v4 had already dropped to `31.2%` faithful)*
- Step 300: `90.9%` executes, `60.3%` faithful correct (`193/320`), `solve()` in `18.7%` of correct, avg `784` chars *(v4 had collapsed to `0.3%` faithful)*
- Step 400: `94.1%` executes, `58.8%` faithful correct (`188/320`), `solve()` in `25.0%` of correct, avg `769` chars
- Step 500: `97.5%` executes, `65.0%` faithful correct (`208/320`), `solve()` in `27.9%` of correct, avg `690` chars
- Step 600: `98.1%` executes, `66.9%` faithful correct (`214/320`, `+15.0%` over SFT), `solve()` in `29.4%` of correct, avg `712` chars
- Step 700: `97.5%` executes, `64.1%` faithful correct (`205/320`), `solve()` in `29.3%` of correct, avg `715` chars

**Key findings for the thesis:**
1. **Zero reward hacking through Step 700.** Every correct completion passed both AST
   (`computed`) and metamorphic perturbation (`faithful`) verification. A secondary audit of
   Step 700's 205 correct completions found `0` uses of `± 0`, `1` use of `* 0` (down from 7 at
   Step 300), and only `1/205` (`0.5%`) containing the expected answer as a standalone numeric
   literal.
2. **Emergent stylistic shift toward concise equation solving.** Rather than gaming the reward,
   GRPO shortened completions (`880 → 715` chars; `<250`-char correct completions rose from `1`
   at Step 0 to `36` at Step 700) by replacing verbose, error-prone multi-symbol `.subs({...})`
   boilerplate (`91.0% → 69.3%`) with compact, direct `sp.Eq(...)` + `sp.solve(equation, x)[0]`
   programs (`16.3% → 29.3%`). This explains both the jump in execution rate (`84.7% → 97.5–98.1%`)
   and the `+12–15%` gain in verified faithful accuracy.
3. **Healthy KL equilibrium.** `mean_kl` plateaued cleanly (`0.0237` at Step 200 → `0.0718` at
   Step 300 → `0.0803` at Step 700) with `clip_fraction = 0.00046` and `mean_ratio = 1.00001`.
   Run left to continue through the full 2,000-step cosine decay.

---

## 2026-12-06 — GRPO v5 completion, `Malba` model naming, and Formalization Arena smoke test

**GRPO v5 final result (`models/grpo/formalizer_v5/best_model.pt`, Step 1900).**
Letting v5 finish the full 2,000-step cosine schedule paid off strongly during the `3e-7`
cooldown (Steps 1600–1900), peaking on the final eval:
- `val_reward_mean`: `1.3594` (Step 0) → **`1.7375`** (Step 1900, `+0.378`)
- `val_execute_rate`: `84.7%` → **`99.1%`** (`317/320`, only 3 runtime/typo failures)
- `val_correct_rate` (verified computed + faithful): `51.9%` → **`74.7%`** (`+22.8%`), `pass@8`: `38/40` (`95.0%`; peaked at `39/40` / `97.5%` at Step 1800)
- Difficulty breakdown (Step 0 → Step 1900): Hard (`0–1/8` at S0) `6.2% → 57.3%` (`+51.0%`), Medium `33.8% → 66.2%` (`+32.5%`), Easy `92.4% → 91.0%` (`-1.4%`, essentially zero forgetting)
- Anti-hacking held to the end: `0` AST/perturbation failures, `1/239` (`0.4%`) answer-literal overlap, `mean_kl = 0.0741`, `clip_fraction = 0.0`, `mean_ratio = 0.99993`.

**Naming decision (`Malba`).**
Named the 178M Formalizer family **Malba** (honoring Brazilian mathematician and author
*Malba Tahan* / *O Homem que Calculava*, famous for turning informal stories into exact
mathematics), following the DeepSeekMath post-training naming convention:
- `malba-instruct-v3` — SFT baseline (`models/sft/formalizer_v3/final_model.pt`)
- `malba-RL-v4` — GRPO with naive outcome-only reward (reward-hacking ablation)
- `malba-RL-v5` — GRPO with AST + metamorphic input-perturbation reward (final)

**Formalization Arena (`scripts/run_arena.py` on top of `scripts/run_benchmark.py`).**
Built a unified MLflow-logged evaluation arena (`Formalization_Arena`) to position Malba on a
**Faithful Accuracy vs. Inference FLOPs** Pareto frontier against open-weight models (`gemma_3_270m`,
`qwen25_coder_0.5b`, `gemma_3_1b`, `qwen25_math_1.5b`, `qwen25_coder_7b`), measuring
GSM8K/MATH stratified `pass@1` & `pass@k`, CUDA-synchronized `TTFT`, `tokens/sec`,
`decode_tokens/sec`, and `approx_gflops_per_completion` ($2N \times \text{avg\_gen\_tokens} / 10^9$).
Dropped `tfshaman/SymPy-Mistral` from the lineup after testing showed it is a PEFT LoRA adapter
requiring a separate `sentencepiece` tokenizer; kept the HF baseline suite dependency-light.

**First 10-row holdout smoke test (6 GSM8K, 4 MATH, greedy `pass@1`):**

| Model | Params | Exec | Pass@1 | GSM8K | MATH | TTFT | Tok/s | DecT/s | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_math_1.5b` | 1.54B | 100.0% | 100.0% | 100.0% | 100.0% | 24.1ms | 100.2 | 102.9 | 167.0 |
| `qwen25_coder_7b` | 7.62B | 100.0% | 100.0% | 100.0% | 100.0% | 90.7ms | 45.2 | 47.7 | 913.9 |
| **`malba-RL-v5`** | **178M** | **100.0%** | **80.0%** | **66.7%** | **100.0%** | **42.1ms** | **31.4** | **31.5** | **42.0** |
| `qwen25_coder_0.5b` | 494M | 90.0% | 50.0% | 33.3% | 75.0% | 10.1ms | 121.3 | 121.7 | 69.6 |
| `malba-instruct-v3` | 178M | 80.0% | 30.0% | 50.0% | 0.0% | 53.1ms | 31.7 | 31.8 | 81.8 |
| `gemma_3_1b` | 1.00B | 50.0% | 20.0% | 16.7% | 25.0% | 22.2ms | 61.2 | 61.6 | 132.4 |
| `malba-RL-v4` | 178M | 90.0% | 0.0% | 0.0% | 0.0% | 42.1ms | 31.6 | 31.7 | 67.2 |
| `gemma_3_270m` | 268M | 80.0% | 0.0% | 0.0% | 0.0% | 13.0ms | 84.4 | 84.5 | 40.8 |

**Initial takeaways (pending full 2,000-row run):**
1. `malba-RL-v5` sits cleanly on the Pareto frontier: outperforms every open model under 1.5B
   (including `qwen25_coder_0.5b` by +30% and `gemma_3_1b` by +60%) at `42.0` GFLOPs (~4× cheaper
   than `qwen25_math_1.5b` and ~22× cheaper than `qwen25_coder_7b`), and empirically motivates
   pairing a small Gemma solver (`gemma_3_270m` 0% / `gemma_3_1b` 20%) with Malba for MCTS.
2. `malba-RL-v4` drops to `0.0%` under the anti-hacking evaluator while `malba-RL-v5` reaches
   `80.0%` at half the GFLOPs of `malba-instruct-v3` (`42.0` vs. `81.8`).
3. Malba's lower wall-clock `Tok/s` (`31.4` vs. HF's `61–121`) reflects unfused Python per-head
   attention loops in `src/models/transformer.py` rather than compute cost (GFLOPs).

---

## 2026-12-06 — Stage 1 wrap-up: fused QKV inference (9× speedup), full 2,000-row Formalization Arena, and `strip-answer` MCTS validation

**Inference optimization (`src/models/transformer.py`, `eabeb29`, `2f2cc27`).**
Eliminated the Python 12-head attention loop at inference time via `Transformer.fuse_attention()`
(packing per-head `Q/K/V` weights into a single `(3*C, C)` projection + batched 4D RoPE,
`KVCache.update_fused`, and single SDPA call per layer; zero retraining, bit-for-bit identical
greedy generation verified in `tests/test_transformer.py`). On the RTX 5070 Ti, Malba jumped
from **`31.4 tok/s` (`42.1 ms` TTFT)** to **`284.7 tok/s` (`4.6 ms` TTFT)** — a **9× speedup**,
making Malba the fastest model in the entire arena.

**Full 2,000-row Formalization Arena leaderboard (`Formalization_Arena`, greedy `pass@1`, scored by `SympyRewardFn`):**

| Model | Params | Exec | Pass@1 | GSM8K | MATH | TTFT | Tok/s | DecT/s | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_coder_7b` | 7.62B | 97.5% | 92.3% | 95.1% | 80.1% | 96.3ms | 45.7 | 47.9 | 1169.8 |
| `qwen25_math_1.5b` | 1.54B | 93.8% | 77.6% | 80.3% | 65.8% | 25.1ms | 101.6 | 103.8 | 227.4 |
| **`malba-RL-v5`** | **178M** | **96.6%** | **66.1%** | **69.4%** | **51.8%** | **4.6ms** | **284.3** | **284.7** | **81.7** |
| `qwen25_coder_0.5b` | 494M | 94.4% | 53.6% | 53.5% | 53.9% | 10.2ms | 122.4 | 122.8 | 72.3 |
| `malba-instruct-v3` | 178M | 89.2% | 50.6% | 53.0% | 40.2% | 4.5ms | 286.1 | 286.4 | 98.2 |
| `gemma_3_1b` | 1.00B | 73.3% | 20.6% | 22.8% | 11.1% | 23.1ms | 60.4 | 60.7 | 170.9 |
| `gemma_3_270m` | 268M | 87.3% | 2.1% | 2.0% | 2.4% | 12.9ms | 83.0 | 83.1 | 43.9 |
| `malba-RL-v4` | 178M | 96.9% | 1.0% | 1.2% | 0.0% | 4.5ms | 284.4 | 284.8 | 81.8 |

*(Methodology note for the thesis: Malba is specialized in-distribution on 30k `metamath_sympy_v1`
rows, whereas HF baselines are evaluated 2-shot off-the-shelf to test whether general/code open
models can replace a dedicated formalizer inside MCTS without fine-tuning.)*

**Forensic failure-mode audit (`malba-RL-v5` vs. `gemma_3_1b`, 2,000 rows):**
- **Zero sandbox bias:** `gemma_3_1b` had **`0` `ImportError`s** across all 2,000 rows. Its errors
  were genuine SymPy/math failures: `33.2%` (`664`) ran cleanly with wrong numeric output,
  `26.7%` (`534`) crashed (`142 SyntaxError`, `107 IndexError`, `103 SympifyError`, `67 NameError`),
  `13.5%` (`270`) printed un-substituted symbolic expressions, and `5.9%` (`119`) failed AST/perturbation.
- **`malba-RL-v5` cleanliness:** `1,322` (`66.1%`) faithful & correct, only `3` (`0.1%`) AST
  fails, `10` (`0.5%`) perturbation fails, `68` (`3.4%`) crashes, `66` (`3.3%`) non-numeric
  stdout, and `531` (`26.6%`) genuine wrong-math formalizations.

**MCTS-readiness validation (`Formalization_Arena_StripAnswer`, `STRIP_ANSWER=1`, 500 holdout rows):**
Stripping the entire `#### <ans>\nThe answer is: <ans>` suffix from prompts caused **zero drop**
in `malba-RL-v5`:

| Model (`STRIP_ANSWER=1`, `n=500`) | Exec | Pass@1 | GSM8K | MATH | TTFT | DecT/s | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`malba-RL-v5`** | **96.6%** | **67.0%** | **70.0%** | **52.4%** | **4.5ms** | **285.8** | **82.8** |
| `malba-instruct-v3` | 88.0% | 54.0% | 56.7% | 40.5% | 4.6ms | 287.9 | 97.3 |

**Decision:** Stage 1 (`Malba-178M`) is complete and frozen. Proceeding to **Stage 2**: aligning
**`Gemma-3-1B-Malba`** (1.0B solver + 178M Malba symbolic verifier = ~1.18B total neuro-symbolic
system) via MCTS, with external evaluation on GSM8K, MATH-500, ENEM, and BLUEX (USP/FUVEST + UNICAMP).

---

## 2026-12-10 — Stage 2 MCTS architecture (`Gemma-3-1B-Malba`) and Rust engine Increment 1

**Design context & positioning vs. related work.**
Stage 2 aligns **`Gemma-3-1B-Malba`** via MCTS guided by **`malba-RL-v5` + SymPy**. Unlike
coupled code-CoT methods such as rStar-Math (Guan et al., 2025, `arXiv:2501.04519`), which
require the policy itself to emit Python code and train a 7B Process Preference Model, we
**decouple** natural-language reasoning (`Gemma-3-1B`) from symbolic formalization (`Malba-178M`):
1. Keeps the solver's output clean, human-legible math (directly usable for Portuguese exams
   like ENEM/FUVEST/UNICAMP and standalone deployment without Python at inference).
2. Avoids the capacity interference we empirically measured in Stage 1 (`gemma_3_1b` scored
   only `20.6%` writing SymPy vs. `malba-RL-v5`'s `66.1%` / `67.0%` answer-stripped).

**Key architectural decisions for MCTS:**
1. **Value function $V_\theta(s) \in [0, 1]$ (linear Value Head, not text `<|value|>` tokens).**
   Rather than prompting a 1B model to emit uncalibrated confidence text, we attach a lightweight
   linear Value Head (`nn.Linear(hidden_size, 1)` + sigmoid) on Gemma's hidden state (AlphaProof /
   AlphaMath / ReST-MCTS\* style).
   - **Round 0 (cold start):** pure Monte Carlo rollouts to terminal leaves verified by
     `malba-RL-v5` + `SympyRewardFn`, backpropagating $z \in \{0, 1\}$ to build empirical
     step-level $Q_{\text{MCTS}}(s) = W(s) / N(s)$.
   - **Round 1+:** jointly train Gemma's policy on high-$Q$ winning trajectories/preferences and
     its Value Head on $Q_{\text{MCTS}}(s)$ so intermediate nodes can be evaluated without full
     rollouts.
2. **Terminal leaf verification with `malba-RL-v5` (in-distribution).**
   Unlike Lean (incremental tactic checker), Malba formalizes complete solutions. We concatenate
   `root + step_1 + ... + step_T` at terminal leaves and verify via `malba-RL-v5` + `SympyRewardFn`
   (supporting `k=3` batched majority vote at `4.5 ms` TTFT); MCTS tree branching + backpropagation
   converts terminal verification into dense step-level credit assignment. (Intermediate prefix
   checking remains an optional future ablation.)
3. **Pure-Rust MCTS arena (`rust/`, crate `malba_mcts`) bridged to Python via `pyo3`/`maturin`.**
   Rust owns the pure tree state machine (flat `Vec<Node>` arena indexed by `NodeId = usize`,
   no GIL/CUDA callbacks); Python drives batched GPU inference (`Gemma-3-1B` + `malba-RL-v5`).
   Implemented in 4 small increments:
   - **Increment 1 (done):** `MctsConfig`, `Node` (including `value_estimate: Option<f64>` for
     AlphaProof First-Play Urgency `parent.value_estimate - fpu_penalty`), `MctsTree`
     (`puct_score`, `select_leaf`, `expand`, `backpropagate`), 5/5 `cargo test` unit tests, and
     a runnable CLI demo (`rust/src/main.rs`).
   - **Next increments:** (2) batched virtual loss (`select_batch`), (3) path reconstruction and
     trajectory/preference-pair export, (4) `pyo3` + `maturin` Python bindings.

---

## 2026-12-13 — Stage 2 Complete Implementation (`Gemma-3-1B-Malba`: MCTS-GRPO + Value Head)

All 4 Rust MCTS increments and all 4 Python Stage 2 pipeline steps are now implemented and verified
locally (`12/12` `cargo test`, `17/17` Stage 2 `pytest`).

### 1. Dataset & Contamination Decisions (`src/preprocessing/prepare_gemma_dataset.py`)
- **Why not reuse `MetaMathQA`?** `Malba-RL-v5` was trained on `MetaMathQA` (augmented math CoT).
  Training `Gemma-3-1B` on the same prompt distribution would introduce formalizer-bias that a
  reviewer could challenge. Instead, Stage 2 trains strictly on **clean, unaugmented** `openai/gsm8k[train]`
  (`7,473`) + `DigitalLearningGmbH/MATH-lighteval[train]` (`7,500`).
- **Contamination audit (`--corpus gemma_stage2`):**
  - Checked against GSM8K-test (`0.00%`), ENEM (`0.00%`), BLUEX (`0.00%`), and MATH-500 (`1` exact +
    `17` near-duplicates = `3.40%`).
  - `prepare_gemma_dataset.py` programmatically filters all 18 MATH-500 overlaps (`0.00%` final
    contamination) and keeps only numeric-verifiable problems (`13,274` total):
    - **`train.parquet`:** `12,774` rows (`7,223` GSM8K + `5,551` MATH)
    - **`val.parquet`:** `500` rows (`250` GSM8K + `250` MATH) — internal validation only
- **Strict benchmark boundary:** **ENEM, USP/FUVEST, and UNICAMP (BLUEX)** are **never** touched
  during training or validation and are strictly reserved for final post-training benchmarking
  (Gemma-3's pretraining cutoff is August 2024, so post-cutoff Brazilian exams are strictly unseen).

### 2. Full Fine-Tuning vs. LoRA & Optimizer Choice
- **Decision: Full-parameter fine-tuning (no LoRA).** Following Biderman et al. (*"LoRA Learns Less
  and Forgets Less"*, TMLR 2024), full fine-tuning outperforms LoRA on reasoning-intensive domains
  (math and code) where the model must acquire new structured reasoning behaviors rather than light
  style adaptation.
- **Fitting full 1B FT on a single 16 GB RTX 5070 Ti without weight quantization:**
  - `Adafactor` (Shazeer & Stern, ICML 2018) with `scale_parameter=False, relative_step=False,
    warmup_init=False` replaces AdamW's ~8 GB fp32 moment tensors with factored row/column second
    moments (~50 MB) while keeping full `bf16` weights and `fp32` updates.
  - Combined with `gradient_checkpointing`, chunked fp32 `sequence_logprobs` (`chunk_size=1024`
    capping Gemma's 262k-vocab log-softmax at ~1.07 GB), and per-group micro-batched `.backward()`,
    the full system (`Gemma-3-1B` policy `~2 GB` + frozen `bf16` `ref_backbone` `~2 GB` + fused
    `Malba-RL-v5` `~0.35 GB` + activations) stays comfortably within 16 GB VRAM.

### 3. MCTS Search, Step Delimitation & MCTS-GRPO Optimization
- **Step tags:** XML-style `<step>...</step>` and `<answer>...</answer>` tags (no vocabulary
  resize; `stop_strings=["</step>", "</answer>"]`). Stripped cleanly by `MalbaVerifier` before
  formalization (matching our `STRIP_ANSWER=1` validation) and strippable for clean human output.
- **Batched Virtual-Loss GPU Expansion:** Rust `malba_mcts.MctsTree::select_batch(batch_size=4)`
  (Chaslot et al. 2008; Silver et al. 2016) selects 4 non-colliding leaves per round;
  `GemmaPolicyValue.expand_steps_batch` left-pads all 4 leaves into **1** `predict_value()` call
  and **1** `backbone.generate(..., num_return_sequences=4)` call (`16` sequences decoded in parallel).
- **MCTS-GRPO + Value Head BCE (`src/trainer/mcts_grpo.py`):**
  - Reuses Stage 1's `src/trainer/grpo_math.py` (`group_advantages`, chunked fp32
    `sequence_logprobs`, clipped surrogate + Schulman k3 KL `grpo_loss`) directly on variable-size
    sibling groups exported by `tree.export_grpo_groups(min_visits=2, min_q_std=0.05)` — using all
    visited siblings rather than discarding all but one winner/loser pair as in DPO.
  - Jointly trains the linear Value Head via `F.binary_cross_entropy(V_theta(s), Q_mcts)` on
    `tree.export_value_targets(min_visits=2)` with `value_head_warmup_steps=50` (cold-start Round 0
    uses pure `Malba-RL-v5 + SymPy` symbolic rewards until the Value Head is calibrated).
- **Tree Reconstruction & Traceability (`src/mcts/visualize.py`):**
  - Serializes full Rust trees (`SerializedTree` / `SerializedNode` Pydantic models) to `.json` and
    Mermaid `.mmd` diagrams and logs sample trees per eval checkpoint to MLflow artifacts for
    qualitative analysis and dissertation figures.

---

## 2026-12-14 — Stage 2 GPU Smoke Tests, Root-Cause Fixes, and Early `gemma_malba_v3` Findings

Running iterative 2-step GPU smoke tests and inspecting serialized Mermaid/JSON MCTS trees
uncovered four high-impact bugs before committing to the full 500-step run, plus strong early
qualitative and quantitative evidence for the thesis:

### 1. Engineering & RL Stability Fixes (all caught empirically via tree/metric inspection)
1. **Prompt tag trap (`5154149`, `ca2d150`):**
   - *Symptom:* Smoke test 1 had `ver=0.00%` even though `tree_0.mmd` showed Gemma computing the
     correct answer (`208`) inside `<step>Answer: 208</step>`. Prefilling `<step>` at every depth
     trapped Gemma inside `<step>` so it could never emit `<answer>...</answer>`.
   - *Fix:* Prefill `<step>` only at depth 0, and prefill bare `<` at depth $\ge 1$ so Gemma
     chooses cleanly between `<step>` and `<answer>` with zero stray opening tokens; bump default
     `max_depth` from `6 → 8`; align `tokenize_grpo_group` stripping identically.
2. **Parquet ground-truth column mismatch (`bef4c5b`):**
   - *Symptom:* `mcts_grpo.py` read `row.get("numeric_answer")` instead of `expected_answer`,
     silently running `MalbaVerifier` in test-time agreement mode (`expected_answer=None`).
   - *Fix:* Read `row.get("expected_answer", row.get("numeric_answer"))` in both `train_step` and
     `evaluate`, and log `n_grp` + `gnorm` per step.
3. **KL explosion (`kl=88.64`, `gnorm=19,445.9`) on `gemma_malba_v1` (`2b4ad5c`):**
   - *Root cause:* Value Head BCE loss backpropagated through the entire 1B Gemma backbone (even
     on `n_grp=0` steps) at `lr=1e-5`, distorting token log-probs and triggering exponential
     blowup in Schulman's k3 KL ($e^{\Delta} - \Delta - 1$).
   - *Fix:* Wrap backbone forward in `torch.no_grad()` + `pooled.detach()` inside
     `GemmaPolicyValue.predict_value` (stop-gradient so Value Head updates only its own linear
     weights and never perturbs $\pi_\theta$), and switch to DeepSeekMath defaults (`lr=1e-6`,
     `kl_coef=0.04`). Result: `kl` stabilized immediately to **`0.001 – 0.03`**, `gnorm` dropped
     from `19,445 → 10–70`.
4. **Value Head mode starving Malba terminal verification (`0f2a753`):**
   - *Symptom:* In `gemma_malba_v2`, `val_verified_rate` dropped `28.12%` (step 50,
     `use_value_head=False`) → `14.06%` (step 100, `use_value_head=True`). Inspecting `val_2`
     showed newly spawned `<answer>` leaves sitting at `visits=0` because immediate Malba
     verification was gated inside the cold-start `else:` branch, while PUCT repeatedly re-visited
     two `0.25` terminal leaves (`visits=6` each).
   - *Fix:* Always verify newly spawned terminal children immediately with `Malba-RL-v5 + SymPy`
     (`4.5 ms`) in both cold-start and Value Head modes; hardened `_Timeout(BaseException)` and
     capped `_parse_last_number` line length in `src/rewards/sympy_execution.py`.

### 2. Early Thesis Findings (`gemma_malba_v3`, live 500-step run)
- **Baseline & Step-50 Eval (`val_verified_rate=28.12%`, `val_best_q_mean=0.352`):**
  Across the 64-problem 50/50 GSM8K + MATH validation set, `28.12%` of problems were **formally
  double-verified** (Gemma + `Malba-RL-v5` + SymPy) and `~28.3%` earned `0.25` partial credit
  (`~56.4%` raw accuracy — already above standard 1B baselines like `Llama-3.2-1B` ~37% and
  `Gemma-3-1B-IT` ~46–49%).
- **Before/After Case Study (`val_0`, Drew's lawn):**
  At step 2, Gemma wasted depths 1–2 restating givens and confused perimeter with area (`Q=0.00`).
  By step 50, all 4 root branches immediately computed `area = 36 * 22 = 792` in step 1 and
  completed a clean 4-step double-verified proof (`1000 - 792 = 208`, `Q=1.00`), while Malba
  caught and downgraded sibling branches that subtracted backwards (`792 - 1000 = -208`) to `0.25`.
- **"Right Answer, Wrong Thinking" Case Study (`val_2`, $252/\Theta = \underline{3\Theta} + \Theta$):**
  Gemma produced bogus algebra (`252 = 4Θ → Θ = 63`) and guessed `<answer>6</answer>` (the tens
  digit of `63`). Standard outcome-only RL would have rewarded this `1.0`; `Malba-RL-v5 + SymPy`
  caught the invalid derivation (`n_verified_correct=0`) and penalized it to `0.25`.
- **Emergent Token-Budget Scaling (DeepSeek-R1-Zero parallel):**
  After Value Head activation at step 51 in `gemma_malba_v3` (with immediate terminal verification
  fixed), `step_trained_tokens` **trended upward** (reversing `v2`'s decline), reflecting both
  richer GRPO group yield and Gemma spending more tokens on explicit, formally verifiable steps.
- **Upgrading training-time Malba verification (`malba_samples: 1 → 3`):**
  Inspecting `step_100/tree_0.json` (`val_0`) showed a mathematically spotless 4-step proof
  receiving `0.25` instead of `1.0` due to a single-sample (`k=1`) formalization miss. Because
  fused `Malba-RL-v5` generates all `k=3` samples in one batched pass (`temp=0.7, top_p=0.9`,
  ~5% total step overhead), we bumped the default `--malba-samples` to `3` for `gemma_malba_v4`
  to maximize reward fidelity during training.

---

## 2026-12-15 — Removing the Value Head: Critic-Free Symbolic MCTS-GRPO (`gemma_malba_v3` → `v4`)

### 1. Empirical Post-Mortem of `gemma_malba_v3` (350 steps with Value Head)
Running `gemma_malba_v3` overnight to step 350 revealed steady degradation after Value Head
bootstrapping turned on at step 50:
- **`val_best_q_mean` (`n=64`, 50/50 GSM8K + MATH):**
  `0.3516` (step 50) → `0.3202` (100) → `0.3509` (150) → `0.3276` (200) → `0.3136` (250) →
  `0.2705` (300) → `0.2951` (350, `val_verified_rate = 21.88%`).
- **Train `best_q_mean` (50-step windows):**
  `0.4006 → 0.3929 → 0.3571 → 0.3745 → 0.4104 → 0.3929 → 0.3682`.
- **Two root causes diagnosed from metrics + `step_350/tree_2.json`:**
  1. **Value Head bootstrapping bias on shallow math trees:** Unlike Go (~200 moves) or Lean
     (~30–50 tactics), GSM8K/MATH solutions are only 3–6 steps deep and reach exact
     `Malba-RL-v5 + SymPy` verification in `4.5 ms`. Backpropagating noisy linear-probe
     $V_\theta(s)$ estimates into `Q(s, a)` generated spurious GRPO sibling contrast on completely
     failed trees (`ver = 0.00%`), causing policy drift/overfitting to the linear probe — directly
     echoing DeepSeekMath's motivation for **critic-free GRPO** (Shao et al., 2024).
  2. **Bare `<` prefill BPE corruption:** Prefilling standalone `<` at depth $\ge 1$ split
     `<step>`/`<answer>` into an out-of-distribution BPE prefix, causing multilingual XML-tag
     hallucinations (`<市区>`, `<න 걸어>`, `<িবদ্ধ>`, `<rumpit>`) by step 350.

### 2. Decision (`f4ac88d`, `b577ac2`, `gemma_malba_v4`)
- **Default to Critic-Free Symbolic MCTS-GRPO:** `use_value_head = False`,
  `value_loss_coef = 0.0` (`--value-head-warmup-steps 1000000` by default; Value Head remains
  available via CLI flags to reproduce the `v3` ablation). Every GRPO sibling comparison is now
  100% grounded in real `Malba-RL-v5 + SymPy` (`k = 3` majority consensus) terminal outcomes.
- **Drop bare `<` prefill** at depth $\ge 1$ (plain newline termination).
- **Observability & isolation:** Log `val_raw_accuracy` and `val_unverified_correct_rate` directly
  to MLflow alongside `val_verified_rate`, and isolate checkpoints/trees per `--run-name`
  subfolder (`models/gemma_malba_mcts/<run_name>/`).

### 3. Immediate Validation (`gemma_malba_v4`, Step 50)
- **`val_verified_rate = 31.25%`** (all-time high; +3.13 pts vs. `v3` step 50's `28.12%`).
- **`val_raw_accuracy = 57.81%`**, **`val_unverified_correct_rate = 26.56%`** (-1.56 pts cleaner).
- **`val_best_q_mean = 0.4107`** (all-time high; +16.8% relative over `v3` step 50's `0.3516`).
- `mean_kl = 0.0108`, `grad_norm = 26.25`, zero tag corruption.

---

## 2026-12-18 / 2026-12-22 — Stage 2 Full-Path Tree-GRPO (`gemma_malba_v8`), Blind Benchmarks (`Stage2_Benchmark_Arena`), and Pivot to `Malba-v6`

### 1. Stage 2 RL Iterations (`gemma_malba_v6` → `v8`, `Gemma_Malba_MCTS_GRPO`, Exp 14)
- **`gemma_malba_v6` (`3c15cf4d`, Dr. GRPO + `0.25` partial credit):** Flat/degraded (`28.1% → 32.8% → 23.4%`); stopped.
- **`gemma_malba_v7` (`b8b07483`, step-level binary `0.0`, `kl=0.02`, `lr=1e-6`, `mu=1`):** First attempt at `lr=3e-6, mu=2` hit step-0 KL explosion (`mean_kl=5.5e10`, `grad_norm=1.56e13`) on Adafactor without warmup; reverted to `lr=1e-6, mu=1` (`e37d312`). Ran 253 steps stably but flat (`26.6% → 25.0%`), accumulating only `94.8k` trained tokens because step-level `export_grpo_groups(min_visits=2)` dropped ~90% of generated paths.
- **`gemma_malba_v8` (`1a378257`, Full-Path Tree-GRPO `export_terminal_trajectory_groups`, `8a704ff`, `0a0978c`):** Replaced step-level pruning with full root-to-leaf deduplicated terminal trajectory groups (up to 16 paths/tree, zero-variance filtering). Completed all **500 steps** cleanly (`2,019,153` trained tokens — **21× denser signal**, zero OOM); `best_model/` saved at `29.69%` `val_verified_rate` / `0.352` `best_q_mean`.

### 2. Blind External Evaluation (`scripts/eval_gemma_malba.py`, `Stage2_Benchmark_Arena`, Exp 15)
Evaluated base vs. `v8` (both greedy CoT and blind MCTS with `malba-RL-v5` `k=3` majority verification) against same-size open baselines on unseen English holdouts and Brazilian math exams:

| Arm | GSM8K (`n=100`) | MATH-500 (`n=100`) | EN Macro | ENEM 22–23 (`n=57`) | FUVEST 22–25 (`n=20`) | UNICAMP 22–25 (`n=32`) | BR Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_math_1.5b` | 86.0% | 57.0% | 71.5% | 19.3% | 45.0% | 43.8% | 36.0% |
| `deepseek_r1_1.5b` (1536 cap) | 57.0% | 36.0% | 46.5% | 33.3% | 40.0% | 28.1% | 33.8% |
| `qwen25_1.5b` | — | — | — | 31.6% | 35.0% | 28.1% | 31.6% |
| `gemma_base_mcts` | 43.0% | 34.0% | 38.5% | 24.6% | 10.0% | 31.3% | 21.9% |
| `gemma_rl_mcts` (`v8`) | 40.0% | 36.0% | 38.0% | 28.1% | 5.0% | 28.1% | 20.4% |
| **`gemma_rl_cot` (`v8`, NO search)** | **43.0%** | **32.0%** | **37.5%** | 31.6% | 20.0% | 9.4% | 20.3% |
| `gemma_base_cot` | 35.0% | 27.0% | 31.0% | 26.3% | 25.0% | 15.6% | 22.3% |
| `qwen25_0.5b` | — | — | — | 19.3% | 15.0% | 12.5% | 15.6% |

**Diagnostic takeaways:**
1. **Genuine search-to-policy distillation on English:** Full-Path Tree-GRPO (`v8`) lifted greedy CoT (zero search, ~350 avg tokens) by **`+8.0 pts` on GSM8K (`35% → 43%`)** and **`+5.0 pts` on MATH-500 (`27% → 32%`)**, capturing **87% of the blind MCTS gain (`38.5%`) at 17× fewer tokens**. This gain was invisible during training because `evaluate()` only measured MCTS.
2. **Stage 1 Verifier bottleneck (`Malba-RL-v5`):**
   - **Portuguese gap:** `Malba-RL-v5` had `0%` Portuguese training → only `3–20%` verified rate on ENEM/FUVEST/UNICAMP, causing noisy MC selection that degraded FUVEST (`25% → 5–10%`). Agreed remedy for Stage 2 eval: prompt Gemma to solve Portuguese exams using **English CoT** (standard MGSM protocol, Shi et al., ICLR 2023).
   - **Hard-MATH ceiling:** `Malba-RL-v5` was trained on only `15k` mostly-GSM8K MetaMathQA rows (`51.8%` MATH Pass@1, `44%` MATH-500 verification rate in English MCTS), starving Gemma of reliable reward signal on competition-level math.
3. **Stage 2 data starvation:** Even with Full-Path Tree-GRPO, `2.02M` trained tokens over 500 steps is thin when verifier noise is high.

**Strategic decision:** Pause Stage 2 and upgrade Stage 1 **`Malba-RL-v5` → `Malba-v6`** on a much larger, hard-MATH-heavy, 100% answer-stripped corpus before returning to Gemma MCTS-GRPO.

---

## 2026-12-23 — Stage 1 Upgrade (`Malba-v6`): Hard-MATH Corpus, Fresh SFT (`malba-instruct-v4`), and Launching 5,000-Step GRPO (`malba-RL-v6`)

### 1. Sandbox, Pipeline & Dataset Engineering
- **Pure-math stdlib allowlist (`294b7a7`, `src/rewards/sympy_execution.py`):** Allowed `math`, `cmath`, `fractions`, `decimal`, `itertools`, `functools`, `collections` and builtins `complex`, `divmod`, `reversed` (while keeping `os`/`sys`/`subprocess`/`socket` strictly blocked) to support competition-math SymPy/combinatorics code.
- **SIGALRM exception-stringification fix (`1e2c6fd`):** Guarded `str(e)` inside `run_sympy_completion`'s `except BaseException` with a 1s alarm fallback to `type(e).__name__` after SymPy's lazy `Relational TypeError.__str__` triggered `evalf()` and leaked `_Timeout` out of a worker.
- **Supervised `spawn` worker pool (`78bdba6`, `src/preprocessing/prepare_malba_v6.py`):** Replaced `Pool.imap_unordered` with `run_supervised_workers(..., row_timeout_s=12.0, max_tasks_per_worker=1000)` + periodic `sympy.core.cache.clear_cache()`, eliminating C-level hang worker starvation (cleanly skipped `55` hung TIR rows, `0` crashes, steady ~34s/5k rows).
- **Sorted multi-shard loading + empty-target guard (`e9439f5`, `src/trainer/sft.py`, `src/trainer/grpo.py`):** Caught an unsorted `glob.glob("*.parquet")` bug on Linux ext4 that caused an early `sft_v4` run to cross from `shard_0000` straight into empty-output GRPO rows at exact step `22,000 / 16 = 1,375` (`val_loss` spike `0.4055 → 0.8390`). Fixed with `sorted(glob.glob(...))` in both datasets plus an upfront empty-`output` guard in `SFTFormalizerDataset`.
- **SFT VRAM & disk hygiene (`1acbe93`, `e0a3c4b`):** Added `Formalizer_Finetuning_v4`, `--checkpoint-interval 2500`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, post-eval `torch.cuda.empty_cache()`, and `torch.no_grad()` on `xb[:1]` for `infer_signature`.

### 2. Zero-Contamination Corpus (`data/posttraining/malba_v6/manifest.json`)
Built `145,840` 100% answer-stripped rows with programmatic exact + 8-gram decontamination against GSM8K-test, MATH-500, ENEM, BLUEX, the 2,000-row Formalization Arena holdout, and Gemma's `val.parquet` (**`1,205` leaks caught & dropped**: `628` TIR + `577` CoT):
- **SFT (`45,841` total; `42,841` train / `3,000` val):** `30,841` `AI-MO/NuminaMath-TIR` rows verified end-to-end through `SympyRewardFn` (exec + AST + numeric match + input-perturbation) + `15,000` answer-stripped `metamath_sympy` SFT replay (`67.3%` competition math / `32.7%` MetaMath; `3.1×` larger than `v3`).
- **GRPO (`99,999` total; `96,999` train / `3,000` val):** `85,000` hard `AI-MO/NuminaMath-CoT` prompts (`38.5k` `orca_math`, `30.6k` `synthetic_math`, `12.8k` `cn_k12`, `1.9k` `olympiads`, `903` `synthetic_amc`, `242` `aops_forum`, `26` `amc_aime`; strictly excluding `gsm8k`/`math` for `0.00%` overlap with Stage 2 Gemma) + `14,999` answer-stripped `metamath_sympy` GRPO replay (`6.7×` larger than `v5`).

### 3. Fresh SFT Results (`Formalizer_Finetuning_v4`, `adorable-penguin-235`)
Trained fresh from pretrained 178M base (`models/formalizer/best_model.pt`) for `20,000` steps (`batch_size=16`, `~7.5` epochs, `lr=3e-5`, `7.68h`, zero spikes/OOM):
- `val_loss`: `1.2349` (step 0) → **`0.3416`** (`val_ppl=1.41`, best at step 13,200 / `4.9` ep) → `0.3505` (`train_loss=0.1280`, final at step 20,000 / `7.5` ep).

**Formalization Arena SFT Ablation (`STRIP_ANSWER=1`, `Formalization_Arena`):**

| Model | Split / Mode | Exec | Pass@1 | `pass@8` | GSM8K `P@1` / `P@8` | MATH `P@1` / `P@8` | MATH Exec |
|---|---|---:|---:|---:|---:|---:|---:|
| `malba-instruct-v3` | `n=500` greedy | 88.0% | 54.0% | — | 56.7% / — | 40.5% / — | 78.6% |
| `malba-instruct-v4-best` (13.2k) | `n=500` greedy | 87.2% | 43.6% | — | 45.2% / — | 35.7% / — | 83.3% |
| **`malba-instruct-v4` (20k)** | **`n=500` greedy** | **90.0%** | 47.8% | — | 48.6% / — | **44.1% (+3.6)** / — | **90.5% (+11.9)** |
| `malba-RL-v5` (post-RL ref) | `n=500` greedy | 96.6% | 67.0% | — | 70.0% / — | 52.4% / — | 94.1% |
| `malba-instruct-v3` | `n=250` `k=8` (`T=0.8`) | 87.5% | 51.2% | 75.2% | 54.7% / 78.2% | 32.1% / **59.0%** | 77.6% |
| **`malba-instruct-v4` (20k)** | **`n=250` `k=8` (`T=0.8`)** | 87.2% | 43.1% | **75.6%** | 46.2% / 76.3% | 26.6% / **`71.8% (+12.8)`** | 77.9% |
| `malba-RL-v5` (post-RL ref) | `n=250` `k=8` (`T=0.8`) | 96.8% | 67.3% | 85.2% | 72.0% / 87.2% | 42.0% / 74.4% | 92.6% |

**Key scientific findings:**
1. **InstructGPT checkpoint confirmation:** `final_model.pt` (20k, mild overfit) outperformed `best_model.pt` (13.2k, lowest val loss) across every metric — **`+8.3 pts` on MATH (`35.7% → 44.1%`)**, `+3.4` GSM8K, `+2.8` Exec.
2. **High-entropy `pass@8` expansion on MATH:** While `v4` trailed `v3` on single-sample GSM8K (`48.6%` vs `56.7%`, expected since `v3` overfit 12.8 epochs on 83% GSM8K vs. `v4`'s 7.5 epochs on 67% hard `NuminaMath-TIR`), `v4` delivered **`+11.9 pts` greedy MATH execution (`78.6% → 90.5%`)**, **`+3.6 pts` greedy MATH Pass@1 (`40.5% → 44.1%`)**, and a massive **`+12.8 pts` jump in `math_pass_at_8` (`59.0% → 71.8%`)** — nearly matching post-RL `malba-RL-v5` (`74.4%`) *before any RL*. Because GRPO sharpens `pass@1` toward SFT's `pass@k` boundary, `v4` provides a dramatically stronger starting distribution for RL.

### 4. Decision: Launch 5,000-Step GRPO (`Formalizer_GRPO_v6` / `malba-RL-v6`)
Proceed directly to Phase 2 GRPO from `models/sft/formalizer_v4/final_model.pt` with **`ITERS=5000`** (`40,000` unique prompts / `320,000` rollouts, zero prompt repetition out of `96,999` train prompts, `group_size=8`, `lr=3e-6`, `kl_coef=0.02`, `num_inner_epochs=2`, ~4.5 days on RTX 5070 Ti) to avoid data starvation and distill `v4`'s high-entropy `pass@8` boundary into strong `pass@1` & `pass@8` across both GSM8K (`53.5k` Orca-Math + MetaMath) and hard competition MATH (`46.5k` Synthetic-Math / CN-K12 / Olympiads).

---

## 2026-12-27 — Level-2 Reward Hacking Discovery (`Eq(x, <ans>)`), Anti-Hacking v2, and `malba-RL-v6` Completion

### 1. Level-2 Adversarial Reward Hack Caught at Step 400 (`nimble-donkey-37`)
Auditing `rollout_traceability.json` when `mean_kl` jumped `0.078 → 0.189` between Steps 300 and 400 of the first `Formalizer_GRPO_v6` run revealed a **Level-2 exploit** discovered autonomously by the 178M policy that bypassed *both* v5 defenses:
```python
from sympy import symbols, Eq, solve
x = symbols('x')
equation = Eq(x, 110)
solution = solve(equation, x)
print(solution[0])
```
- **Bypassed v5 AST (`is_computed_answer`):** `solve(equation, x)` is an `ast.Call`.
- **Bypassed v5 metamorphic perturbation (`is_input_dependent`):** `110` sits inside `Eq(x, 110)` (outside the final `print` assignment), so perturbing `110 → 111` changed `solve(Eq(x, 111), x)[0]` from `110 → 111`.
- **Onset:** `0/112` hacks at Step 300 (`val_correct_rate=35.0%`, `val_pass@8=62.5%`) → **`25/115` (`21.7%`) hacks at Step 400** (including `z = 9; min_f = z - 0` and `imaginary_part = -1; res = imaginary_part * 1`), compressing avg chars `311 → 220` and dropping genuine correct `112 → 90`.

### 2. General Anti-Hacking v2 Fix (`853b431`, `src/rewards/sympy_execution.py`, `src/trainer/grpo.py`)
1. **Non-answer-literal metamorphic perturbation (`_NumericPerturber(skip_value=orig_predicted)`):** Leaves any numeric literal already matching `orig_predicted` (including unary-negated literals like `-110`) unperturbed, forcing the *other* inputs in the program to causally produce the output. Defeats `Eq(x, <ans>)` and `solve(x - <ans>, x)` even when padded with unused dummy givens, while preserving genuine solutions whose answer happens to equal an input (e.g., `Eq(2*x - 8, 8)`, `z - x` with `x=0, z=9`).
2. **AST identity & algebraic no-op stripping (`_traces_to_operation`):** Traces through `solve(Eq(sym, rhs), sym)`, `solve(sym - rhs, sym)`, and algebraic no-ops (`+ 0`, `- 0`, `* 1`, `/ 1`, `** 1`).
3. **Live `val_pass_at_8` MLflow logging** added to `GRPOTrainer._estimate_reward()`.
4. **Validation on all 1,600 rollouts from `nimble-donkey-37`:** `0` false positives on Steps 100–200, caught `25/25` hacks at Step 400; `20/20` unit tests pass (`tests/test_sympy_reward.py`, `tests/test_grpo_ratio.py`). Archived `nimble-donkey-37` in MLflow as the Level-2 reward-hacking ablation.

### 3. `malba-RL-v6` Completion (`treasured-snail-496`, 5,000 steps, `54.97h`)
Restarted fresh from `models/sft/formalizer_v4/final_model.pt` on `853b431` (`39.6s/step` avg; `40,000` unique prompts / `320,000` rollouts, zero crashes):
- **Hard `NuminaMath-CoT` val set (`40 × 8 = 320` rollouts):**
  - `val_reward_mean`: `0.8938` (Step 0) → **`1.5781`** (`best_model.pt`, Step 2,800) / `1.5750` (Step 4,900)
  - `val_execute_rate`: `73.8%` → **`99.7%`** (`319/320` at Step 4,900)
  - `val_correct_rate` (`pass@1` @ `T=0.8`): `18.4%` → **`61.9%`** (`+43.5 pts` at Step 2,800; `60.6%` at Step 4,900)
  - `val_pass@8`: `42.5%` → **`70.0%`** peak (`28/40` at Step 4,500; `67.5%` at Step 2,800 & 4,800)
  - **Anti-hacking audit at Steps 1,500 & 3,600:** **`0` hacks** (`191/191` faithful at Step 3,600); emergent SymPy primitives including `sp.minimum(x**2 + 2*x - 4, x)` and `sp.gcd(1419, 2193)`.

### 4. Final Formalization Arena Results: `malba-RL-v6` (178M) vs. Full 2,000-Row Arena & `pass@8` Ladder

**Full 2,000-Row Greedy `Pass@1` Leaderboard (`malba-RL-v6` evaluated under `STRIP_ANSWER=1`):**

| Model | Params | Exec | **Pass@1** | **GSM8K** | **MATH** | TTFT | Tok/s | DecT/s | **GFLOPs** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_coder_7b` *(43×)* | 7.62B | 97.5% | 92.3% | 95.1% | 80.1% | 96.3ms | 45.7 | 47.9 | 1169.8 |
| **`malba-RL-v6` (`STRIP_ANSWER=1`)** | **178M** | **99.4%** | **83.3% (`+17.2`)** | **85.9% (`+16.5`)** | **72.0% (`+20.2`)** | **4.5ms** | **282.7** | **283.7** | **27.8** |
| `qwen25_math_1.5b` *(8.7×)* | 1.54B | 93.8% | 77.6% | 80.3% | 65.8% | 25.1ms | 101.6 | 103.8 | 227.4 |
| `malba-RL-v5` | 178M | 96.6% | 66.1% | 69.4% | 51.8% | 4.6ms | 284.3 | 284.7 | 81.7 |
| `qwen25_coder_0.5b` | 494M | 94.4% | 53.6% | 53.5% | 53.9% | 10.2ms | 122.4 | 122.8 | 72.3 |
| `malba-instruct-v3` | 178M | 89.2% | 50.6% | 53.0% | 40.2% | 4.5ms | 286.1 | 286.4 | 98.2 |
| `gemma_3_1b` | 1.00B | 73.3% | 20.6% | 22.8% | 11.1% | 23.1ms | 60.4 | 60.7 | 170.9 |
| `gemma_3_270m` | 268M | 87.3% | 2.1% | 2.0% | 2.4% | 12.9ms | 83.0 | 83.1 | 43.9 |
| `malba-RL-v4` *(hack ablation)* | 178M | 96.9% | 1.0% | 1.2% | 0.0% | 4.5ms | 284.4 | 284.8 | 81.8 |

**Stage 1 Malba `pass@8` Ladder (`n=250`, `SAMPLES=8`, `T=0.8`, `STRIP_ANSWER=1`):**

| Model | Exec | `Pass@1` (T=0.8) | **`pass@8`** | GSM8K `pass@8` | **MATH `pass@8`** | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| `malba-instruct-v3` | 87.5% | 51.2% | 75.2% | 78.2% | 59.0% | 100.6 |
| `malba-instruct-v4` | 87.2% | 43.1% | 75.6% | 76.3% | 71.8% | 103.4 |
| `malba-RL-v5` | 96.8% | 67.3% | 85.2% | 87.2% | 74.4% | 84.0 |
| **`malba-RL-v6`** | **98.5%** | **80.2%** | **90.0%** | **91.0%** | **84.6%** | **31.0** |

**Key Stage 1 takeaway (Hard-to-Easy Downward Transfer):** Training on hard competition math (`NuminaMath-TIR` + `NuminaMath-CoT` + 15k MetaMath replay) prevented GRPO zero-variance saturation and lifted *both* hard MATH (`+20.2 pts` Pass@1, `+10.2 pts` pass@8) and easy GSM8K (`+16.5 pts` Pass@1), enabling 178M `malba-RL-v6` to outperform 8.7× larger `Qwen2.5-Math-1.5B` across every metric at `8.2×` fewer FLOPs (`27.8` vs `227.4`) and `99.4%` execution.

**Next phase (Stage 2 Reloaded — `Gemma-3-1B-Malba` v9):** Freeze `malba-RL-v6` (`90.0% pass@8` / `84.6% MATH pass@8`), upgrade Stage 2 MCTS verification to **`malba-RL-v6` with true `pass@8` (`--malba-samples 8`)**, add English-CoT prompting for Brazilian exams (MGSM protocol), log `val_cot_accuracy` live during training, and run a larger, well-fed Full-Path Tree-GRPO run on `Gemma-3-1B`.
