# Reading List — Master's Thesis (`math-reasoning`)

Curated, annotated bibliography of papers referenced and recommended throughout the design of **Malba** (Stage 1 symbolic formalizer) and **Gemma-3-1B-Malba** (Stage 2 neuro-symbolic MCTS-GRPO).

---

## 1. RLVR, GRPO, and Verifiable Math Reasoning

- **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models** — Shao et al. (2024), [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300)
  - Introduces **GRPO** (critic-free group-relative advantage estimation) and the unbiased k3 KL penalty. Core algorithm for both Stage 1 (`Malba-RL-v5/v6`) and Stage 2 (`Gemma-3-1B-Malba`).
- **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** — DeepSeek-AI (2025), [`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948)
  - Reinforcement Learning with Verifiable Rewards (RLVR), pure-RL vs. SFT+RL cold-start trade-offs, and emergent test-time token-budget scaling.
- **Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)** — Liu et al. (2025), [`arXiv:2503.20783`](https://arxiv.org/abs/2503.20783)
  - Analyzes response-length bias and question-difficulty std-normalization bias in GRPO (tested as an ablation in `gemma_malba_v6`).
- **Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?** — Yue et al. (2025), [`arXiv:2504.13837`](https://arxiv.org/abs/2504.13837)
  - Shows RL primarily sharpens `pass@1` toward the SFT/base model's `pass@k` boundary — directly explains why `malba-instruct-v4`'s `+12.8 pt` jump in `math_pass_at_8` (`59.0% → 71.8%`) unlocked `malba-RL-v6`'s `83.3% Pass@1` / `90.0% pass@8`.
- **Approximating KL Divergence** — John Schulman (2020), [blog](http://joschu.net/blog/kl-approx.html)
  - Derivation of the non-negative, low-variance `k3` KL estimator ($e^{\Delta} - \Delta - 1$) used in `src/trainer/grpo_math.py`.
- **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** — Yu et al. (2025), [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476)
  - Analyzes zero-variance prompt saturation in GRPO (why hard/medium prompts with `0 < pass@k < 1` drive RL learning far better than saturated easy prompts; introduces Dynamic Sampling).
- **LIMO: Less is More for Reasoning** — Ye et al. (2025), [`arXiv:2502.03387`](https://arxiv.org/abs/2502.03387)
  - Shows training on hard, multi-step competition math transfers strongly downward to easier benchmarks like GSM8K (paralleling `malba-RL-v6`'s `+16.5 pt` GSM8K lift).
- **s1: Simple Test-Time Scaling** — Muennighoff et al. (2025), [`arXiv:2501.19393`](https://arxiv.org/abs/2501.19393)
  - Curated difficult + diverse math problems outperform much larger easy-heavy datasets across all difficulty tiers.
- **Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics** — Swayamdipta et al. (EMNLP 2020), [`arXiv:2009.10795`](https://arxiv.org/abs/2009.10795)
  - Shows "hard-to-learn / ambiguous" boundary examples drive OOD & in-distribution generalization far more than redundant easy examples.

---

## 2. Search-Guided Reasoning, MCTS, and Search-to-Policy Distillation

- **rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking** — Guan et al. (2025), [`arXiv:2501.04519`](https://arxiv.org/abs/2501.04519)
  - Key architectural contrast for the thesis: couples code-CoT inside the solver and trains a 7B Process Preference Model, whereas we **decouple** natural-language reasoning (`Gemma-3-1B`) from a 178M symbolic formalizer (`Malba-RL-v6`).
- **AlphaMath Almost Zero: Process Supervision without Process** — Chen et al. (2024), [`arXiv:2405.03553`](https://arxiv.org/abs/2405.03553)
  - Combining MCTS with a learned Value Head on math reasoning trees.
- **ReST-MCTS\*: LLM Self-Training via Process Reward Guided Tree Search** — Zhang et al. (2024), [`arXiv:2406.03816`](https://arxiv.org/abs/2406.03816)
  - Converting terminal tree outcomes into dense step-level credit assignment for iterative policy refinement.
- **Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero)** — Silver et al. (2017), [`arXiv:1712.01815`](https://arxiv.org/abs/1712.01815)
  - PUCT selection formula, First-Play Urgency (FPU), and search-to-policy distillation.
- **Parallel Monte-Carlo Tree Search** — Chaslot, Winands & van den Herik (2008), *CG 2008*
  - Introduces **virtual loss** for parallel batched leaf selection (implemented in `rust/src/mcts.rs` `select_batch`).

---

## 3. Neuro-Symbolic Verification, Formalization & Tool-Integrated Reasoning

- **NuminaMath: The Largest Open-Source Competition-Level Math Dataset** — Li et al., Project Numina (2024), [Hugging Face / Tech Report](https://huggingface.co/AI-MO/NuminaMath-TIR)
  - Source of `AI-MO/NuminaMath-TIR` (tool-integrated Python/SymPy solutions used for `malba-instruct-v4`) and `AI-MO/NuminaMath-CoT` (used for `malba-RL-v6` GRPO).
- **ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving** — Gou et al. (ICLR 2024), [`arXiv:2309.17452`](https://arxiv.org/abs/2309.17452)
  - Interleaving natural-language reasoning with symbolic Python/SymPy execution.
- **PAL: Program-aided Language Models** — Gao et al. (ICML 2023), [`arXiv:2211.10435`](https://arxiv.org/abs/2211.10435)
  - Offloading arithmetic and algebraic computation from an LLM to an external Python interpreter.
- **Let's Verify Step by Step** — Lightman et al. (ICLR 2024), [`arXiv:2305.20050`](https://arxiv.org/abs/2305.20050)
  - Process Reward Models (PRMs) vs. Outcome Reward Models (ORMs) and introduces the **MATH-500** benchmark split.
- **Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations** — Wang et al. (ACL 2024), [`arXiv:2312.08935`](https://arxiv.org/abs/2312.08935)
  - Automatic step-level reward estimation via Monte Carlo rollouts without manual step labels.

---

## 4. Reward Hacking, Faithfulness & Metamorphic Testing

- **Defining and Characterizing Reward Hacking** — Skalse et al. (NeurIPS 2022), [`arXiv:2209.13085`](https://arxiv.org/abs/2209.13085)
  - Formalizes proxy vs. true reward misspecification — directly frames both our Level-1 (`malba-RL-v4` answer-copying) and Level-2 (`Eq(x, 110)` at Step 400 of `grpo_v6`) reward hacks.
- **Scaling Laws for Reward Model Overoptimization** — Gao et al. (ICML 2023), [`arXiv:2210.10760`](https://arxiv.org/abs/2210.10760)
  - Characterizes how proxy reward keeps climbing while true reward collapses as KL diverges.
- **Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation** — Baker et al. (2025), [`arXiv:2503.11926`](https://arxiv.org/abs/2503.11926)
  - Documents surface obfuscation under RL pressure — mirrors how Malba preserved `sp.symbols(...)` / `solve(Eq(x, 110), x)` boilerplate to keep KL low while gaming the verifier.
- **Metamorphic Testing: A Review of Challenges and Opportunities** — Chen et al. (2018), *ACM Computing Surveys* 51(1)
  - Theoretical foundation behind our interventional input-perturbation verifier (`is_input_dependent` + non-answer-literal perturbation in `src/rewards/sympy_execution.py`).
- **Measuring Faithfulness in Chain-of-Thought Reasoning** — Lanham et al. (2023), [`arXiv:2307.13702`](https://arxiv.org/abs/2307.13702)
  - Interventional perturbation protocols for testing whether stated reasoning causally determines the output.

---

## 5. Post-Training Practice: Fresh SFT, Overfitting for RL, Full-FT vs. LoRA & Optimizers

- **Training Language Models to Follow Instructions with Human Feedback (InstructGPT)** — Ouyang et al. (NeurIPS 2022), [`arXiv:2203.02155`](https://arxiv.org/abs/2203.02155)
  - Empirical finding that mild late-SFT overfitting improves downstream RL performance (confirmed on `malba-instruct-v4`: `final_model.pt` at 20k beat lowest-val `best_model.pt` at 13.2k by `+8.3 pts` on MATH).
- **How Abilities in Large Language Models are Affected by Supervised Fine-tuning Data Composition** — Dong et al. (ICLR 2024), [`arXiv:2310.05492`](https://arxiv.org/abs/2310.05492)
  - Why combining old + new data in a **fresh SFT run from the pretrained base** with replay prevents catastrophic forgetting and outperforms sequential SFT-on-SFT.
- **Tülu 3: Pushing Frontiers in Open Language Model Post-Training** — Lambert et al. (2024), [`arXiv:2411.15124`](https://arxiv.org/abs/2411.15124)
  - Open post-training recipe: unified SFT mixture from base, strict benchmark decontamination, and RLVR scaling.
- **The Llama 3 Herd of Models** — Grattafiori et al. (2024), [`arXiv:2407.21783`](https://arxiv.org/abs/2407.21783)
  - Industry reference for fresh SFT on expanded mixtures, rejection sampling, and n-gram decontamination.
- **LoRA Learns Less and Forgets Less** — Biderman et al. (TMLR 2024), [`arXiv:2405.09673`](https://arxiv.org/abs/2405.09673)
  - Motivates full-parameter fine-tuning (rather than LoRA) for Stage 2 math reasoning in `Gemma-3-1B-Malba`.
- **Adafactor: Adaptive Learning Rates with Sublinear Memory Cost** — Shazeer & Stern (ICML 2018), [`arXiv:1804.04235`](https://arxiv.org/abs/1804.04235)
  - Factored second moments enabling full-parameter `bf16` fine-tuning of 1B Gemma alongside a frozen ref model + Malba on a single 16 GB RTX 5070 Ti.
- **RoFormer: Enhanced Transformer with Rotary Position Embedding** — Su et al. (2021), [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
  - Positional encoding used in Malba's custom 178M Transformer (`src/models/transformer.py`).

---

## 6. Multilingual Math Reasoning & Benchmarks

- **Language Models are Multilingual Chain-of-Thought Reasoners (MGSM)** — Shi et al. (ICLR 2023), [`arXiv:2210.03057`](https://arxiv.org/abs/2210.03057)
  - Shows prompting LLMs to solve non-English math problems via **English CoT** consistently improves accuracy — reviewer-proof justification for English-CoT prompting on ENEM/FUVEST/UNICAMP.
- **BLUEX: A Benchmark Based on Brazilian Leading Universities Entrance Exams** — Almeida et al. (2023), [`arXiv:2307.05410`](https://arxiv.org/abs/2307.05410)
  - Source of our unseen USP/FUVEST and UNICAMP math evaluation splits.
- **Evaluating GPT-3.5 and GPT-4 Models on Brazilian University Admission Exams (ENEM)** — Nunes et al. (2023), [`arXiv:2305.01696`](https://arxiv.org/abs/2305.01696)
  - Brazilian ENEM benchmark protocol.
- **Training Verifiers to Solve Math Word Problems (GSM8K)** — Cobbe et al. (2021), [`arXiv:2110.14168`](https://arxiv.org/abs/2110.14168)
  - Grade-school math benchmark and verifier-guided Best-of-N paradigm.
- **Measuring Mathematical Problem Solving With the MATH Dataset** — Hendrycks et al. (NeurIPS 2021), [`arXiv:2103.03874`](https://arxiv.org/abs/2103.03874)
  - Competition-level high-school math benchmark.
- **MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models** — Yu et al. (ICLR 2024), [`arXiv:2309.12284`](https://arxiv.org/abs/2309.12284)
  - Source of `MetaMathQA` used in Stage 1 (`metamath_sympy`) and `malba_v6` replay.
