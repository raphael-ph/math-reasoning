train:
	echo "Generating updated requirements.txt"
	uv pip compile pyproject.toml -o requirements.txt
	python3 -m src.utils.runner

resume-training:
ifndef STEP
	$(error STEP is required. Usage: make resume-training STEP=455000 RUN=<mlflow-run-id>)
endif
ifndef RUN
	$(error RUN is required. Usage: make resume-training STEP=455000 RUN=<mlflow-run-id>)
endif
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run -m scripts.resume_formalizer --step $(STEP) --run $(RUN)

test:
	pytest tests --verbose

train-tokenizer:
	uv run -m src.preprocessing.hf_tokenizer

scrape-datasets:
	uv run -m src.preprocessing.scrape_datasets --output_dir ./data/pretraining --max_tokens 12_000_000_000

run-memmap:
	uv run -m src.preprocessing.memmap_builder

# --- Post-training (SFT + GRPO) ---
scrape-metamath-sympy:
	uv run -m src.preprocessing.scrape_posttraining --output_dir ./data/posttraining/metamath_sympy

# Generates the SFT, GRPO, and benchmark-holdout splits together from one coordinated
# shuffle. Must run after scrape-metamath-sympy and BEFORE sft-formalizer/grpo-formalizer
# — refuses to run if any split file already exists (delete data/posttraining/metamath_sympy/{sft,grpo,benchmark}/ first if you actually want to regenerate).
split-dataset:
	uv run -m src.preprocessing.split_dataset

# --- Training Formalizer ---
run-formalizer-training:
	uv run -m scripts.train_formalizer

# --- SFT ---
BASE_MODEL ?= models/formalizer/best_model.pt

sft-formalizer:
	uv run -m scripts.train_sft --base-model $(BASE_MODEL)

# --- GRPO ---
SFT_MODEL ?= models/sft/formalizer_v3/final_model.pt

grpo-formalizer:
	uv run -m scripts.train_grpo --sft-model $(SFT_MODEL)

# --- Malba-v6 (Hard MATH NuminaMath-TIR SFT + NuminaMath-CoT GRPO, 100% answer-stripped) ---
prepare-malba-v6:
	uv run --no-sync -m src.preprocessing.prepare_malba_v6 --workers $(if $(WORKERS),$(WORKERS),8)

sft-malba-v6:
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --no-sync -m scripts.train_sft \
		--base-model $(BASE_MODEL) \
		--corpus-path data/posttraining/malba_v6 \
		--final-model-path models/sft/formalizer_v4/final_model.pt \
		--experiment-name Formalizer_Finetuning_v4 \
		--checkpoint-interval 2500 \
		--max-iters $(if $(ITERS),$(ITERS),20000)

grpo-malba-v6:
	uv run --no-sync -m scripts.train_grpo \
		--sft-model $(if $(SFT_V4),$(SFT_V4),models/sft/formalizer_v4/final_model.pt) \
		--corpus-path data/posttraining/malba_v6 \
		--final-model-path models/grpo/formalizer_v6/final_model.pt \
		--experiment-name Formalizer_GRPO_v6 \
		--max-iters $(if $(ITERS),$(ITERS),5000)

# One-shot Malba-v6 pipeline: build dataset -> fresh SFT (v4) -> GRPO (v6)
train-malba-v6: prepare-malba-v6 sft-malba-v6 grpo-malba-v6

# --- Benchmark ---
# CHECKPOINT is required — any SFT or GRPO checkpoint .pt path. LIMIT and SAMPLES are optional.
run-benchmark:
ifndef CHECKPOINT
	$(error CHECKPOINT is required. Usage: make run-benchmark CHECKPOINT=models/grpo/formalizer_v5/best_model.pt [LIMIT=100] [SAMPLES=8])
endif
	uv run -m scripts.run_benchmark --checkpoint $(CHECKPOINT) $(if $(LIMIT),--limit $(LIMIT),) $(if $(SAMPLES),--num-samples $(SAMPLES),)

# --- Formalization Arena ---
# Runs local Formalizer checkpoints + open-weight HF baselines on the same holdout and logs to MLflow.
# Examples:
#   make run-arena                                        # full pass@1 arena on all 2000 rows
#   make run-arena SAMPLES=8 LIMIT=250                    # pass@8 on 250 holdout rows
#   make run-arena MODELS="malba-RL-v5 gemma_3_270m" LIMIT=20 # quick subset smoke test
run-arena:
	uv run -m scripts.run_arena $(if $(MODELS),--models $(MODELS),) $(if $(LIMIT),--limit $(LIMIT),) $(if $(SAMPLES),--num-samples $(SAMPLES),) $(if $(STRIP_ANSWER),--strip-answer,) $(if $(FOURBIT),--load-in-4bit,)

# --- Rust MCTS Extension (PyO3 + maturin) ---
build-mcts:
	uv run maturin develop --release --manifest-path rust/Cargo.toml

# --- Stage 2: Gemma-3-1B-Malba Dataset & MCTS-GRPO Training ---
prepare-gemma-dataset:
	uv run -m src.preprocessing.prepare_gemma_dataset

# Examples:
#   make train-gemma-mcts RUN=gemma_malba_v10_lr5e6 LR=5e-6          # full v10 run (32-group DAPO, pass@8 Malba-v6)
#   make train-gemma-mcts STEPS=2 GROUPS=0 PROBLEMS=2 EVAL_MAX=4 NO_MLFLOW=1  # quick GPU smoke test
train-gemma-mcts:
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --no-sync -m scripts.train_gemma_mcts \
		$(if $(RUN),--run-name $(RUN),) \
		$(if $(LR),--lr $(LR),) \
		$(if $(STEPS),--max-steps $(STEPS),) \
		$(if $(GROUPS),--target-groups $(GROUPS),) \
		$(if $(PROBLEMS),--problems-per-step $(PROBLEMS),) \
		$(if $(SAMPLES),--malba-samples $(SAMPLES),) \
		$(if $(EVAL_INT),--eval-interval $(EVAL_INT),) \
		$(if $(SAVE_INT),--save-interval $(SAVE_INT),) \
		$(if $(EVAL_MAX),--eval-max-problems $(EVAL_MAX),) \
		$(if $(NO_MLFLOW),--no-mlflow,)

# --- Stage 2 Blind Benchmark Evaluation (GSM8K, MATH-500, ENEM, FUVEST, UNICAMP) ---
# Examples:
#   make eval-stage2 BENCHMARKS="enem fuvest unicamp" ARMS="gemma_base_cot gemma_rl_cot gemma_base_mcts gemma_rl_mcts"
#   make eval-stage2 BENCHMARKS="gsm8k math500" ARMS="qwen25_math_1.5b qwen25_1.5b deepseek_r1_1.5b"
eval-stage2:
	uv run --no-sync -m scripts.eval_gemma_malba $(if $(ARMS),--arms $(ARMS),) $(if $(BENCHMARKS),--benchmarks $(BENCHMARKS),) $(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) $(if $(LIMIT),--limit $(LIMIT),) $(if $(NO_MLFLOW),--no-mlflow,)

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000