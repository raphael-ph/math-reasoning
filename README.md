# math-reasoning

My master's thesis on neuro-symbolic mathematical reasoning at ~1B parameter scale:

1. **Stage 1 — `Malba-178M` (Formalizer):** A 178M-parameter Transformer trained from scratch (pretraining → SFT → GRPO with AST + metamorphic input-perturbation anti-reward-hacking) that translates informal natural-language math solutions into executable `SymPy` code (`4.5 ms` TTFT, `285 tok/s` with fused QKV attention + KV-cache).
2. **Stage 2 — `Gemma-3-1B-Malba` (Solver):** Aligning `google/gemma-3-1b-it` via MCTS-GRPO guided by `Malba-178M` + `SymPy` verification, driven by a native Rust MCTS engine (`rust/`, crate `malba_mcts`).

---

## Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **Rust toolchain** (`rustc` / `cargo`, edition 2024) — install via [`rustup`](https://rustup.rs/):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- **Hugging Face access** (only needed for gated Gemma 3 models): accept the license on Hugging Face and run `uv run huggingface-cli login`.

---

## Setup & Building the Rust MCTS Extension (`malba_mcts`)

The MCTS engine lives in [`rust/`](rust/) and is compiled into a native Python extension via **PyO3 + maturin**.

```bash
# 1. Sync Python dependencies
uv sync
uv pip install maturin

# 2. Compile and install the Rust `malba_mcts` extension into `.venv`
make build-mcts
```

*(Whenever you pull changes to `rust/` — or switch machines between macOS and Linux — re-run `make build-mcts` so the native `.so`/`.dylib` matches your platform.)*

---

## Running Tests

```bash
# Pure-Rust MCTS unit tests (no Python linking required)
cargo test --manifest-path rust/Cargo.toml

# Python unit & PyO3 integration tests (requires `make build-mcts` first)
make test
```

---

## Common Commands

```bash
# Formalization Arena (local Malba checkpoints vs. open HF models, logged to MLflow)
make run-arena

# Arena smoke test or pass@8 subset
make run-arena MODELS="malba-RL-v5 gemma_3_270m gemma_3_1b" LIMIT=10
make run-arena SAMPLES=8 LIMIT=250

# Launch MLflow UI
make mlflow-ui
```

See [`research/DECISION_LOG.md`](research/DECISION_LOG.md) for the chronological record of experiments, ablations, and design decisions, and [`research/MCTS_ARCHITECTURE.md`](research/MCTS_ARCHITECTURE.md) for the batched virtual-loss MCTS diagram.
