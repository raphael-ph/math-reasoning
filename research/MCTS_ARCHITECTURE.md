# Batched Virtual-Loss MCTS Architecture (`Gemma-3-1B-Malba`)

Single-diagram overview of how the Rust `MctsTree` arena (`select_batch` + `in_flight` virtual loss) coordinates with batched GPU inference (`Gemma-3-1B` + `Malba-RL-v5` + SymPy).

```mermaid
flowchart TD
    subgraph RUST_SEL["1. Rust CPU: select_batch(B) — Virtual-Loss Selection"]
        direction TB
        ROOT["Root (id=0): Problem\nN=4, W=2.0, in_flight=2"]
        N1["Node 1: Step 1a\nN=2, W=1.0, in_flight=1\nQ_eff = 1.0/(2+1) = 0.33 (penalized!)"]
        N2["Node 2: Step 1b\nN=2, W=1.0, in_flight=1\nQ_eff = 1.0/(2+1) = 0.33"]
        L3["Leaf 3 (Pick #1)\nin_flight=1"]
        L4["Leaf 4 (Pick #3)\nin_flight=1"]
        L5["Leaf 5 (Pick #2)\nin_flight=1"]
        L6["Leaf 6 (unselected)"]

        ROOT --> N1
        ROOT --> N2
        N1 --> L3
        N1 --> L4
        N2 --> L5
        N2 --> L6

        VL_NOTE["Virtual-Loss Loop (repeats B times):\n1. Walk root -> leaf maximizing PUCT(Q_eff, U_eff)\n2. Stop early if leaf already in batch\n3. Apply in_flight += 1 along leaf -> root\n   so next pick steers to a DIFFERENT branch"]
    end

    subgraph PY_GPU["2. Python GPU: Single Batched Forward Pass (RTX 5070 Ti)"]
        direction TB
        BATCH["Batch of B Distinct Leaves\n[Leaf 3, Leaf 5, Leaf 4, ...]"]
        SPLIT{"Leaf is terminal?\n(Final Answer or max_depth)"}
        GEMMA["Batched Gemma-3-1B\n- Sample K candidate next steps + priors\n- Predict Value Head V_theta(s) in [0, 1]"]
        MALBA["Batched Malba-RL-v5 (4.5ms TTFT)\n- Join root + path steps\n- Formalize to SymPy -> SympyRewardFn\n- AST + perturbation -> z in {0.0, 1.0}"]

        BATCH --> SPLIT
        SPLIT -->|"No (non-terminal)"| GEMMA
        SPLIT -->|"Yes (terminal)"| MALBA
    end

    subgraph RUST_BP["3. Rust CPU: expand() + backpropagate()"]
        direction TB
        EXP["expand(leaf_id, steps, priors, terminals, V_theta)\nAttach K new children in flat Vec<Node>"]
        BP["backpropagate(leaf_id, value)\nWalk leaf -> root:\n- in_flight -= 1 (clears virtual loss!)\n- visits += 1\n- value_sum += value (V_theta or SymPy z)"]
        CLEAN["Tree Updated\nAll in_flight == 0 (zero permanent bias)\nEmpirical Q(s) = W(s) / N(s)"]

        EXP --> BP --> CLEAN
    end

    RUST_SEL -->|"B leaf IDs + step paths"| PY_GPU
    GEMMA -->|"K children + V_theta"| EXP
    MALBA -->|"verified reward z"| BP
    CLEAN -->|"Next MCTS batch iteration"| RUST_SEL
```
