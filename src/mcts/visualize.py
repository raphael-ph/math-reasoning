"""MCTS tree serialization and Mermaid visualization for traceability and thesis figures.

Reads the flat node arena exposed by the native Rust `malba_mcts.MctsTree` (`tree.node(i)`)
into Pydantic schemas that can be saved as MLflow JSON artifacts and rendered as Mermaid
`flowchart TD` diagrams (or later plotted with Graphviz/Matplotlib).
"""
from pathlib import Path
from typing import List, Optional, Set, Union

from pydantic import BaseModel, Field

from .search import SearchResult


class SerializedNode(BaseModel):
    id: int
    parent: Optional[int] = None
    children: List[int] = Field(default_factory=list)
    depth: int
    step_text: str
    prior: float
    value_estimate: Optional[float] = None
    visits: int
    value_sum: float
    q_value: Optional[float] = None
    is_terminal: bool


class SerializedTree(BaseModel):
    problem_id: Optional[str] = None
    question: str
    expected_answer: Optional[float] = None
    num_nodes: int
    best_path_ids: List[int] = Field(default_factory=list)
    best_q_value: Optional[float] = None
    n_expansions: int = 0
    n_terminal_verifications: int = 0
    n_verified_correct: int = 0
    rollout_tokens: int = 0
    nodes: List[SerializedNode] = Field(default_factory=list)


def serialize_search_result(
    result: SearchResult,
    question: str,
    expected_answer: Optional[float] = None,
    problem_id: Optional[str] = None,
) -> SerializedTree:
    """Snapshots every node in `result.tree` into a JSON-serializable `SerializedTree`."""
    tree = result.tree
    num_nodes = len(tree)
    nodes: List[SerializedNode] = []
    for node_id in range(num_nodes):
        n = tree.node(node_id)
        nodes.append(
            SerializedNode(
                id=n.id,
                parent=n.parent,
                children=list(n.children),
                depth=n.depth,
                step_text=n.step_text,
                prior=float(n.prior),
                value_estimate=None if n.value_estimate is None else float(n.value_estimate),
                visits=int(n.visits),
                value_sum=float(n.value_sum),
                q_value=None if n.q_value is None else float(n.q_value),
                is_terminal=bool(n.is_terminal),
            )
        )

    best_path_ids: List[int] = []
    best_q_value: Optional[float] = None
    if result.best_trajectory is not None:
        best_path_ids = list(tree.get_path_ids(result.best_trajectory.leaf_id))
        best_q_value = float(result.best_trajectory.q_value)

    return SerializedTree(
        problem_id=problem_id,
        question=question,
        expected_answer=expected_answer,
        num_nodes=num_nodes,
        best_path_ids=best_path_ids,
        best_q_value=best_q_value,
        n_expansions=result.n_expansions,
        n_terminal_verifications=result.n_terminal_verifications,
        n_verified_correct=result.n_verified_correct,
        rollout_tokens=result.rollout_tokens,
        nodes=nodes,
    )


def _sanitize_mermaid_text(text: str, max_chars: int) -> str:
    """Collapses whitespace, strips Mermaid-breaking chars, and truncates."""
    clean = " ".join(text.split())
    for ch in ('"', "`", "[", "]", "{", "}", "<", ">"):
        clean = clean.replace(ch, "")
    if len(clean) > max_chars:
        clean = clean[: max_chars - 3].rstrip() + "..."
    return clean


def tree_to_mermaid(tree_dump: SerializedTree, max_label_chars: int = 48) -> str:
    """Converts a `SerializedTree` into a Mermaid `flowchart TD` diagram."""
    best_set: Set[int] = set(tree_dump.best_path_ids)
    best_edges = {
        (tree_dump.best_path_ids[i], tree_dump.best_path_ids[i + 1])
        for i in range(len(tree_dump.best_path_ids) - 1)
    }

    lines: List[str] = ["flowchart TD"]

    for n in tree_dump.nodes:
        prefix = "ROOT" if n.parent is None else (f"T#{n.id}" if n.is_terminal else f"#{n.id}")
        snippet = _sanitize_mermaid_text(n.step_text, max_label_chars)
        q_str = f"{n.q_value:.2f}" if n.q_value is not None else "-"
        stats = f"N={n.visits} Q={q_str} pi={n.prior:.2f}"
        if n.value_estimate is not None:
            stats += f" V={n.value_estimate:.2f}"
        label = f"{prefix}: {snippet}\\n{stats}"
        lines.append(f'    n{n.id}["{label}"]')

    for n in tree_dump.nodes:
        for cid in n.children:
            arrow = "==>" if (n.id, cid) in best_edges else "-->"
            lines.append(f"    n{n.id} {arrow} n{cid}")

    lines.append("    classDef bestPath fill:#d4edda,stroke:#28a745,stroke-width:2px,color:#155724")
    lines.append("    classDef terminalFail fill:#f8d7da,stroke:#dc3545,color:#721c24")
    lines.append("    classDef unvisited fill:#f1f3f5,stroke:#adb5bd,stroke-dasharray: 3 3,color:#495057")

    for n in tree_dump.nodes:
        if n.id in best_set:
            lines.append(f"    class n{n.id} bestPath")
        elif n.is_terminal and n.q_value is not None and n.q_value <= 0.0:
            lines.append(f"    class n{n.id} terminalFail")
        elif n.visits == 0:
            lines.append(f"    class n{n.id} unvisited")

    return "\n".join(lines)


def save_tree_json(tree_dump: SerializedTree, path: Union[str, Path]) -> None:
    """Writes a `SerializedTree` to a UTF-8 JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tree_dump.model_dump_json(indent=2), encoding="utf-8")


def load_tree_json(path: Union[str, Path]) -> SerializedTree:
    """Loads a `SerializedTree` back from JSON."""
    return SerializedTree.model_validate_json(Path(path).read_text(encoding="utf-8"))
