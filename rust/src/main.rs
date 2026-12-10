//! Tiny CLI demo of Increment 1: watch PUCT explore a misleading high-prior branch
//! and then converge onto the verified winning branch.

use malba_mcts::{MctsConfig, MctsTree};

fn main() {
    let mut tree = MctsTree::new("Problem: 3 * 6 + 2 = ?", MctsConfig::default());

    let children = tree.expand(
        0,
        vec![
            "Step 1a: 3 + 6 = 9 (high prior, wrong!)".into(),
            "Step 1b: 3 * 6 = 18 (lower prior, right!)".into(),
        ],
        vec![0.75, 0.25],
        vec![true, true],
        Some(0.5),
    );
    let (bad, good) = (children[0], children[1]);

    for iter in 1..=10 {
        let leaf = tree.select_leaf();
        let reward = if leaf == good { 1.0 } else { 0.0 };
        tree.backpropagate(leaf, reward);
        println!(
            "iter {:2}: picked node {} (reward={:.1}) | bad: N={} Q={:.2} | good: N={} Q={:.2}",
            iter,
            leaf,
            reward,
            tree.node(bad).visits,
            tree.node(bad).q_value().unwrap_or(0.0),
            tree.node(good).visits,
            tree.node(good).q_value().unwrap_or(0.0),
        );
    }
}
