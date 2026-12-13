//! Thin PyO3 wrapper around the pure-Rust `mcts` engine.
//!
//! Only compiled when `--features python` (via `maturin`) is active, so `cargo test`
//! stays pure Rust with zero libpython linking.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::mcts::{
    GrpoGroup as RustGrpoGroup, MctsConfig as RustConfig, MctsTree as RustTree,
    Node as RustNode, NodeId, Trajectory as RustTrajectory, ValueTarget as RustValueTarget,
};

#[pyclass(name = "MctsConfig")]
#[derive(Clone)]
pub struct PyMctsConfig {
    inner: RustConfig,
}

#[pymethods]
impl PyMctsConfig {
    #[new]
    #[pyo3(signature = (c_init=1.25, c_base=19652.0, prior_temperature=1.0, fpu_penalty=0.1, virtual_loss=1, max_depth=8))]
    fn new(
        c_init: f64,
        c_base: f64,
        prior_temperature: f64,
        fpu_penalty: f64,
        virtual_loss: u32,
        max_depth: u32,
    ) -> PyResult<Self> {
        if prior_temperature <= 0.0 {
            return Err(PyValueError::new_err("prior_temperature must be > 0"));
        }
        if c_base <= 0.0 {
            return Err(PyValueError::new_err("c_base must be > 0"));
        }
        Ok(Self {
            inner: RustConfig {
                c_init,
                c_base,
                prior_temperature,
                fpu_penalty,
                virtual_loss,
                max_depth,
            },
        })
    }

    #[getter]
    fn c_init(&self) -> f64 { self.inner.c_init }
    #[getter]
    fn c_base(&self) -> f64 { self.inner.c_base }
    #[getter]
    fn prior_temperature(&self) -> f64 { self.inner.prior_temperature }
    #[getter]
    fn fpu_penalty(&self) -> f64 { self.inner.fpu_penalty }
    #[getter]
    fn virtual_loss(&self) -> u32 { self.inner.virtual_loss }
    #[getter]
    fn max_depth(&self) -> u32 { self.inner.max_depth }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "Node")]
#[derive(Clone)]
pub struct PyNode {
    #[pyo3(get)]
    id: NodeId,
    #[pyo3(get)]
    parent: Option<NodeId>,
    #[pyo3(get)]
    children: Vec<NodeId>,
    #[pyo3(get)]
    step_text: String,
    #[pyo3(get)]
    prior: f64,
    #[pyo3(get)]
    value_estimate: Option<f64>,
    #[pyo3(get)]
    visits: u32,
    #[pyo3(get)]
    value_sum: f64,
    #[pyo3(get)]
    in_flight: u32,
    #[pyo3(get)]
    is_terminal: bool,
    #[pyo3(get)]
    depth: u32,
    #[pyo3(get)]
    q_value: Option<f64>,
}

impl From<&RustNode> for PyNode {
    fn from(n: &RustNode) -> Self {
        Self {
            id: n.id,
            parent: n.parent,
            children: n.children.clone(),
            step_text: n.step_text.clone(),
            prior: n.prior,
            value_estimate: n.value_estimate,
            visits: n.visits,
            value_sum: n.value_sum,
            in_flight: n.in_flight,
            is_terminal: n.is_terminal,
            depth: n.depth,
            q_value: n.q_value(),
        }
    }
}

#[pymethods]
impl PyNode {
    fn __repr__(&self) -> String {
        format!(
            "Node(id={}, depth={}, visits={}, q={:?}, in_flight={}, terminal={})",
            self.id, self.depth, self.visits, self.q_value, self.in_flight, self.is_terminal
        )
    }
}

#[pyclass(name = "Trajectory")]
#[derive(Clone)]
pub struct PyTrajectory {
    #[pyo3(get)]
    leaf_id: NodeId,
    #[pyo3(get)]
    steps: Vec<String>,
    #[pyo3(get)]
    q_value: f64,
    #[pyo3(get)]
    visits: u32,
}

impl From<RustTrajectory> for PyTrajectory {
    fn from(t: RustTrajectory) -> Self {
        Self {
            leaf_id: t.leaf_id,
            steps: t.steps,
            q_value: t.q_value,
            visits: t.visits,
        }
    }
}

#[pyclass(name = "ValueTarget")]
#[derive(Clone)]
pub struct PyValueTarget {
    #[pyo3(get)]
    node_id: NodeId,
    #[pyo3(get)]
    path_steps: Vec<String>,
    #[pyo3(get)]
    q_value: f64,
    #[pyo3(get)]
    visits: u32,
    #[pyo3(get)]
    value_estimate: Option<f64>,
}

impl From<RustValueTarget> for PyValueTarget {
    fn from(t: RustValueTarget) -> Self {
        Self {
            node_id: t.node_id,
            path_steps: t.path_steps,
            q_value: t.q_value,
            visits: t.visits,
            value_estimate: t.value_estimate,
        }
    }
}

#[pyclass(name = "GrpoGroup")]
#[derive(Clone)]
pub struct PyGrpoGroup {
    #[pyo3(get)]
    parent_id: NodeId,
    #[pyo3(get)]
    prefix_steps: Vec<String>,
    #[pyo3(get)]
    candidate_steps: Vec<String>,
    #[pyo3(get)]
    q_values: Vec<f64>,
    #[pyo3(get)]
    visits: Vec<u32>,
}

impl From<RustGrpoGroup> for PyGrpoGroup {
    fn from(g: RustGrpoGroup) -> Self {
        Self {
            parent_id: g.parent_id,
            prefix_steps: g.prefix_steps,
            candidate_steps: g.candidate_steps,
            q_values: g.q_values,
            visits: g.visits,
        }
    }
}

#[pyclass(name = "MctsTree")]
pub struct PyMctsTree {
    inner: RustTree,
}

impl PyMctsTree {
    fn check_node_id(&self, node_id: NodeId) -> PyResult<()> {
        if node_id >= self.inner.len() {
            return Err(PyIndexError::new_err(format!(
                "node_id {node_id} out of range (tree has {} nodes)",
                self.inner.len()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyMctsTree {
    #[new]
    #[pyo3(signature = (problem, config=None))]
    fn new(problem: String, config: Option<PyMctsConfig>) -> Self {
        let cfg = config.map(|c| c.inner).unwrap_or_default();
        Self {
            inner: RustTree::new(problem, cfg),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn node(&self, node_id: NodeId) -> PyResult<PyNode> {
        self.check_node_id(node_id)?;
        Ok(PyNode::from(self.inner.node(node_id)))
    }

    fn select_leaf(&self) -> NodeId {
        self.inner.select_leaf()
    }

    fn select_batch(&mut self, batch_size: usize) -> Vec<NodeId> {
        self.inner.select_batch(batch_size)
    }

    fn apply_virtual_loss(&mut self, leaf_id: NodeId) -> PyResult<()> {
        self.check_node_id(leaf_id)?;
        self.inner.apply_virtual_loss(leaf_id);
        Ok(())
    }

    fn revert_virtual_loss(&mut self, leaf_id: NodeId) -> PyResult<()> {
        self.check_node_id(leaf_id)?;
        self.inner.revert_virtual_loss(leaf_id);
        Ok(())
    }

    #[pyo3(signature = (parent_id, steps, priors, terminals, value_estimate=None))]
    fn expand(
        &mut self,
        parent_id: NodeId,
        steps: Vec<String>,
        priors: Vec<f64>,
        terminals: Vec<bool>,
        value_estimate: Option<f64>,
    ) -> PyResult<Vec<NodeId>> {
        self.check_node_id(parent_id)?;
        if steps.len() != priors.len() || steps.len() != terminals.len() {
            return Err(PyValueError::new_err(
                "steps, priors, and terminals must have the same length",
            ));
        }
        if self.inner.node(parent_id).is_terminal {
            return Err(PyValueError::new_err(format!(
                "cannot expand terminal node {parent_id}"
            )));
        }
        if self.inner.node(parent_id).is_expanded() {
            return Err(PyValueError::new_err(format!(
                "node {parent_id} is already expanded"
            )));
        }
        Ok(self.inner.expand(parent_id, steps, priors, terminals, value_estimate))
    }

    fn backpropagate(&mut self, leaf_id: NodeId, value: f64) -> PyResult<()> {
        self.check_node_id(leaf_id)?;
        self.inner.backpropagate(leaf_id, value);
        Ok(())
    }

    fn get_path_ids(&self, node_id: NodeId) -> PyResult<Vec<NodeId>> {
        self.check_node_id(node_id)?;
        Ok(self.inner.get_path_ids(node_id))
    }

    fn get_path_steps(&self, node_id: NodeId) -> PyResult<Vec<String>> {
        self.check_node_id(node_id)?;
        Ok(self.inner.get_path_steps(node_id))
    }

    #[pyo3(signature = (node_id, sep="\n"))]
    fn get_solution_text(&self, node_id: NodeId, sep: &str) -> PyResult<String> {
        self.check_node_id(node_id)?;
        Ok(self.inner.get_solution_text(node_id, sep))
    }

    fn best_terminal_path(&self) -> Option<PyTrajectory> {
        self.inner.best_terminal_path().map(PyTrajectory::from)
    }

    #[pyo3(signature = (min_visits=1))]
    fn export_value_targets(&self, min_visits: u32) -> Vec<PyValueTarget> {
        self.inner
            .export_value_targets(min_visits)
            .into_iter()
            .map(PyValueTarget::from)
            .collect()
    }

    #[pyo3(signature = (min_visits=1, min_q_std=1e-4))]
    fn export_grpo_groups(&self, min_visits: u32, min_q_std: f64) -> Vec<PyGrpoGroup> {
        self.inner
            .export_grpo_groups(min_visits, min_q_std)
            .into_iter()
            .map(PyGrpoGroup::from)
            .collect()
    }
}

#[pymodule]
fn malba_mcts(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMctsConfig>()?;
    m.add_class::<PyNode>()?;
    m.add_class::<PyTrajectory>()?;
    m.add_class::<PyValueTarget>()?;
    m.add_class::<PyGrpoGroup>()?;
    m.add_class::<PyMctsTree>()?;
    Ok(())
}
