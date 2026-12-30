// Copyright 2026 Albert Nieto
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The union-find decoder: algorithm 1 of Delfosse and Nickerson (arXiv:1709.06218) with
//! weighted growth (section 5), then the peeling decoder.
//!
//! Only the cluster with the smallest boundary grows, which raises the threshold. Among
//! equals the one that grew least goes first, so that all get their turn.

use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

struct Graph {
    edges: Vec<(usize, usize)>,
    /// The edges at vertex `v` are `around[first[v]..first[v + 1]]`.
    first: Vec<usize>,
    around: Vec<usize>,
    /// Vertices from this one on are open ends.
    open: usize,
}

impl Graph {
    fn new(edges: Vec<(usize, usize)>, vertices: usize, open: usize) -> Self {
        let mut lists = vec![Vec::new(); vertices];
        for (number, &(u, v)) in edges.iter().enumerate() {
            lists[u].push(number);
            lists[v].push(number);
        }
        let mut first = vec![0];
        for list in &lists {
            first.push(first[first.len() - 1] + list.len());
        }
        Self {
            edges,
            first,
            around: lists.concat(),
            open,
        }
    }

    fn vertices(&self) -> usize {
        self.first.len() - 1
    }

    fn at(&self, v: usize) -> &[usize] {
        &self.around[self.first[v]..self.first[v + 1]]
    }
}

#[derive(Clone, Default)]
struct Cluster {
    /// Empty: not a cluster, or merged into another one.
    members: Vec<usize>,
    odd: bool,
    open: bool,
    /// Vertices with an edge that can still grow.
    boundary: usize,
    turns: usize,
}

struct Clusters<'a> {
    graph: &'a Graph,
    parent: Vec<usize>,
    clusters: Vec<Cluster>,
    known: Vec<bool>,
    defect: Vec<bool>,
    /// Half-edges that are covered.
    growth: Vec<u8>,
}

impl Clusters<'_> {
    fn find(&mut self, mut v: usize) -> usize {
        while self.parent[v] != v {
            self.parent[v] = self.parent[self.parent[v]];
            v = self.parent[v];
        }
        v
    }

    fn add(&mut self, v: usize) -> usize {
        if !self.known[v] {
            self.known[v] = true;
            let cluster = &mut self.clusters[v];
            cluster.members.push(v);
            cluster.odd = self.defect[v];
            cluster.open = v >= self.graph.open;
        }
        self.find(v)
    }

    fn union(&mut self, edge: usize) {
        let (u, v) = self.graph.edges[edge];
        let (mut a, mut b) = (self.add(u), self.add(v));
        if a == b {
            return;
        }
        if self.clusters[a].members.len() < self.clusters[b].members.len() {
            (a, b) = (b, a);
        }
        self.parent[b] = a;
        let gone = std::mem::take(&mut self.clusters[b]);
        let stays = &mut self.clusters[a];
        stays.members.extend(gone.members);
        stays.odd ^= gone.odd;
        stays.open |= gone.open;
        // `turns` is kept for each root, and that of `b` is not needed again.
    }

    /// Only the cluster that grew has other covered edges than before.
    fn measure(&mut self, root: usize) {
        let open = |v: &&usize| self.graph.at(**v).iter().any(|&e| self.growth[e] < 2);
        self.clusters[root].boundary = self.clusters[root].members.iter().filter(open).count();
    }

    fn grow(&mut self) {
        let vertices = self.graph.vertices();
        let mut active: Vec<usize> = (0..vertices).filter(|&v| self.known[v]).collect();
        active.retain(|&v| self.parent[v] == v);
        active
            .clone()
            .into_iter()
            .for_each(|root| self.measure(root));
        loop {
            active.retain(|&r| {
                let c = &self.clusters[r];
                self.parent[r] == r && c.odd && !c.open
            });
            let least = |&&r: &&usize| (self.clusters[r].boundary, self.clusters[r].turns, r);
            let Some(&root) = active.iter().min_by_key(least) else {
                return;
            };
            self.clusters[root].turns += 1;
            let mut fused = Vec::new();
            for k in 0..self.clusters[root].members.len() {
                let v = self.clusters[root].members[k];
                for &e in self.graph.at(v) {
                    if self.growth[e] < 2 {
                        self.growth[e] += 1;
                        if self.growth[e] == 2 {
                            fused.push(e);
                        }
                    }
                }
            }
            fused.iter().for_each(|&e| self.union(e));
            let root = self.find(root);
            self.measure(root);
            if !active.contains(&root) {
                active.push(root); // it was even, and is odd now
            }
        }
    }

    /// A spanning forest of the covered edges, taken apart from its leaves.
    fn peel(&self) -> Vec<usize> {
        let mut seen = vec![false; self.graph.vertices()];
        let mut order = Vec::new(); // (vertex, its parent, edge)
        let open = self.graph.open;
        let mut queue = Vec::new();
        for start in (open..self.graph.vertices()).chain(0..open) {
            if seen[start] || !self.known[start] {
                continue;
            }
            seen[start] = true;
            queue.clear();
            queue.push(start);
            let mut next = 0;
            while next < queue.len() {
                let v = queue[next];
                next += 1;
                for &e in self.graph.at(v).iter().filter(|&&e| self.growth[e] == 2) {
                    let (a, b) = self.graph.edges[e];
                    let other = if a == v { b } else { a };
                    if !seen[other] {
                        seen[other] = true;
                        queue.push(other);
                        order.push((other, v, e));
                    }
                }
            }
        }
        let mut marked = self.defect.clone();
        let mut chosen = Vec::new();
        for (v, above, e) in order.into_iter().rev() {
            if marked[v] {
                chosen.push(e);
                marked[above] ^= true;
            }
        }
        chosen
    }
}

fn decode(graph: &Graph, defects: &[bool], erased: &[usize]) -> Vec<usize> {
    let vertices = graph.vertices();
    let mut defect = vec![false; vertices];
    defect[..defects.len()].copy_from_slice(defects);
    let mut state = Clusters {
        graph,
        parent: (0..vertices).collect(),
        clusters: vec![Cluster::default(); vertices],
        known: vec![false; vertices],
        defect,
        growth: vec![0; graph.edges.len()],
    };
    for &e in erased {
        state.growth[e] = 2;
        state.union(e);
    }
    for v in (0..defects.len()).filter(|&v| defects[v]) {
        state.add(v);
    }
    state.grow();
    state.peel()
}

/// The qubits to flip, for each row of `defects`.
///
/// `edges` has the rows `(u, v, qubit)`, with qubit -1 for a wrong measurement;
/// `defects` has shape `(cases, first open end)`. Returns shape `(cases, n_qubits)`.
#[pyfunction]
pub fn union_find<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    vertices: usize,
    n_qubits: usize,
    defects: PyReadonlyArray2<'py, bool>,
    erased: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let bad = || PyValueError::new_err("the decoding graph does not fit");
    let [cases, open] = [defects.shape()[0], defects.shape()[1]];
    if edges.shape()[1] != 3 || open > vertices || open == 0 {
        return Err(bad());
    }
    let mut ends = Vec::new();
    let mut qubits = Vec::new();
    for row in edges.as_slice()?.as_chunks::<3>().0 {
        let end = |v: i64| {
            usize::try_from(v)
                .ok()
                .filter(|&v| v < vertices)
                .ok_or_else(bad)
        };
        ends.push((end(row[0])?, end(row[1])?));
        let qubit = usize::try_from(row[2]).ok();
        if qubit.is_some_and(|q| q >= n_qubits) {
            return Err(bad());
        }
        qubits.push(qubit);
    }
    let edge = |&e: &i64| {
        usize::try_from(e)
            .ok()
            .filter(|&e| e < ends.len())
            .ok_or_else(bad)
    };
    let erased: Vec<usize> = erased
        .as_slice()?
        .iter()
        .map(edge)
        .collect::<PyResult<_>>()?;
    let graph = Graph::new(ends, vertices, open);
    let defects = defects.as_slice()?;
    let mut out = vec![0i64; cases * n_qubits];
    py.detach(|| {
        let one = |(out, defects): (&mut [i64], &[bool])| {
            for e in decode(&graph, defects, &erased) {
                if let Some(q) = qubits[e] {
                    out[q] ^= 1;
                }
            }
        };
        if cases == 1 {
            one((&mut out, defects));
        } else if n_qubits > 0 {
            let rows = out.par_chunks_exact_mut(n_qubits);
            rows.zip(defects.par_chunks_exact(open))
                .with_min_len(16)
                .for_each(one);
        }
    });
    PyArray1::from_vec(py, out).reshape([cases, n_qubits])
}
