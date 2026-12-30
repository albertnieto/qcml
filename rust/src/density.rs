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

//! Gates and errors on a density matrix, `rho -> sum K rho K^dagger`.
//!
//! The Kraus matrices of one step become a single matrix `S = sum K (x) conj(K)` on the
//! row bits and the column bits of its qubits. Steps on one qubit that follow each other
//! are multiplied first, so that a gate and its errors cost one pass over the numbers.

use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::apply::{C, ZERO, apply};

/// `S` has `16^k` numbers; with more qubits each `K` is applied alone.
const LARGEST_S: usize = 3;

struct Step {
    kraus: Vec<C>,
    qubits: Vec<usize>,
}

struct Density<'a> {
    n: usize,
    start: &'a [C],
    /// The present state, unless nothing happened yet, and memory for the next one.
    now: Vec<C>,
    next: Vec<C>,
    changed: bool,
    /// For each qubit, steps that still have to be applied.
    waiting: Vec<Option<Vec<C>>>,
}

impl Density<'_> {
    fn apply(&mut self, places: &[usize], matrix: &[C]) {
        let len = self.start.len();
        self.next.resize(len, ZERO);
        let x = if self.changed { &self.now } else { self.start };
        apply(x, &mut self.next, 2 * self.n, places, matrix);
        std::mem::swap(&mut self.now, &mut self.next);
        self.changed = true;
    }

    /// Places of the row bits, then of the column bits.
    fn places(&self, qubits: &[usize]) -> Vec<usize> {
        let columns = qubits.iter().map(|q| self.n - 1 - q);
        columns.clone().map(|p| p + self.n).chain(columns).collect()
    }

    fn finish(&mut self, qubit: usize) {
        if let Some(matrix) = self.waiting[qubit].take() {
            self.apply(&self.places(&[qubit]), &matrix);
        }
    }

    fn step(&mut self, step: &Step) {
        let k = step.qubits.len();
        let size = 1 << k;
        if let [qubit] = step.qubits[..] {
            let new = together(&step.kraus, size);
            let old = self.waiting[qubit].take();
            self.waiting[qubit] = Some(old.map_or(new.clone(), |old| times(&new, &old, 4)));
            return;
        }
        for &q in &step.qubits {
            self.finish(q);
        }
        let places = self.places(&step.qubits);
        let filled = |m: &[C]| m.iter().filter(|v| **v != ZERO).count();
        // Work for each number of rho: together filled(S) / 4^k, alone 2 filled(K) / 2^k.
        let alone = 2 * size * filled(&step.kraus);
        if k <= LARGEST_S {
            let whole = together(&step.kraus, size);
            if filled(&whole) <= alone {
                return self.apply(&places, &whole);
            }
        }
        let x = if self.changed {
            std::mem::take(&mut self.now)
        } else {
            self.start.to_vec()
        };
        let mut sum = vec![ZERO; x.len()];
        let mut half = vec![ZERO; x.len()];
        for matrix in step.kraus.chunks_exact(size * size) {
            let conjugate: Vec<C> = matrix.iter().map(|v| v.conj()).collect();
            apply(&x, &mut half, 2 * self.n, &places[..k], matrix);
            self.next.resize(x.len(), ZERO);
            apply(&half, &mut self.next, 2 * self.n, &places[k..], &conjugate);
            sum.iter_mut().zip(&self.next).for_each(|(s, v)| *s += v);
        }
        self.now = sum;
        self.changed = true;
    }
}

/// `sum K (x) conj(K)` for matrices of `size` rows that lie one after another.
pub(crate) fn together(kraus: &[C], size: usize) -> Vec<C> {
    let side = size * size;
    let mut out = vec![ZERO; side * side];
    for matrix in kraus.chunks_exact(side) {
        for (i, a) in matrix.iter().enumerate().filter(|(_, a)| **a != ZERO) {
            for (j, b) in matrix.iter().enumerate() {
                let (row, from) = (i / size * size + j / size, i % size * size + j % size);
                out[row * side + from] += a * b.conj();
            }
        }
    }
    out
}

fn times(a: &[C], b: &[C], size: usize) -> Vec<C> {
    let entry = |i: usize| -> C {
        (0..size)
            .map(|k| a[i / size * size + k] * b[k * size + i % size])
            .sum()
    };
    (0..size * size).map(entry).collect()
}

/// All `channels`, each a pair of Kraus matrices and qubits, one after another.
///
/// `rho` has shape `(2^n, 2^n)` with qubit 0 as the most significant bit, and the
/// matrices of a channel shape `(number, 2^k, 2^k)` with its first qubit as that bit.
#[pyfunction]
pub fn apply_channels<'py>(
    py: Python<'py>,
    rho: PyReadonlyArray2<'py, C>,
    channels: Vec<(PyReadonlyArray3<'py, C>, Vec<usize>)>,
) -> PyResult<Bound<'py, PyArray2<C>>> {
    let dim = rho.shape()[0];
    if !dim.is_power_of_two() || rho.shape()[1] != dim {
        return Err(PyValueError::new_err("rho must have shape (2**n, 2**n)"));
    }
    let n = dim.trailing_zeros() as usize;
    let mut steps = Vec::with_capacity(channels.len());
    for (kraus, qubits) in &channels {
        let different = (1..qubits.len()).all(|k| !qubits[..k].contains(&qubits[k]));
        if qubits.is_empty() || !different || qubits.iter().any(|&q| q >= n) {
            return Err(PyValueError::new_err(
                "qubits must be different and below n",
            ));
        }
        let size = 1usize << qubits.len();
        if kraus.shape()[1..] != [size, size] {
            return Err(PyValueError::new_err(
                "a Kraus matrix has shape (2**k, 2**k)",
            ));
        }
        steps.push(Step {
            kraus: kraus.as_slice()?.to_vec(),
            qubits: qubits.clone(),
        });
    }
    let start = rho.as_slice()?;
    let out = py.detach(|| {
        let (now, next) = (Vec::new(), Vec::new());
        let waiting = vec![None; n];
        let mut state = Density {
            n,
            start,
            now,
            next,
            changed: false,
            waiting,
        };
        steps.iter().for_each(|step| state.step(step));
        (0..n).for_each(|q| state.finish(q));
        if state.changed {
            state.now
        } else {
            start.to_vec()
        }
    });
    PyArray1::from_vec(py, out).reshape([dim, dim])
}
