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

//! `rho -> sum K rho K^dagger` with three levels per qubit, for noise with leakage.
//!
//! `rho`, read row by row, has `2n` digits in base 3. A matrix on some qubits acts on
//! their row digits, and its conjugate on their column digits.

use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::apply::{C, ZERO};
use crate::density::together;

/// The one matrix has `81^k` numbers.
const LARGEST_WHOLE: usize = 2;

/// `out += M x`, where `M` acts on the digits with these `strides`, the first of them the
/// most significant digit of its index.
fn add_product(x: &[C], out: &mut [C], strides: &[usize], matrix: &[C]) {
    // Where each index of the matrix lies, relative to all its digits being 0.
    let offsets = strides.iter().fold(vec![0], |before: Vec<usize>, &stride| {
        let three = |o: usize| [o, o + stride, o + 2 * stride];
        before.into_iter().flat_map(three).collect()
    });
    let rows: Vec<Vec<(usize, C)>> = matrix
        .chunks_exact(offsets.len())
        .map(|line| {
            let used = line.iter().zip(&offsets).filter(|(f, _)| **f != ZERO);
            used.map(|(&factor, &from)| (from, factor)).collect()
        })
        .collect();
    let mut ascending = strides.to_vec();
    ascending.sort_unstable();
    for number in 0..x.len() / offsets.len() {
        // The index whose digits at the strides are 0 and whose others spell `number`.
        let start = ascending.iter().fold(number, |i, &s| i / s * s * 3 + i % s);
        for (row, &to) in rows.iter().zip(&offsets) {
            let terms = row.iter().map(|&(from, factor)| factor * x[start + from]);
            out[start + to] += terms.fold(ZERO, |a, b| a + b);
        }
    }
}

/// `rho` is flat, of `9^n` numbers, with qubit 0 as the most significant digit, and
/// `kraus` has shape `(number, 3^k, 3^k)` with the first of `qubits` as that digit.
#[pyfunction]
pub fn apply_qutrit_channel<'py>(
    py: Python<'py>,
    rho: PyReadonlyArray1<'py, C>,
    kraus: PyReadonlyArray3<'py, C>,
    qubits: Vec<usize>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let x = rho.as_slice()?;
    let n = (0..20).find(|&n| 9usize.pow(n) >= x.len()).unwrap_or(20);
    if x.len() != 9usize.pow(n) {
        return Err(PyValueError::new_err("rho has 9**n numbers"));
    }
    let n = n as usize;
    let different = (1..qubits.len()).all(|k| !qubits[..k].contains(&qubits[k]));
    if qubits.is_empty() || !different || qubits.iter().any(|&q| q >= n) {
        return Err(PyValueError::new_err(
            "qubits must be different and below n",
        ));
    }
    let size = 3usize.pow(qubits.len() as u32);
    if kraus.shape()[1..] != [size, size] {
        return Err(PyValueError::new_err(
            "a Kraus matrix has shape (3**k, 3**k)",
        ));
    }
    let entries = kraus.as_slice()?;
    let stride = |digit: usize| 3usize.pow(digit as u32);
    let rows: Vec<usize> = qubits.iter().map(|q| stride(2 * n - 1 - q)).collect();
    let columns: Vec<usize> = qubits.iter().map(|q| stride(n - 1 - q)).collect();
    // One matrix on row and column digits, if it has fewer numbers to add up than the
    // matrices one after another.
    let filled = |m: &[C]| m.iter().filter(|v| **v != ZERO).count();
    let out = py.detach(|| {
        if qubits.len() <= LARGEST_WHOLE {
            let whole = together(entries, size);
            if filled(&whole) <= 2 * size * filled(entries) {
                let both: Vec<usize> = rows.iter().chain(&columns).copied().collect();
                let mut out = vec![ZERO; x.len()];
                add_product(x, &mut out, &both, &whole);
                return out;
            }
        }
        let mut sum = vec![ZERO; x.len()];
        let mut half = vec![ZERO; x.len()];
        for matrix in entries.chunks_exact(size * size) {
            let conjugate: Vec<C> = matrix.iter().map(|v| v.conj()).collect();
            half.fill(ZERO);
            add_product(x, &mut half, &rows, matrix);
            add_product(&half, &mut sum, &columns, &conjugate);
        }
        sum
    });
    Ok(PyArray1::from_vec(py, out))
}
