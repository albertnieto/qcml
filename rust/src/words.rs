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

//! Pauli words on state vectors.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::apply::C;

/// Signs are looked up for this many neighbours at once.
const RUN: usize = 1 << RUN_QUBITS;
const RUN_QUBITS: usize = 8;

fn sign(index: usize, mask: usize) -> f64 {
    1.0 - 2.0 * f64::from((index & mask).count_ones() & 1)
}

/// `out[i] += factor * (-1)^(ones of i & signs) * psi[i ^ flip]`, for indices from `first` on.
fn add(out: &mut [C], psi: &[C], first: usize, flip: usize, signs: usize, factor: C) {
    let table: [f64; RUN] = std::array::from_fn(|low| sign(low, signs));
    let low_flip = flip & (RUN - 1);
    for (k, out) in out.chunks_mut(RUN).enumerate() {
        let high = first + k * RUN;
        let factor = factor * sign(high, signs & !(RUN - 1));
        let from = &psi[(high ^ flip) & !(RUN - 1)..];
        let from = &from[..out.len()];
        for (low, out) in out.iter_mut().enumerate() {
            let (p, s) = (from[low ^ low_flip], table[low]);
            out.re += s * (factor.re * p.re - factor.im * p.im);
            out.im += s * (factor.re * p.im + factor.im * p.re);
        }
    }
}

/// Adds `weights[row, k] * factors[k] * word_k |states[row]>` to each row of `out`.
///
/// Word `k` moves the number at `i ^ flips[k]` to `i` and changes its sign when `i` and
/// `signs[k]` have an odd number of ones in common.
#[pyfunction]
pub fn add_words<'py>(
    py: Python<'py>,
    mut out: PyReadwriteArray2<'py, C>,
    states: PyReadonlyArray2<'py, C>,
    weights: PyReadonlyArray2<'py, f64>,
    flips: PyReadonlyArray1<'py, i64>,
    signs: PyReadonlyArray1<'py, i64>,
    factors: PyReadonlyArray1<'py, C>,
) -> PyResult<()> {
    let (rows, dim) = (states.shape()[0], states.shape()[1]);
    let (flips, signs) = (flips.as_slice()?, signs.as_slice()?);
    let factors = factors.as_slice()?;
    let words = factors.len();
    let inside =
        |masks: &[i64]| masks.len() == words && masks.iter().all(|&m| m >= 0 && (m as usize) < dim);
    if !dim.is_power_of_two()
        || out.shape() != [rows, dim]
        || weights.shape() != [rows, words]
        || !inside(flips)
        || !inside(signs)
    {
        return Err(PyValueError::new_err("the arrays do not fit together"));
    }
    let (out, states) = (out.as_slice_mut()?, states.as_slice()?);
    let weights = weights.as_slice()?;
    // Large states are cut as well, so that one row uses all processors too.
    let piece = dim.min(1 << 14);
    py.detach(|| {
        let one = |(k, out): (usize, &mut [C])| {
            let (row, first) = (k * piece / dim, k * piece % dim);
            let psi = &states[row * dim..][..dim];
            for w in 0..words {
                let factor = factors[w] * weights[row * words + w];
                add(
                    out,
                    psi,
                    first,
                    flips[w] as usize,
                    signs[w] as usize,
                    factor,
                );
            }
        };
        if out.len() <= 1 << 12 {
            out.chunks_mut(piece).enumerate().for_each(one);
        } else {
            out.par_chunks_mut(piece).enumerate().for_each(one);
        }
    });
    Ok(())
}
