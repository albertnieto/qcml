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

use numpy::ndarray::Array2;
use numpy::{
    PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods,
    ToPyArray,
};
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

/// How many sums are kept side by side, so that the processor adds them together.
const LANES: usize = 4;

/// Sum of `conj(psi[i]) * (-1)^(ones of i & signs) * psi[i ^ flip]` for one piece of indices.
fn overlap(psi: &[C], first: usize, len: usize, flip: usize, signs: usize) -> C {
    let table: [f64; RUN] = std::array::from_fn(|low| sign(low, signs));
    let low_flip = flip & (RUN - 1);
    let mut total = C::new(0.0, 0.0);
    for high in (first..first + len).step_by(RUN) {
        let here = &psi[high..first + len];
        let here = &here[..here.len().min(RUN)];
        let from = &psi[(high ^ flip) & !(RUN - 1)..][..here.len()];
        let (mut re, mut im) = ([0.0; LANES], [0.0; LANES]);
        for (low, (a, s)) in here.iter().zip(&table).enumerate() {
            let b = from[low ^ low_flip];
            re[low % LANES] += s * (a.re * b.re + a.im * b.im);
            im[low % LANES] += s * (a.re * b.im - a.im * b.re);
        }
        let part = C::new(re.iter().sum(), im.iter().sum());
        total += part * sign(high, signs & !(RUN - 1));
    }
    total
}

/// The mean of every word in every row, shape `(rows, words)`. The words are given as in
/// [`add_words`].
#[pyfunction]
pub fn word_means<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, C>,
    flips: PyReadonlyArray1<'py, i64>,
    signs: PyReadonlyArray1<'py, i64>,
    factors: PyReadonlyArray1<'py, C>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (rows, dim) = (states.shape()[0], states.shape()[1]);
    let (flips, signs) = (flips.as_slice()?, signs.as_slice()?);
    let factors = factors.as_slice()?;
    let words = factors.len();
    if !dim.is_power_of_two() || !inside(flips, words, dim) || !inside(signs, words, dim) {
        return Err(PyValueError::new_err("the arrays do not fit together"));
    }
    let states = states.as_slice()?;
    let mut means = Array2::<f64>::zeros((rows, words));
    if rows * words == 0 {
        return Ok(means.to_pyarray(py));
    }
    // Large states are cut, so that one row uses all processors too. The parts are added in
    // a fixed order: the last digits must not depend on how many processors there are.
    let piece = dim.min(1 << 14);
    let mut parts = vec![0.0; rows * (dim / piece) * words];
    py.detach(|| {
        let one = |(k, part): (usize, &mut [f64])| {
            let (row, first) = (k * piece / dim, k * piece % dim);
            let psi = &states[row * dim..][..dim];
            for (w, value) in part.iter_mut().enumerate() {
                let (flip, signs) = (flips[w] as usize, signs[w] as usize);
                *value = (factors[w] * overlap(psi, first, piece, flip, signs)).re;
            }
        };
        if states.len() * words <= 1 << 14 {
            parts.chunks_mut(words).enumerate().for_each(one);
        } else {
            parts.par_chunks_mut(words).enumerate().for_each(one);
        }
        for (k, part) in parts.chunks(words).enumerate() {
            for (w, value) in part.iter().enumerate() {
                means[[k * piece / dim, w]] += value;
            }
        }
    });
    Ok(means.to_pyarray(py))
}

/// Whether there is one mask per word, and each belongs to a state of length `dim`.
fn inside(masks: &[i64], words: usize, dim: usize) -> bool {
    masks.len() == words && masks.iter().all(|&m| m >= 0 && (m as usize) < dim)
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
    if !dim.is_power_of_two()
        || out.shape() != [rows, dim]
        || weights.shape() != [rows, words]
        || !inside(flips, words, dim)
        || !inside(signs, words, dim)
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
