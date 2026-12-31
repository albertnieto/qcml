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

//! Training steps of a circuit model: run, loss, slopes and Adam, without going back to
//! Python in between.
//!
//! The model's output for a sample is the mean of a diagonal observable over the copies of
//! its circuit, times a trained scale and plus a trained offset if it has them. `qcml/models/quantum/_circuit_model.py`
//! decides which models fit, and makes the same steps itself for the others.

use numpy::PyReadonlyArray3;
use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::apply::{C, ZERO};
use crate::state::Circuit;

const ODDS: u8 = 0;
const SQUARE: u8 = 1;

/// The loss of one sample and its slope for the output.
fn loss_of(kind: u8, factor: f64, output: f64, y: f64) -> (f64, f64) {
    match kind {
        // cross entropy from the logarithm of the odds, which are 6 * output
        ODDS => {
            let odds = 6.0 * output;
            let label = if y > 0.0 { 1.0 } else { 0.0 };
            let loss = odds.max(0.0) + (-odds.abs()).exp().ln_1p() - odds * label;
            (loss, 6.0 * (1.0 / (1.0 + (-odds).exp()) - label))
        }
        SQUARE => {
            let miss = output - y;
            (factor * miss * miss, 2.0 * factor * miss)
        }
        // the probability of a wrong classification
        _ => ((1.0 - output * y) / 2.0, -y / 2.0),
    }
}

type Matrices<'py> = Vec<(PyReadonlyArray3<'py, C>, Vec<usize>)>;
type Gates<'py> = (
    usize,
    PyReadonlyArray1<'py, u8>,
    PyReadonlyArray1<'py, u32>,
    Matrices<'py>,
);
type Data<'py> = (
    PyReadonlyArray2<'py, f64>,
    Option<PyReadonlyArray2<'py, C>>,
    PyReadonlyArray1<'py, f64>,
    usize,
    bool,
    bool,
);
type Taken<'py> = (
    Bound<'py, PyArray2<f64>>,
    Vec<f64>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// One step for each row of `batches`, which has the samples of that step.
///
/// The circuit has `fixed` angles; the gates `trained[k]` take `value * scale[k] +
/// offset[k]` of the value `index[k]`, which counts the weights of one copy and then its
/// row of `data` (one row for each sample and copy). `observable` is the diagonal of what
/// is measured. `data` ends with whether the trained numbers hold an offset and a scale,
/// after the weights in this order. `state` is the trained numbers, the two means of Adam
/// and the number of steps made before. Returns the trained numbers
/// after each step, the loss of each step and the two means.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn train_steps<'py>(
    py: Python<'py>,
    gates: Gates<'py>,
    angles: (PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, i64>),
    sources: (
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
    ),
    observable: PyReadonlyArray1<'py, f64>,
    data: Data<'py>,
    loss: (u8, f64),
    batches: PyReadonlyArray2<'py, i64>,
    state: (
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        usize,
    ),
    adam: (f64, f64, f64, f64),
) -> PyResult<Taken<'py>> {
    let error = |text| Err(PyValueError::new_err(text));
    let (n, kinds, qubits, matrices) = &gates;
    let n = *n;
    if !(1..=32).contains(&n) {
        return error("between 1 and 32 qubits");
    }
    let circuit = Circuit::new(n, kinds.as_slice()?, qubits.as_slice()?, matrices)?;
    let (fixed, trained) = (angles.0.as_slice()?, angles.1.as_slice()?);
    let (index, scale, shift) = (
        sources.0.as_slice()?,
        sources.1.as_slice()?,
        sources.2.as_slice()?,
    );
    let (table, starts, y, copies, has_offset, has_scale) = &data;
    let (copies, has_offset, has_scale) = (*copies, *has_offset, *has_scale);
    let observable = observable.as_slice()?;
    let width = table.shape()[1];
    let (table, y) = (table.as_slice()?, y.as_slice()?);
    let dim = 1usize << n;
    let starts = starts.as_ref().map(|s| s.as_slice()).transpose()?;
    let mut now = state.0.as_slice()?.to_vec();
    let (mut mean, mut square) = (state.1.as_slice()?.to_vec(), state.2.as_slice()?.to_vec());
    let (count, done) = (now.len(), state.3);
    let weights = count.saturating_sub(usize::from(has_offset) + usize::from(has_scale));
    let (offset, scaled) = (weights, weights + usize::from(has_offset));
    let per_copy = weights / copies.max(1);
    let size = batches.shape()[1];
    let batches = batches.as_slice()?;
    let samples = y.len();
    let fits = fixed.len() == kinds.as_slice()?.len()
        && observable.len() == dim
        && weights + usize::from(has_offset) + usize::from(has_scale) == count
        && copies > 0
        && weights % copies == 0
        && size > 0
        && mean.len() == count
        && square.len() == count
        && table.len() == samples * copies * width
        && [index.len(), scale.len(), shift.len()] == [trained.len(); 3]
        && trained.iter().all(|&g| (g as usize) < fixed.len())
        && index.iter().all(|&i| (i as usize) < per_copy + width)
        && batches.iter().all(|&r| (r as usize) < samples)
        // one start state for all samples, or one for each
        && starts.is_none_or(|s| s.len() == dim || s.len() == samples * dim);
    if !fits {
        return error("the arrays of the training do not fit together");
    }
    // the gates whose slope is wanted: those with a weight
    let mut slots = vec![-1i64; fixed.len()];
    for (k, &gate) in trained.iter().enumerate() {
        if (index[k] as usize) < per_copy {
            slots[gate as usize] = k as i64;
        }
    }
    if circuit.takes_no_slope(&slots) {
        return error("bad parameter slot");
    }
    let (rate, first, second, eps) = adam;
    let steps = batches.len() / size;
    let mut taken = Vec::with_capacity(steps * count);
    let mut losses = Vec::with_capacity(steps);
    py.detach(|| {
        for (step, batch) in batches.chunks_exact(size).enumerate() {
            // For each sample: its loss, the slopes for the offset and the scale, and
            // for each copy the slopes of the gates.
            let found: Vec<(f64, f64, f64, Vec<f64>)> = batch
                .par_iter()
                .map(|&row| {
                    let row = row as usize;
                    let scale_now = if has_scale { now[scaled] } else { 1.0 };
                    let mut runs = Vec::with_capacity(copies);
                    let mut measured = 0.0;
                    for copy in 0..copies {
                        let values = &now[copy * per_copy..][..per_copy];
                        let given = &table[(row * copies + copy) * width..][..width];
                        let mut theta = fixed.to_vec();
                        for (k, &gate) in trained.iter().enumerate() {
                            let i = index[k] as usize;
                            let value = if i < per_copy {
                                values[i]
                            } else {
                                given[i - per_copy]
                            };
                            theta[gate as usize] = value * scale[k] + shift[k];
                        }
                        let mut psi = vec![ZERO; dim];
                        match starts {
                            Some(s) if s.len() == dim => psi.copy_from_slice(s),
                            Some(s) => psi.copy_from_slice(&s[row * dim..][..dim]),
                            None => psi[0] = C::new(1.0, 0.0),
                        }
                        circuit.run(&mut psi, &theta, starts.is_none());
                        let numbers = psi.iter().zip(observable);
                        let seen: f64 = numbers.map(|(a, d)| a.norm_sqr() * d).sum();
                        measured += seen / copies as f64;
                        runs.push((psi, theta));
                    }
                    let added = if has_offset { now[offset] } else { 0.0 };
                    let output = scale_now * measured + added;
                    let (loss, slope) = loss_of(loss.0, loss.1, output, y[row]);
                    let slope = slope / size as f64;
                    let mut by_gate = vec![0.0; copies * trained.len()];
                    for (copy, (mut psi, theta)) in runs.into_iter().enumerate() {
                        let factor = slope * scale_now / copies as f64;
                        let numbers = psi.iter().zip(observable);
                        let mut lam: Vec<C> = numbers.map(|(a, d)| a * (factor * d)).collect();
                        let out = &mut by_gate[copy * trained.len()..][..trained.len()];
                        circuit.sweep(&mut psi, &mut lam, &theta, &slots, out);
                    }
                    (loss, slope, slope * measured, by_gate)
                })
                .collect();
            let mut gradient = vec![0.0; count];
            let mut total = 0.0;
            for (loss, for_offset, for_scale, by_gate) in &found {
                total += loss / size as f64;
                if has_offset {
                    gradient[offset] += for_offset;
                }
                if has_scale {
                    gradient[scaled] += for_scale;
                }
                for copy in 0..copies {
                    for (k, &i) in index.iter().enumerate() {
                        if (i as usize) < per_copy {
                            gradient[copy * per_copy + i as usize] +=
                                by_gate[copy * trained.len() + k] * scale[k];
                        }
                    }
                }
            }
            losses.push(total);
            // Adam, as qcml.utils.model.Adam
            let t = (done + step + 1) as i32;
            for i in 0..count {
                mean[i] = first * mean[i] + (1.0 - first) * gradient[i];
                square[i] = second * square[i] + (1.0 - second) * gradient[i] * gradient[i];
                let m = mean[i] / (1.0 - first.powi(t));
                let v = square[i] / (1.0 - second.powi(t));
                now[i] -= rate * m / (v.sqrt() + eps);
            }
            taken.extend_from_slice(&now);
        }
    });
    Ok((
        PyArray1::from_vec(py, taken).reshape([steps, count])?,
        losses,
        PyArray1::from_vec(py, mean),
        PyArray1::from_vec(py, square),
    ))
}
