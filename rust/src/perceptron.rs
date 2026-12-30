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

//! Training of the two perceptrons: every sample changes what the next one sees.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add(out: &mut [f64], factor: f64, row: &[f64]) {
    out.iter_mut().zip(row).for_each(|(o, r)| *o += factor * r);
}

fn wrong_shape() -> PyErr {
    PyValueError::new_err("the arrays do not fit together")
}

/// `passes` times over the samples: a wrong one is added to `weights`. Returns the bias.
/// `y` holds -1 and 1.
#[pyfunction]
pub fn perceptron(
    py: Python<'_>,
    x: PyReadonlyArray2<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    passes: usize,
    mut weights: PyReadwriteArray1<'_, f64>,
) -> PyResult<f64> {
    let width = x.shape()[1];
    let (x, y, weights) = (x.as_slice()?, y.as_slice()?, weights.as_slice_mut()?);
    if width == 0 || weights.len() != width || x.len() != y.len() * width {
        return Err(wrong_shape());
    }
    Ok(py.detach(|| {
        let mut bias = 0.0;
        for _ in 0..passes {
            let mut mistakes = false;
            for (row, &y) in x.chunks(width).zip(y) {
                if y * (dot(row, weights) + bias) <= 0.0 {
                    add(weights, y, row);
                    bias += y;
                    mistakes = true;
                }
            }
            if !mistakes {
                break; // the next passes would change nothing
            }
        }
        bias
    }))
}

/// At most `passes` times over the samples: a wrong one gets a larger `alpha`. Stops after
/// a pass without mistakes. Returns the number of passes. `y` holds -1 and 1.
#[pyfunction]
pub fn kernel_perceptron(
    py: Python<'_>,
    kernel: PyReadonlyArray2<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    passes: usize,
    mut alpha: PyReadwriteArray1<'_, f64>,
) -> PyResult<usize> {
    let n = y.len();
    let (kernel, y, alpha) = (kernel.as_slice()?, y.as_slice()?, alpha.as_slice_mut()?);
    if n == 0 || alpha.len() != n || kernel.len() != n * n {
        return Err(wrong_shape());
    }
    Ok(py.detach(|| {
        // the prediction for each sample, kept up to date: a change of one alpha adds a row
        let mut values = vec![0.0; n];
        for pass in 1..=passes {
            let mut mistakes = false;
            for i in 0..n {
                let right = y[i] * values[i] > 0.0;
                if !right {
                    alpha[i] += 1.0;
                    add(&mut values, y[i], &kernel[i * n..][..n]);
                    mistakes = true;
                }
            }
            if !mistakes {
                return pass;
            }
        }
        passes
    }))
}
