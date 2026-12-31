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

//! The compiled part of qcml: loops that are slow in Python.
//!
//! Python code of qcml checks the input and calls these functions; they are not public.
//! `tests/slow_versions.py` has the same loops in plain Python, to compare the results.

mod apply;
mod decoder;
mod density;
mod gates;
mod layers;
mod perceptron;
mod qutrit;
mod random;
mod state;
mod tableau;
mod train;
mod words;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(density::apply_channels, m)?)?;
    m.add_function(wrap_pyfunction!(decoder::union_find, m)?)?;
    m.add_function(wrap_pyfunction!(perceptron::kernel_perceptron, m)?)?;
    m.add_function(wrap_pyfunction!(perceptron::perceptron, m)?)?;
    m.add_function(wrap_pyfunction!(qutrit::apply_qutrit_channel, m)?)?;
    m.add_function(wrap_pyfunction!(random::threefry, m)?)?;
    m.add_function(wrap_pyfunction!(state::apply_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(state::states, m)?)?;
    m.add_function(wrap_pyfunction!(state::slopes, m)?)?;
    m.add_function(wrap_pyfunction!(train::train_steps, m)?)?;
    m.add_function(wrap_pyfunction!(words::add_words, m)?)?;
    m.add_function(wrap_pyfunction!(words::word_means, m)?)?;
    m.add_function(wrap_pyfunction!(tableau::gates, m)?)?;
    m.add_function(wrap_pyfunction!(tableau::measure, m)?)?;
    m.add_function(wrap_pyfunction!(tableau::product, m)?)?;
    Ok(())
}
