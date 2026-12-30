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
//! Random bits from a key and a counter: Threefry-2x32 with 20 rounds (Salmon et al.,
//! "Parallel random numbers: as easy as 1, 2, 3", SC 2011).

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

const ROTATIONS: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];
const PARITY: u32 = 0x1BD1_1BDA;

fn block(keys: &[u32; 3], counter: u64) -> [u32; 2] {
    let mut a = ((counter >> 32) as u32).wrapping_add(keys[0]);
    let mut b = (counter as u32).wrapping_add(keys[1]);
    for step in 0..20 {
        a = a.wrapping_add(b);
        b = b.rotate_left(ROTATIONS[step % 8]) ^ a;
        if step % 4 == 3 {
            let count = step / 4 + 1;
            a = a.wrapping_add(keys[count % 3]);
            b = b
                .wrapping_add(keys[(count + 1) % 3])
                .wrapping_add(count as u32);
        }
    }
    [a, b]
}

/// Two 32-bit words for each of the counters `0..count`, shape `(count, 2)`.
#[pyfunction]
pub fn threefry(py: Python<'_>, first: u32, second: u32, count: usize) -> Bound<'_, PyArray2<u32>> {
    let keys = [first, second, first ^ second ^ PARITY];
    let words = (0..count as u64).flat_map(|counter| block(&keys, counter));
    let words = Array2::from_shape_vec((count, 2), words.collect());
    words.expect("two words for each counter").into_pyarray(py)
}
