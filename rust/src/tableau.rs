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

//! The slow loops of `qcml/stabilizer.py` on its tables `x`, `z` and `r`.
//!
//! The tables are changed in place. `x` and `z` have `2n + 1` rows of `n` values and `r`
//! has `2n + 1` rows of signs; the last row is working space.

use numpy::PyReadonlyArray1;
use numpy::{PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Tables<'a> {
    n: usize,
    x: &'a mut [bool],
    z: &'a mut [bool],
    r: &'a mut [bool],
    /// Values in a row of `r`.
    signs: usize,
}

type Table<'py> = PyReadwriteArray2<'py, bool>;

fn tables<'a>(x: &'a mut Table, z: &'a mut Table, r: &'a mut Table) -> PyResult<Tables<'a>> {
    let n = x.shape()[1];
    let signs = r.shape()[1];
    let good = x.shape() == [2 * n + 1, n] && z.shape() == x.shape();
    if n == 0 || signs == 0 || !good || r.shape()[0] != 2 * n + 1 {
        return Err(PyValueError::new_err(
            "the tables of the stabilizer state do not fit",
        ));
    }
    let (x, z, r) = (x.as_slice_mut()?, z.as_slice_mut()?, r.as_slice_mut()?);
    Ok(Tables { n, x, z, r, signs })
}

/// Row `to` for writing and row `from` for reading.
fn two(table: &mut [bool], width: usize, to: usize, from: usize) -> (&mut [bool], &[bool]) {
    if to < from {
        let (a, b) = table.split_at_mut(from * width);
        (&mut a[to * width..][..width], &b[..width])
    } else {
        let (a, b) = table.split_at_mut(to * width);
        (&mut b[..width], &a[from * width..][..width])
    }
}

impl Tables<'_> {
    /// Multiplies row `to` by row `from` (the paper's `rowsum`).
    #[inline(always)]
    fn multiply_here(&mut self, to: usize, from: usize) {
        let (x2, x1) = two(self.x, self.n, to, from);
        let (z2, z1) = two(self.z, self.n, to, from);
        // How often a factor i and a factor -i appear when two Pauli matrices multiply.
        // Short pieces, so that a count fits into one byte.
        let (mut plus, mut minus) = (0u32, 0u32);
        let one = x2.chunks_mut(128).zip(x1.chunks(128));
        for ((x2, x1), (z2, z1)) in one.zip(z2.chunks_mut(128).zip(z1.chunks(128))) {
            let (mut p, mut m) = (0u8, 0u8);
            for (((x2, x1), z2), z1) in x2.iter_mut().zip(x1).zip(z2.iter_mut()).zip(z1) {
                let (a, b, c, d) = (*x1, *z1, *x2, *z2);
                p += u8::from((a & b & d & !c) | (a & !b & c & d) | (!a & b & c & !d));
                m += u8::from((a & b & c & !d) | (a & !b & d & !c) | (!a & b & c & d));
                *x2 = c ^ a;
                *z2 = d ^ b;
            }
            plus += u32::from(p);
            minus += u32::from(m);
        }
        let (r2, r1) = two(self.r, self.signs, to, from);
        r2.iter_mut().zip(r1).for_each(|(a, b)| *a ^= b);
        r2[0] ^= plus.wrapping_sub(minus) & 3 >= 2;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn multiply_avx2(&mut self, to: usize, from: usize) {
        self.multiply_here(to, from);
    }

    fn multiply(&mut self, to: usize, from: usize) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { self.multiply_avx2(to, from) };
        }
        self.multiply_here(to, from);
    }

    fn clear(&mut self, row: usize) {
        self.x[row * self.n..][..self.n].fill(false);
        self.z[row * self.n..][..self.n].fill(false);
        self.r[row * self.signs..][..self.signs].fill(false);
    }

    /// In the working row, the product of the stabilizers that `chosen` names.
    fn product(&mut self, chosen: impl Iterator<Item = usize>) {
        let last = 2 * self.n;
        self.clear(last);
        chosen.for_each(|i| self.multiply(last, i + self.n));
    }

    fn measure(&mut self, a: usize) -> Option<usize> {
        let n = self.n;
        let Some(p) = (n..2 * n).find(|row| self.x[row * n + a]) else {
            let chosen: Vec<usize> = (0..n).filter(|row| self.x[row * n + a]).collect();
            self.product(chosen.into_iter());
            return None;
        };
        for row in 0..2 * n {
            if row != p && self.x[row * n + a] {
                self.multiply(row, p);
            }
        }
        for (table, width) in [
            (&mut self.x, n),
            (&mut self.z, n),
            (&mut self.r, self.signs),
        ] {
            table.copy_within(p * width..(p + 1) * width, (p - n) * width);
        }
        self.clear(p);
        self.z[p * n + a] = true;
        Some(p)
    }

    fn gate(&mut self, kind: i64, a: usize, b: usize) {
        for row in 0..=2 * self.n {
            let (x, z) = (
                &mut self.x[row * self.n..][..self.n],
                &mut self.z[row * self.n..],
            );
            let sign = &mut self.r[row * self.signs];
            match kind {
                0 => {
                    *sign ^= x[a] & z[a];
                    std::mem::swap(&mut x[a], &mut z[a]);
                }
                1 => {
                    *sign ^= x[a] & z[a];
                    z[a] ^= x[a];
                }
                _ => {
                    *sign ^= x[a] & z[b] & !(x[b] ^ z[a]);
                    x[b] ^= x[a];
                    z[a] ^= z[b];
                }
            }
        }
    }
}

/// Gates as rows `(kind, a, b)`: 0 is `h`, 1 is `s` and 2 is `cx`.
#[pyfunction]
pub fn gates(
    mut x: Table,
    mut z: Table,
    mut r: Table,
    list: PyReadonlyArray2<i64>,
) -> PyResult<()> {
    let mut tables = tables(&mut x, &mut z, &mut r)?;
    if list.shape()[1] != 3 {
        return Err(PyValueError::new_err("a gate is (kind, a, b)"));
    }
    for gate in list.as_slice()?.as_chunks::<3>().0 {
        let qubit = |q: i64| usize::try_from(q).ok().filter(|&q| q < tables.n);
        let (Some(a), Some(b)) = (qubit(gate[1]), qubit(gate[2])) else {
            return Err(PyValueError::new_err("no such qubit"));
        };
        tables.gate(gate[0], a, b);
    }
    Ok(())
}

/// Measures qubit `a`. Returns the row whose sign the caller has to draw; or `None`, then
/// the result is certain and stands in the working row.
#[pyfunction]
pub fn measure(mut x: Table, mut z: Table, mut r: Table, a: usize) -> PyResult<Option<usize>> {
    let mut tables = tables(&mut x, &mut z, &mut r)?;
    if a >= tables.n {
        return Err(PyValueError::new_err("no such qubit"));
    }
    Ok(tables.measure(a))
}

/// Writes the product of the stabilizers `chosen` to the working row.
#[pyfunction]
pub fn product(
    mut x: Table,
    mut z: Table,
    mut r: Table,
    chosen: PyReadonlyArray1<i64>,
) -> PyResult<()> {
    let mut tables = tables(&mut x, &mut z, &mut r)?;
    let row = |&i: &i64| usize::try_from(i).ok().filter(|&i| i < tables.n);
    let rows: Option<Vec<usize>> = chosen.as_slice()?.iter().map(row).collect();
    let rows = rows.ok_or_else(|| PyValueError::new_err("no such stabilizer"))?;
    tables.product(rows.into_iter());
    Ok(())
}
