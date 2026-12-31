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
//! State vectors of circuits, and their slopes by the adjoint method.
//!
//! For the slopes: given the final state `psi` and a cotangent `lam = dL/dpsi*`, walk the
//! circuit backwards. At each gate with a parameter add `2 Re <lam| dU U^+ psi>` to its
//! slope, then undo the gate on both vectors. This costs about as much as three runs of
//! the circuit, however many parameters there are.
//!
//! Qubit `q` is bit `q` of an index here, so the caller numbers the qubits backwards.

use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use numpy::{PyReadonlyArray3, PyReadwriteArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::apply::{C, ZERO, apply};
use crate::gates;
use crate::layers::{self, Part, Phases};

pub const RX: u8 = 0;
pub const RY: u8 = 1;
pub const RZ: u8 = 2;
pub const RZZ: u8 = 3;
pub const P: u8 = 4;
pub const CP: u8 = 5;
pub const CRZ: u8 = 6;
pub const H: u8 = 7;
pub const X: u8 = 8;
pub const Z: u8 = 9;
pub const CX: u8 = 10;
pub const CZ: u8 = 11;
const CCX: u8 = 12;
pub const SWAP: u8 = 13;
/// A matrix from the list; the first of the three qubits is its number there.
const MATRIX: u8 = 14;

/// Below this many amplitudes per task, threads cost more than they save.
pub const GRAIN: usize = 1 << GRAIN_QUBITS;
pub const GRAIN_QUBITS: usize = 13;

#[inline]
fn sign(index: usize, q: usize) -> f64 {
    if (index >> q) & 1 == 0 { 1.0 } else { -1.0 }
}

/// Apply a 2x2 matrix to `target`, only where all `controls` bits are set.
fn apply_2x2(psi: &mut [C], target: usize, controls: usize, m: [[C; 2]; 2]) {
    let half = 1usize << target;
    psi.par_chunks_mut(2 * half)
        .with_min_len((GRAIN / (2 * half)).max(1))
        .enumerate()
        .for_each(|(chunk, block)| {
            let offset = chunk * 2 * half;
            let (low, high) = block.split_at_mut(half);
            low.par_iter_mut()
                .zip(high.par_iter_mut())
                .with_min_len(GRAIN)
                .enumerate()
                .for_each(|(i, (a, b))| {
                    if (offset + i) & controls == controls {
                        let (x, y) = (*a, *b);
                        *a = m[0][0] * x + m[0][1] * y;
                        *b = m[1][0] * x + m[1][1] * y;
                    }
                });
        });
}

/// On how many qubits a gate acts that is not a matrix.
fn qubits_of(kind: u8) -> usize {
    match kind {
        RZZ | CP | CRZ | CX | CZ | SWAP => 2,
        CCX => 3,
        _ => 1,
    }
}

fn apply_diagonal(psi: &mut [C], phase: impl Fn(usize) -> C + Sync) {
    psi.par_iter_mut()
        .with_min_len(GRAIN)
        .enumerate()
        .for_each(|(i, a)| *a *= phase(i));
}

/// Whether every block of `GRAIN` amplitudes can be handled without the others.
fn stays_in_block(kind: u8, q: [usize; 3]) -> bool {
    kind != CCX && q.iter().all(|&qubit| qubit < GRAIN_QUBITS)
}

fn apply_gate(psi: &mut [C], kind: u8, q: [usize; 3], theta: f64) {
    if stays_in_block(kind, q) {
        if psi.len() <= GRAIN {
            gates::apply(psi, kind, q[0], q[1], theta);
        } else {
            psi.par_chunks_mut(GRAIN)
                .for_each(|block| gates::apply(block, kind, q[0], q[1], theta));
        }
        return;
    }
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    let (s, c) = (0.5 * theta).sin_cos();
    let real = |v: f64| C::new(v, 0.0);
    let cis = |angle: f64| C::new(angle.cos(), angle.sin());
    let [a, b, d] = q;
    let x = [[zero, one], [one, zero]];
    match kind {
        RX => {
            let off = C::new(0.0, -s);
            apply_2x2(psi, a, 0, [[real(c), off], [off, real(c)]]);
        }
        RY => apply_2x2(psi, a, 0, [[real(c), real(-s)], [real(s), real(c)]]),
        H => {
            let h = real(std::f64::consts::FRAC_1_SQRT_2);
            apply_2x2(psi, a, 0, [[h, h], [h, -h]]);
        }
        X => apply_2x2(psi, a, 0, x),
        CX => apply_2x2(psi, b, 1 << a, x),
        CCX => apply_2x2(psi, d, (1 << a) | (1 << b), x),
        SWAP => {
            apply_2x2(psi, b, 1 << a, x);
            apply_2x2(psi, a, 1 << b, x);
            apply_2x2(psi, b, 1 << a, x);
        }
        RZ => {
            let (up, down) = (cis(-0.5 * theta), cis(0.5 * theta));
            apply_diagonal(psi, |i| if (i >> a) & 1 == 0 { up } else { down });
        }
        RZZ => {
            let (same, differ) = (cis(-0.5 * theta), cis(0.5 * theta));
            apply_diagonal(psi, |i| {
                if ((i >> a) ^ (i >> b)) & 1 == 0 {
                    same
                } else {
                    differ
                }
            });
        }
        P => {
            let phase = cis(theta);
            apply_diagonal(psi, |i| if (i >> a) & 1 == 1 { phase } else { one });
        }
        CP => {
            let phase = cis(theta);
            let mask = (1 << a) | (1 << b);
            apply_diagonal(psi, |i| if i & mask == mask { phase } else { one });
        }
        CRZ => {
            let (up, down) = (cis(-0.5 * theta), cis(0.5 * theta));
            apply_diagonal(psi, |i| match ((i >> a) & 1, (i >> b) & 1) {
                (0, _) => one,
                (_, 0) => up,
                _ => down,
            });
        }
        Z => apply_diagonal(psi, |i| if (i >> a) & 1 == 1 { -one } else { one }),
        CZ => {
            let mask = (1 << a) | (1 << b);
            apply_diagonal(psi, |i| if i & mask == mask { -one } else { one });
        }
        _ => unreachable!("gate kinds are checked before the sweep"),
    }
}

/// `2 Re <lam| (dU/dtheta) U^+ |psi>` for a parameterized gate.
fn overlap(lam: &[C], psi: &[C], kind: u8, q: [usize; 3]) -> f64 {
    if stays_in_block(kind, q) {
        if psi.len() <= GRAIN {
            return gates::overlap(lam, psi, kind, q[0], q[1]);
        }
        return lam
            .par_chunks(GRAIN)
            .zip(psi.par_chunks(GRAIN))
            .map(|(lam, psi)| gates::overlap(lam, psi, kind, q[0], q[1]))
            .sum();
    }
    let [a, b, _] = q;
    let minus_half_i = C::new(0.0, -0.5);
    let i_unit = C::new(0.0, 1.0);
    let zero = C::new(0.0, 0.0);
    let term = |i: usize| -> C {
        match kind {
            RX => minus_half_i * psi[i ^ (1 << a)],
            // -i/2 Y is the real matrix [[0, -1/2], [1/2, 0]]
            RY => psi[i ^ (1 << a)] * (-0.5 * sign(i, a)),
            RZ => minus_half_i * psi[i] * sign(i, a),
            RZZ => minus_half_i * psi[i] * (sign(i, a) * sign(i, b)),
            P => {
                if (i >> a) & 1 == 1 {
                    i_unit * psi[i]
                } else {
                    zero
                }
            }
            CP => {
                if (i >> a) & (i >> b) & 1 == 1 {
                    i_unit * psi[i]
                } else {
                    zero
                }
            }
            CRZ => {
                if (i >> a) & 1 == 1 {
                    minus_half_i * psi[i] * sign(i, b)
                } else {
                    zero
                }
            }
            _ => unreachable!("only rotations carry parameters"),
        }
    };
    let total: f64 = (0..psi.len())
        .into_par_iter()
        .with_min_len(GRAIN)
        .map(|i| (lam[i].conj() * term(i)).re)
        .sum();
    2.0 * total
}

/// A gate that is given as a matrix, and its inverse.
struct Matrix {
    qubits: Vec<usize>,
    there: Vec<C>,
    back: Vec<C>,
}

/// One circuit; every row of a batch has its own angles.
pub(crate) struct Circuit<'a> {
    kinds: &'a [u8],
    /// Three for each gate; unused ones are 0.
    qubits: &'a [u32],
    matrices: Vec<Matrix>,
    /// The gates in the order of a forward run, many of them together.
    parts: Vec<Part>,
}

impl<'a> Circuit<'a> {
    pub(crate) fn new(
        n: usize,
        kinds: &'a [u8],
        qubits: &'a [u32],
        matrices: &[(PyReadonlyArray3<'_, C>, Vec<usize>)],
    ) -> PyResult<Self> {
        let error = |text| Err(PyValueError::new_err(text));
        if qubits.len() != 3 * kinds.len() {
            return error("gate arrays have different lengths");
        }
        for (&kind, q) in kinds.iter().zip(qubits.as_chunks::<3>().0) {
            if kind > MATRIX {
                return error("unknown gate kind");
            }
            if kind == MATRIX {
                if q[0] as usize >= matrices.len() {
                    return error("no such matrix");
                }
                continue;
            }
            if q.iter().any(|&q| q as usize >= n) {
                return error("qubit out of range");
            }
            let twice = match kind {
                RZZ | CP | CRZ | CX | CZ | SWAP => q[0] == q[1],
                CCX => q[0] == q[1] || q[0] == q[2] || q[1] == q[2],
                _ => false,
            };
            if twice {
                return error("a gate acts on the same qubit twice");
            }
        }
        let mut own = Vec::new();
        for (pair, on) in matrices {
            let different = (1..on.len()).all(|k| !on[..k].contains(&on[k]));
            if on.is_empty() || !different || on.iter().any(|&q| q >= n) {
                return error("the qubits of a matrix must be different and exist");
            }
            let size = 1usize << on.len();
            if pair.shape() != [2, size, size] {
                return error("a matrix and its inverse have shape (2, 2**k, 2**k)");
            }
            let (there, back) = pair.as_slice()?.split_at(size * size);
            let (there, back) = (there.to_vec(), back.to_vec());
            own.push(Matrix {
                qubits: on.clone(),
                there,
                back,
            });
        }
        let parts = layers::plan(kinds, |k| {
            let q = &qubits[3 * k..][..3];
            match kinds[k] {
                MATRIX => own[q[0] as usize].qubits.iter().map(|q| 1 << q).sum(),
                kind => q[..qubits_of(kind)].iter().fold(0, |all, q| all | 1 << q),
            }
        });
        Ok(Self {
            kinds,
            qubits,
            matrices: own,
            parts,
        })
    }

    fn on(&self, k: usize) -> [usize; 3] {
        [0, 1, 2].map(|j| self.qubits[3 * k + j] as usize)
    }

    /// Gate `k`, or its inverse. `room` is memory that is used again.
    fn step(&self, psi: &mut [C], k: usize, theta: f64, inverse: bool, room: &mut Vec<C>) {
        let (kind, q) = (self.kinds[k], self.on(k));
        if kind != MATRIX {
            return apply_gate(psi, kind, q, if inverse { -theta } else { theta });
        }
        let Matrix {
            qubits,
            there,
            back,
        } = &self.matrices[q[0]];
        room.resize(psi.len(), ZERO);
        let bits = psi.len().trailing_zeros() as usize;
        apply(psi, room, bits, qubits, if inverse { back } else { there });
        psi.copy_from_slice(room);
    }

    /// Whether a slope is asked for a gate that has no angle.
    pub(crate) fn takes_no_slope(&self, slots: &[i64]) -> bool {
        let bad = |(&kind, &slot): (&u8, &i64)| slot >= 0 && kind > CRZ;
        self.kinds.iter().zip(slots).any(bad)
    }

    /// The final state. `from_zero`: `psi` is `|0...0>`.
    pub(crate) fn run(&self, psi: &mut [C], thetas: &[f64], from_zero: bool) {
        let mut room = Vec::new();
        let n = psi.len().trailing_zeros() as usize;
        let mut phases = Phases::new(n);
        let mut last: Option<&Vec<usize>> = None;
        for (number, part) in self.parts.iter().enumerate() {
            let (hadamards, diagonal) = match part {
                Part::Gate(k) => {
                    self.step(psi, *k, thetas[*k], false, &mut room);
                    continue;
                }
                Part::Layer {
                    hadamards,
                    diagonal,
                } => (hadamards, diagonal),
            };
            let mut factor = 1.0;
            if !hadamards.is_empty() {
                factor = 0.5f64.powi(hadamards.len() as i32 / 2);
                if hadamards.len() % 2 == 1 {
                    factor *= std::f64::consts::FRAC_1_SQRT_2;
                }
                if number == 0 && from_zero && hadamards.len() == n {
                    psi.fill(C::new(1.0, 0.0));
                } else {
                    let mut on: Vec<_> = hadamards.iter().map(|&k| self.on(k)[0]).collect();
                    layers::hadamards(psi, &mut on);
                }
            }
            // Feature maps repeat a layer with the same angles: its phases are kept.
            let same = |(&j, &k): (&usize, &usize)| {
                self.kinds[j] == self.kinds[k] && self.on(j) == self.on(k) && thetas[j] == thetas[k]
            };
            if !last.is_some_and(|l| l.len() == diagonal.len() && l.iter().zip(diagonal).all(same))
            {
                phases.clear();
                for &k in diagonal {
                    let [a, b, _] = self.on(k);
                    phases.add(self.kinds[k], a, b, thetas[k]);
                }
                phases.finish();
            }
            last = Some(diagonal);
            phases.apply(psi, factor);
        }
    }

    /// Slopes for the parameters `slots`; -1 is a fixed gate. Overwrites both vectors.
    pub(crate) fn sweep(
        &self,
        psi: &mut [C],
        lam: &mut [C],
        thetas: &[f64],
        slots: &[i64],
        out: &mut [f64],
    ) {
        let mut room = Vec::new();
        // Before the first gate with a parameter there is nothing left to find.
        let first = slots.iter().position(|&s| s >= 0).unwrap_or(slots.len());
        for k in (first..slots.len()).rev() {
            if slots[k] >= 0 {
                out[slots[k] as usize] += overlap(lam, psi, self.kinds[k], self.on(k));
            }
            if k > first {
                self.step(psi, k, thetas[k], true, &mut room);
                self.step(lam, k, thetas[k], true, &mut room);
            }
        }
    }
}

/// `M` on the qubits of one state vector; qubit 0 and the first qubit of `M` are the most
/// significant bits.
#[pyfunction]
pub fn apply_matrix<'py>(
    py: Python<'py>,
    state: PyReadonlyArray1<'py, C>,
    matrix: PyReadonlyArray2<'py, C>,
    qubits: Vec<usize>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let x = state.as_slice()?;
    if !x.len().is_power_of_two() {
        return Err(PyValueError::new_err("a state has 2**n numbers"));
    }
    let n = x.len().trailing_zeros() as usize;
    let different = (1..qubits.len()).all(|k| !qubits[..k].contains(&qubits[k]));
    if qubits.is_empty() || !different || qubits.iter().any(|&q| q >= n) {
        return Err(PyValueError::new_err(
            "qubits must be different and below n",
        ));
    }
    let size = 1usize << qubits.len();
    if matrix.shape() != [size, size] {
        return Err(PyValueError::new_err("the matrix has shape (2**k, 2**k)"));
    }
    let entries = matrix.as_slice()?;
    let places: Vec<usize> = qubits.iter().map(|q| n - 1 - q).collect();
    let out = py.detach(|| {
        let mut out = vec![ZERO; x.len()];
        apply(x, &mut out, n, &places, entries);
        out
    });
    Ok(PyArray1::from_vec(py, out))
}

/// Final states, one for each row of `angles`, which has one column per gate.
///
/// `start` has one start state for all rows or one for each; without it all start in
/// `|0...0>`. Returns shape `(rows, 2**n)`.
#[pyfunction]
pub fn states<'py>(
    py: Python<'py>,
    n: usize,
    kinds: PyReadonlyArray1<'py, u8>,
    qubits: PyReadonlyArray1<'py, u32>,
    matrices: Vec<(PyReadonlyArray3<'py, C>, Vec<usize>)>,
    angles: PyReadonlyArray2<'py, f64>,
    start: Option<PyReadonlyArray2<'py, C>>,
) -> PyResult<Bound<'py, PyArray2<C>>> {
    if !(1..=32).contains(&n) {
        return Err(PyValueError::new_err("between 1 and 32 qubits"));
    }
    let circuit = Circuit::new(n, kinds.as_slice()?, qubits.as_slice()?, &matrices)?;
    let (rows, width, dim) = (angles.shape()[0], angles.shape()[1], 1usize << n);
    let start = start.as_ref().map(|s| s.as_slice()).transpose()?;
    if width != circuit.kinds.len()
        || start.is_some_and(|s| s.len() != dim && s.len() != rows * dim)
    {
        return Err(PyValueError::new_err(
            "the angles or the start state do not fit",
        ));
    }
    let angles = angles.as_slice()?;
    let out = PyArray2::zeros(py, [rows, dim], false);
    {
        let mut out = out.readwrite();
        let out = out.as_slice_mut()?;
        let one = |(row, psi): (usize, &mut [C])| {
            match start {
                Some(start) if start.len() == dim => psi.copy_from_slice(start),
                Some(start) => psi.copy_from_slice(&start[row * dim..][..dim]),
                None => psi[0] = C::new(1.0, 0.0),
            }
            circuit.run(psi, &angles[row * width..][..width], start.is_none());
        };
        py.detach(|| match rows {
            1 => one((0, out)),
            _ => out.par_chunks_exact_mut(dim).enumerate().for_each(one),
        });
    }
    Ok(out)
}

/// Slopes of a loss from the final states `psi` and `lam`, the slopes to their conjugates.
///
/// Both have shape `(rows, 2**n)` and are overwritten. `slots` has the number of each
/// gate's parameter, or -1. Returns shape `(rows, n_params)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn slopes<'py>(
    py: Python<'py>,
    mut psi: PyReadwriteArray2<'py, C>,
    mut lam: PyReadwriteArray2<'py, C>,
    kinds: PyReadonlyArray1<'py, u8>,
    qubits: PyReadonlyArray1<'py, u32>,
    matrices: Vec<(PyReadonlyArray3<'py, C>, Vec<usize>)>,
    angles: PyReadonlyArray2<'py, f64>,
    slots: PyReadonlyArray1<'py, i64>,
    n_params: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let error = |text| Err(PyValueError::new_err(text));
    let (rows, dim) = (psi.shape()[0], psi.shape()[1]);
    let (width, slots) = (angles.shape()[1], slots.as_slice()?);
    if !dim.is_power_of_two() || lam.shape() != [rows, dim] || angles.shape()[0] != rows {
        return error("psi, lam and angles need the same rows, and psi and lam 2**n columns");
    }
    let n = dim.trailing_zeros() as usize;
    let circuit = Circuit::new(n, kinds.as_slice()?, qubits.as_slice()?, &matrices)?;
    if width != circuit.kinds.len() || slots.len() != width {
        return error("gate arrays have different lengths");
    }
    let bad = |(&kind, &slot): (&u8, &i64)| slot >= 0 && (kind > CRZ || slot as usize >= n_params);
    if circuit.kinds.iter().zip(slots).any(bad) {
        return error("bad parameter slot");
    }
    let (psi, lam) = (psi.as_slice_mut()?, lam.as_slice_mut()?);
    let angles = angles.as_slice()?;
    let mut out = vec![0.0; rows * n_params];
    if n_params > 0 {
        py.detach(|| {
            let one = |row: usize, psi: &mut [C], lam: &mut [C], out: &mut [f64]| {
                circuit.sweep(psi, lam, &angles[row * width..][..width], slots, out);
            };
            if rows == 1 {
                return one(0, psi, lam, &mut out);
            }
            psi.par_chunks_exact_mut(dim)
                .zip(lam.par_chunks_exact_mut(dim))
                .zip(out.par_chunks_exact_mut(n_params))
                .enumerate()
                .for_each(|(row, ((psi, lam), out))| one(row, psi, lam, out));
        });
    }
    PyArray1::from_vec(py, out).reshape([rows, n_params])
}
