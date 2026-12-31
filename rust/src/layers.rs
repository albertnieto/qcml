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
//! Many gates in a few passes over a state vector. Own design.
//!
//! Gates that only change phases commute. Together they multiply the amplitude of the
//! bits `x` by `all * prod_q one[q]^x_q * prod_(q,k) two[q,k]^(x_q x_k)`, which one pass
//! does, however many gates there are. A layer of Hadamard gates is a fast
//! Walsh-Hadamard transform: sums and differences, two qubits in one pass, and one
//! factor at the end, which joins the phases.

use rayon::prelude::*;

use crate::apply::C;
use crate::state::{CP, CRZ, CZ, GRAIN, H, P, RZ, RZZ, Z};

const ONE: C = C::new(1.0, 0.0);
/// Phases are made for so many qubits at once (512 numbers).
const TABLE: usize = 9;
/// Fewer diagonal gates than this are applied one by one.
const FEW: usize = 3;

/// A part of a circuit. The numbers are places in the list of gates.
pub(crate) enum Part {
    Gate(usize),
    /// Hadamard gates on different qubits, then diagonal gates.
    Layer {
        hadamards: Vec<usize>,
        diagonal: Vec<usize>,
    },
}

fn is_diagonal(kind: u8) -> bool {
    matches!(kind, RZ | RZZ | P | CP | CRZ | Z | CZ)
}

/// Cut a circuit into parts. `touched(k)` has a bit for every qubit of gate `k`.
///
/// A gate moves before the open layer only if they have no qubit in common.
pub(crate) fn plan(kinds: &[u8], touched: impl Fn(usize) -> u64) -> Vec<Part> {
    let mut parts = Vec::new();
    let (mut hadamards, mut diagonal) = (Vec::new(), Vec::new());
    let (mut in_hadamards, mut in_diagonal) = (0, 0);
    for (k, &kind) in kinds.iter().enumerate() {
        let on = touched(k);
        if is_diagonal(kind) {
            diagonal.push(k);
            in_diagonal |= on;
            continue;
        }
        if on & (in_hadamards | in_diagonal) != 0 {
            close(&mut parts, &mut hadamards, &mut diagonal);
            (in_hadamards, in_diagonal) = (0, 0);
        }
        if kind == H {
            hadamards.push(k);
            in_hadamards |= on;
        } else {
            parts.push(Part::Gate(k));
        }
    }
    close(&mut parts, &mut hadamards, &mut diagonal);
    parts
}

/// End a layer. What is too small to gain from it stays single gates.
fn close(parts: &mut Vec<Part>, hadamards: &mut Vec<usize>, diagonal: &mut Vec<usize>) {
    let mut hadamards = std::mem::take(hadamards);
    let mut diagonal = std::mem::take(diagonal);
    if hadamards.len() < 2 {
        parts.extend(hadamards.drain(..).map(Part::Gate));
    }
    let single = if diagonal.len() < FEW {
        std::mem::take(&mut diagonal)
    } else {
        Vec::new()
    };
    if !hadamards.is_empty() || !diagonal.is_empty() {
        parts.push(Part::Layer {
            hadamards,
            diagonal,
        });
    }
    parts.extend(single.into_iter().map(Part::Gate));
}

/// The phases of several diagonal gates.
pub(crate) struct Phases {
    n: usize,
    all: C,
    one: Vec<C>,
    /// `two[q * n + k]` with `k < q`.
    two: Vec<C>,
    /// The phases of the lowest qubits among themselves, made by `finish`.
    pairs: Table,
}

impl Phases {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            all: ONE,
            one: vec![ONE; n],
            two: vec![ONE; n * n],
            pairs: Table::new(1 << n.min(TABLE)),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.all = ONE;
        self.one.fill(ONE);
        self.two.fill(ONE);
    }

    pub(crate) fn add(&mut self, kind: u8, a: usize, b: usize, theta: f64) {
        let pair = a.max(b) * self.n + a.min(b);
        // The signs are exact, without a sine.
        match kind {
            Z => return self.one[a] = -self.one[a],
            CZ => return self.two[pair] = -self.two[pair],
            _ => {}
        }
        let (s, c) = (0.5 * theta).sin_cos();
        let (half, full) = (C::new(c, s), C::new(c * c - s * s, 2.0 * s * c));
        match kind {
            P => self.one[a] *= full,
            CP => self.two[pair] *= full,
            RZ => {
                self.all *= half.conj();
                self.one[a] *= full;
            }
            CRZ => {
                self.one[a] *= half.conj();
                self.two[pair] *= full;
            }
            RZZ => {
                self.all *= half.conj();
                self.one[a] *= full;
                self.one[b] *= full;
                self.two[pair] *= (full * full).conj();
            }
            _ => unreachable!("only diagonal gates are added"),
        }
    }

    /// To call after the last gate is added.
    pub(crate) fn finish(&mut self) {
        let low = self.n.min(TABLE);
        let mut row = Table::new(1 << low);
        self.pairs.set(ONE, &[]);
        for q in 0..low {
            // Where bit q is set: the factors of q with the lower bits.
            row.set(ONE, &self.two[q * self.n..][..q]);
            self.pairs.double(&row, 1 << q);
        }
    }

    /// All added gates, and `factor`.
    pub(crate) fn apply(&self, psi: &mut [C], factor: f64) {
        let low = self.n.min(TABLE);
        let size = 1 << low;
        let block = |linear: &mut Table, high: usize, psi: &mut [C]| {
            let mut all = self.all * factor;
            let mut one = [ONE; TABLE];
            one[..low].copy_from_slice(&self.one[..low]);
            for q in (low..self.n).filter(|q| (high >> (q - low)) & 1 == 1) {
                let row = &self.two[q * self.n..][..q];
                all *= self.one[q];
                for k in (low..q).filter(|k| (high >> (k - low)) & 1 == 1) {
                    all *= row[k];
                }
                for (f, r) in one.iter_mut().zip(&row[..low]) {
                    *f *= r;
                }
            }
            linear.set(all, &one[..low]);
            multiply(psi, &self.pairs, linear);
        };
        if psi.len() <= GRAIN {
            let mut linear = Table::new(size);
            for (high, psi) in psi.chunks_exact_mut(size).enumerate() {
                block(&mut linear, high, psi);
            }
        } else {
            psi.par_chunks_exact_mut(size)
                .with_min_len(GRAIN / size)
                .enumerate()
                .for_each_init(|| Table::new(size), |t, (high, psi)| block(t, high, psi));
        }
    }
}

/// Phases for the lowest bits, real and imaginary parts apart.
struct Table {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Table {
    fn new(size: usize) -> Self {
        Self {
            re: vec![0.0; size],
            im: vec![0.0; size],
        }
    }

    /// `first` times the product of the factors whose bit is set.
    fn set(&mut self, first: C, factors: &[C]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { set_avx2(self, first, factors) };
        }
        set_here(self, first, factors);
    }

    /// The second half of `2 * size` numbers: the first half times `row`.
    fn double(&mut self, row: &Table, size: usize) {
        let (re, more_re) = self.re.split_at_mut(size);
        let (im, more_im) = self.im.split_at_mut(size);
        let (more_re, more_im) = (&mut more_re[..size], &mut more_im[..size]);
        let (row_re, row_im) = (&row.re[..size], &row.im[..size]);
        for j in 0..size {
            more_re[j] = re[j] * row_re[j] - im[j] * row_im[j];
            more_im[j] = re[j] * row_im[j] + im[j] * row_re[j];
        }
    }
}

#[inline(always)]
fn set_here(table: &mut Table, first: C, factors: &[C]) {
    (table.re[0], table.im[0]) = (first.re, first.im);
    for (q, f) in factors.iter().enumerate() {
        let size = 1 << q;
        let (re, more_re) = table.re.split_at_mut(size);
        let (im, more_im) = table.im.split_at_mut(size);
        let (more_re, more_im) = (&mut more_re[..size], &mut more_im[..size]);
        for j in 0..size {
            more_re[j] = re[j] * f.re - im[j] * f.im;
            more_im[j] = re[j] * f.im + im[j] * f.re;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn set_avx2(table: &mut Table, first: C, factors: &[C]) {
    set_here(table, first, factors);
}

#[inline(always)]
fn multiply_here(psi: &mut [C], a: &Table, b: &Table) {
    let size = psi.len();
    let (a_re, a_im) = (&a.re[..size], &a.im[..size]);
    let (b_re, b_im) = (&b.re[..size], &b.im[..size]);
    for j in 0..size {
        let re = a_re[j] * b_re[j] - a_im[j] * b_im[j];
        let im = a_re[j] * b_im[j] + a_im[j] * b_re[j];
        let v = psi[j];
        psi[j] = C::new(v.re * re - v.im * im, v.re * im + v.im * re);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn multiply_avx2(psi: &mut [C], a: &Table, b: &Table) {
    multiply_here(psi, a, b);
}

fn multiply(psi: &mut [C], a: &Table, b: &Table) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { multiply_avx2(psi, a, b) };
    }
    multiply_here(psi, a, b);
}

/// Pieces of so many qubits (32 KB) stay in the fastest memory of the processor.
const NEAR: usize = 11;

/// Hadamard gates on `qubits` (all different) without the factor `2^(-1/2)` of each.
pub(crate) fn hadamards(psi: &mut [C], qubits: &mut [usize]) {
    qubits.sort_unstable();
    let near = qubits.partition_point(|&q| q < NEAR);
    let (low, high) = qubits.split_at(near);
    let size = psi.len().min(1 << NEAR);
    let wide = psi.len() > GRAIN;
    if !low.is_empty() && wide {
        psi.par_chunks_exact_mut(size)
            .with_min_len(GRAIN / size)
            .for_each(|part| sums(part, low));
    } else if !low.is_empty() {
        psi.chunks_exact_mut(size).for_each(|part| sums(part, low));
    }
    if high.is_empty() {
        return;
    }
    if !wide {
        return high.chunks(3).for_each(|on| together(psi, on));
    }
    // All amplitudes with the same bits outside of `on` are one task; tasks share no
    // amplitude, but their amplitudes lie apart. So cut into slices and sort these.
    for on in high.chunks(3) {
        let first = 1 << on[0];
        let step = first.min(1 << NEAR);
        let runs = 1 << on.len();
        let mut groups: Vec<Vec<&mut [C]>> = Vec::new();
        groups.resize_with(psi.len() / step / runs, || Vec::with_capacity(runs));
        for (number, slice) in psi.chunks_exact_mut(step).enumerate() {
            groups[without(number * step, on) / step].push(slice);
        }
        groups
            .par_iter_mut()
            .with_min_len((GRAIN / step / runs).max(1))
            .for_each(|slices| join(slices));
    }
}

/// `index` without the bits `on`, which are sorted.
fn without(index: usize, on: &[usize]) -> usize {
    on.iter().rev().fold(index, |index, &q| {
        (index >> (q + 1) << q) | (index & ((1 << q) - 1))
    })
}

/// The same as above for a small vector: up to three qubits in one pass.
fn together(psi: &mut [C], on: &[usize]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { pass_avx2(psi, on) };
    }
    pass_here(psi, on);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pass_avx2(psi: &mut [C], on: &[usize]) {
    pass_here(psi, on);
}

#[inline(always)]
fn pass_here(psi: &mut [C], on: &[usize]) {
    match *on {
        [a] => one_qubit(psi, 1 << a),
        [a, b] => two_qubits(psi, 1 << a, 1 << b),
        [a, b, c] => three_qubits(psi, 1 << a, 1 << b, 1 << c),
        _ => unreachable!("one to three qubits"),
    }
}

#[inline(always)]
fn sums_here(psi: &mut [C], qubits: &[usize]) {
    let (threes, rest) = qubits.as_chunks::<3>();
    for on in threes {
        if *on == [0, 1, 2] {
            psi.as_chunks_mut::<8>().0.iter_mut().for_each(lowest_three);
        } else {
            pass_here(psi, on);
        }
    }
    if !rest.is_empty() {
        pass_here(psi, rest);
    }
}

/// Qubits 0, 1 and 2, written so that the compiler works on two numbers at once.
#[inline(always)]
fn lowest_three(v: &mut [C; 8]) {
    type Two = [f64; 4];
    let plus = |x: Two, y: Two| -> Two { std::array::from_fn(|k| x[k] + y[k]) };
    let minus = |x: Two, y: Two| -> Two { std::array::from_fn(|k| x[k] - y[k]) };
    let load = |k: usize| -> Two { [v[k].re, v[k].im, v[k + 1].re, v[k + 1].im] };
    let (a, b, c, d) = (load(0), load(2), load(4), load(6));
    // qubit 2, then qubit 1, then the two numbers of each part
    let (a, c, b, d) = (plus(a, c), minus(a, c), plus(b, d), minus(b, d));
    let parts = [plus(a, b), minus(a, b), plus(c, d), minus(c, d)];
    for (out, x) in v.as_chunks_mut::<2>().0.iter_mut().zip(parts) {
        let other = [x[2], x[3], x[0], x[1]];
        let signed = [x[0], x[1], -x[2], -x[3]];
        let y = plus(other, signed);
        *out = [C::new(y[0], y[1]), C::new(y[2], y[3])];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sums_avx2(psi: &mut [C], qubits: &[usize]) {
    sums_here(psi, qubits);
}

fn sums(psi: &mut [C], qubits: &[usize]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { sums_avx2(psi, qubits) };
    }
    sums_here(psi, qubits);
}

/// The pass for slices that lie apart: 2, 4 or 8 of them.
fn join(slices: &mut [&mut [C]]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { join_avx2(slices) };
    }
    join_here(slices);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn join_avx2(slices: &mut [&mut [C]]) {
    join_here(slices);
}

#[inline(always)]
fn join_here(slices: &mut [&mut [C]]) {
    match slices {
        [a, b] => two(a, b),
        [a, b, c, d] => four(a, b, c, d),
        [a, b, c, d, e, f, g, h] => eight([a, b, c, d, e, f, g, h]),
        _ => unreachable!("2, 4 or 8 slices"),
    }
}

#[inline(always)]
fn one_qubit(psi: &mut [C], inner: usize) {
    for block in psi.chunks_exact_mut(2 * inner) {
        let (x, y) = block.split_at_mut(inner);
        two(x, y);
    }
}

/// Qubits with the bits `inner < outer`, in one pass.
#[inline(always)]
fn two_qubits(psi: &mut [C], inner: usize, outer: usize) {
    for block in psi.chunks_exact_mut(2 * outer) {
        let (low, high) = block.split_at_mut(outer);
        let runs = low
            .chunks_exact_mut(2 * inner)
            .zip(high.chunks_exact_mut(2 * inner));
        for (low, high) in runs {
            let ((a, b), (c, d)) = (low.split_at_mut(inner), high.split_at_mut(inner));
            four(a, b, c, d);
        }
    }
}

/// Qubits with the bits `inner < middle < outer`, in one pass.
#[inline(always)]
fn three_qubits(psi: &mut [C], inner: usize, middle: usize, outer: usize) {
    for block in psi.chunks_exact_mut(2 * outer) {
        let (low, high) = block.split_at_mut(outer);
        let blocks = low
            .chunks_exact_mut(2 * middle)
            .zip(high.chunks_exact_mut(2 * middle));
        for (low, high) in blocks {
            let (v0, v1) = low.split_at_mut(middle);
            let (v2, v3) = high.split_at_mut(middle);
            let runs = v0
                .chunks_exact_mut(2 * inner)
                .zip(v1.chunks_exact_mut(2 * inner))
                .zip(v2.chunks_exact_mut(2 * inner))
                .zip(v3.chunks_exact_mut(2 * inner));
            for (((v0, v1), v2), v3) in runs {
                let ((a, b), (c, d)) = (v0.split_at_mut(inner), v1.split_at_mut(inner));
                let ((e, f), (g, h)) = (v2.split_at_mut(inner), v3.split_at_mut(inner));
                eight([a, b, c, d, e, f, g, h]);
            }
        }
    }
}

#[inline(always)]
fn two(a: &mut [C], b: &mut [C]) {
    for (a, b) in a.iter_mut().zip(b) {
        (*a, *b) = (*a + *b, *a - *b);
    }
}

#[inline(always)]
fn four(a: &mut [C], b: &mut [C], c: &mut [C], d: &mut [C]) {
    for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
        [*a, *b, *c, *d] = quad([*a, *b, *c, *d]);
    }
}

#[inline(always)]
fn quad([a, b, c, d]: [C; 4]) -> [C; 4] {
    let (p, q, r, s) = (a + b, a - b, c + d, c - d);
    [p + r, q + s, p - r, q - s]
}

#[inline(always)]
fn eight([a, b, c, d, e, f, g, h]: [&mut [C]; 8]) {
    let size = a.len();
    let (b, c, d) = (&mut b[..size], &mut c[..size], &mut d[..size]);
    let (e, f) = (&mut e[..size], &mut f[..size]);
    let (g, h) = (&mut g[..size], &mut h[..size]);
    for j in 0..size {
        let low = quad([a[j], b[j], c[j], d[j]]);
        let high = quad([e[j], f[j], g[j], h[j]]);
        (a[j], e[j]) = (low[0] + high[0], low[0] - high[0]);
        (b[j], f[j]) = (low[1] + high[1], low[1] - high[1]);
        (c[j], g[j]) = (low[2] + high[2], low[2] - high[2]);
        (d[j], h[j]) = (low[3] + high[3], low[3] - high[3]);
    }
}
