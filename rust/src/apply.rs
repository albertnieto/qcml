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

//! A small matrix on some bits of the index of a long vector.
//!
//! A state vector of `n` qubits has `n` bits; a density matrix, read row by row, has
//! `2n`. The result is written piece by piece, so that each piece stays in the fast
//! memory of the processor and pieces can run on different cores.

use num_complex::Complex;
use rayon::prelude::*;

pub type C = Complex<f64>;
pub const ZERO: C = C::new(0.0, 0.0);

/// A piece has at most this many bits (2048 numbers, 32 KB).
const PIECE: usize = 11;
/// Vectors of fewer bits than this run on one core.
const PARALLEL: usize = 16;

/// One number of the matrix that is not zero: `out += factor * x[from ...]`.
struct Term {
    /// The input's bits above the piece, and in it.
    high: usize,
    low: usize,
    factor: C,
}

/// The rows of the matrix with one setting of the bits above the piece.
struct Rows {
    high: usize,
    /// Bits in the piece, and what is added up there.
    each: Vec<(usize, Vec<Term>)>,
}

struct Plan {
    piece: usize,
    /// All bits of the vector's index that the matrix uses.
    mask: usize,
    rows: Vec<Rows>,
    /// Every index in the piece without the matrix's bits, in steps of `run`.
    starts: Vec<usize>,
    /// So many neighbours have the same bits of the matrix.
    run: usize,
}

impl Plan {
    /// `places[0]` is the most significant bit of the matrix's index.
    fn new(bits: usize, places: &[usize], matrix: &[C]) -> Self {
        let size = 1 << places.len();
        let piece = bits.min(PIECE);
        let inside = (1 << piece) - 1;
        let spread = |index: usize| -> usize {
            let last = places.len() - 1;
            let bit = |(k, place): (usize, &usize)| ((index >> (last - k)) & 1) << place;
            places.iter().enumerate().map(bit).sum()
        };
        let mask = spread(size - 1);
        let mut rows: Vec<Rows> = Vec::new();
        for (index, line) in matrix.chunks_exact(size).enumerate() {
            let to = spread(index);
            let used = line.iter().enumerate().filter(|(_, f)| **f != ZERO);
            let terms = used
                .map(|(from, &factor)| Term {
                    high: spread(from) & !inside,
                    low: spread(from) & inside,
                    factor,
                })
                .collect();
            let high = to & !inside;
            let entry = (to & inside, terms);
            match rows.iter_mut().find(|r| r.high == high) {
                Some(found) => found.each.push(entry),
                None => rows.push(Rows {
                    high,
                    each: vec![entry],
                }),
            }
        }
        let lowest = places.iter().copied().min().unwrap_or(piece).min(piece);
        let run = 1 << lowest;
        let starts = (0..=inside)
            .step_by(run)
            .filter(|s| s & mask == 0)
            .collect();
        Self {
            piece,
            mask,
            rows,
            starts,
            run,
        }
    }

    #[inline(always)]
    fn piece_here(&self, number: usize, out: &mut [C], x: &[C]) {
        let index = number << self.piece;
        let found = self.rows.iter().find(|r| r.high == index & self.mask);
        let rows = found.expect("every setting of the bits has rows");
        let rest = index & !self.mask;
        let part = |t: &Term| {
            let start = rest + t.high;
            &x[start..start + (1 << self.piece)]
        };
        for (to, terms) in &rows.each {
            match terms.as_slice() {
                [] => self
                    .starts
                    .iter()
                    .for_each(|s| out[s + to..][..self.run].fill(ZERO)),
                // Short runs: finish one number before the next.
                [a] if self.run < 4 => {
                    self.each_number(out, *to, |s| a.factor * part(a)[s + a.low])
                }
                [a, b] if self.run < 4 => {
                    let (xa, xb) = (part(a), part(b));
                    self.each_number(out, *to, |s| {
                        a.factor * xa[s + a.low] + b.factor * xb[s + b.low]
                    });
                }
                terms if self.run < 4 => self.each_number(out, *to, |s| {
                    let value = |t: &Term| t.factor * x[rest + t.high + t.low + s];
                    terms.iter().map(value).fold(ZERO, |a, b| a + b)
                }),
                // Long runs: the processor works on several neighbours at once.
                terms => {
                    for (k, t) in terms.iter().enumerate() {
                        let from = part(t);
                        for &s in &self.starts {
                            let out = &mut out[s + to..][..self.run];
                            add(out, &from[s + t.low..][..self.run], t.factor, k == 0);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn each_number(&self, out: &mut [C], to: usize, value: impl Fn(usize) -> C) {
        for &start in &self.starts {
            for s in start..start + self.run {
                out[s + to] = value(s);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn piece_avx2(&self, number: usize, out: &mut [C], x: &[C]) {
        self.piece_here(number, out, x);
    }

    fn piece(&self, number: usize, out: &mut [C], x: &[C]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { self.piece_avx2(number, out, x) };
        }
        self.piece_here(number, out, x);
    }
}

/// `out = factor * x` for the first term and `out += factor * x` for the others.
#[inline(always)]
fn add(out: &mut [C], x: &[C], factor: C, first: bool) {
    let (re, im) = (factor.re, factor.im);
    let pairs = out.iter_mut().zip(x);
    match (first, im == 0.0) {
        (true, true) => pairs.for_each(|(o, x)| *o = C::new(re * x.re, re * x.im)),
        (true, false) => pairs.for_each(|(o, x)| *o = factor * x),
        (false, true) => pairs.for_each(|(o, x)| {
            o.re += re * x.re;
            o.im += re * x.im;
        }),
        (false, false) => pairs.for_each(|(o, x)| {
            o.re += re * x.re - im * x.im;
            o.im += re * x.im + im * x.re;
        }),
    }
}

/// `out = M x`, where `M` acts on the bits `places` of the index, which has `bits` bits.
pub fn apply(x: &[C], out: &mut [C], bits: usize, places: &[usize], matrix: &[C]) {
    let plan = Plan::new(bits, places, matrix);
    let size = 1 << plan.piece;
    if bits < PARALLEL {
        for (number, out) in out.chunks_exact_mut(size).enumerate() {
            plan.piece(number, out, x);
        }
    } else {
        out.par_chunks_exact_mut(size)
            .with_min_len(4)
            .enumerate()
            .for_each(|(number, out)| plan.piece(number, out, x));
    }
}
