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

//! One gate on a small state vector, on one thread.
//!
//! The vector is cut into the runs of neighbours on which the gate does the same
//! thing, so that no index is tested and a control skips half of the work.

use crate::apply::C;
use crate::state::{CP, CRZ, CX, CZ, H, P, RX, RY, RZ, RZZ, SWAP, X, Z};

/// Calls `f` with the runs where `qubit` is 0 and 1.
#[inline(always)]
fn halves(psi: &mut [C], qubit: usize, mut f: impl FnMut(&mut [C], &mut [C])) {
    let half = 1usize << qubit;
    for block in psi.chunks_exact_mut(2 * half) {
        let (low, high) = block.split_at_mut(half);
        f(low, high);
    }
}

/// Calls `f` with the runs where `(a, b)` is `00`, `01`, `10` and `11`.
#[inline(always)]
fn quarters(
    psi: &mut [C],
    a: usize,
    b: usize,
    mut f: impl FnMut(&mut [C], &mut [C], &mut [C], &mut [C]),
) {
    let (inner, outer) = (1usize << a.min(b), 1usize << a.max(b));
    for block in psi.chunks_exact_mut(2 * outer) {
        let (low, high) = block.split_at_mut(outer);
        let pairs = low
            .chunks_exact_mut(2 * inner)
            .zip(high.chunks_exact_mut(2 * inner));
        for (low, high) in pairs {
            let (v00, one_inner) = low.split_at_mut(inner);
            let (one_outer, v11) = high.split_at_mut(inner);
            if a > b {
                f(v00, one_inner, one_outer, v11);
            } else {
                f(v00, one_outer, one_inner, v11);
            }
        }
    }
}

#[inline(always)]
fn scale(run: &mut [C], factor: C) {
    for v in run {
        *v = C::new(
            v.re * factor.re - v.im * factor.im,
            v.re * factor.im + v.im * factor.re,
        );
    }
}

#[inline(always)]
fn negate(run: &mut [C]) {
    for v in run {
        *v = -*v;
    }
}

#[inline(always)]
fn apply_here(psi: &mut [C], kind: u8, a: usize, b: usize, theta: f64) {
    let (s, c) = (0.5 * theta).sin_cos();
    let (up, down) = (C::new(c, -s), C::new(c, s));
    let phase = C::new(theta.cos(), theta.sin());
    match kind {
        RX => halves(psi, a, |low, high| {
            for (x, y) in low.iter_mut().zip(high) {
                let (p, q) = (*x, *y);
                *x = C::new(c * p.re + s * q.im, c * p.im - s * q.re);
                *y = C::new(c * q.re + s * p.im, c * q.im - s * p.re);
            }
        }),
        RY => halves(psi, a, |low, high| {
            for (x, y) in low.iter_mut().zip(high) {
                let (p, q) = (*x, *y);
                *x = C::new(c * p.re - s * q.re, c * p.im - s * q.im);
                *y = C::new(s * p.re + c * q.re, s * p.im + c * q.im);
            }
        }),
        H => halves(psi, a, |low, high| {
            let h = std::f64::consts::FRAC_1_SQRT_2;
            for (x, y) in low.iter_mut().zip(high) {
                let (p, q) = (*x, *y);
                *x = (p + q) * h;
                *y = (p - q) * h;
            }
        }),
        X => halves(psi, a, |low, high| low.swap_with_slice(high)),
        Z => halves(psi, a, |_, high| negate(high)),
        P => halves(psi, a, |_, high| scale(high, phase)),
        RZ => halves(psi, a, |low, high| {
            scale(low, up);
            scale(high, down);
        }),
        CX => quarters(psi, a, b, |_, _, v10, v11| v10.swap_with_slice(v11)),
        SWAP => quarters(psi, a, b, |_, v01, v10, _| v01.swap_with_slice(v10)),
        CZ => quarters(psi, a, b, |_, _, _, v11| negate(v11)),
        CP => quarters(psi, a, b, |_, _, _, v11| scale(v11, phase)),
        CRZ => quarters(psi, a, b, |_, _, v10, v11| {
            scale(v10, up);
            scale(v11, down);
        }),
        RZZ => quarters(psi, a, b, |v00, v01, v10, v11| {
            scale(v00, up);
            scale(v01, down);
            scale(v10, down);
            scale(v11, up);
        }),
        _ => unreachable!("the caller handles the other gates"),
    }
}

/// `(Re, Im)` of `<x|y>`.
#[inline(always)]
fn dot(x: &[C], y: &[C]) -> (f64, f64) {
    const LANES: usize = 4;
    let (mut re, mut im) = ([0.0; LANES], [0.0; LANES]);
    let (x_runs, y_runs) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    let rest = x_runs.1.iter().zip(y_runs.1);
    for (x, y) in x_runs.0.iter().zip(y_runs.0) {
        for k in 0..LANES {
            re[k] += x[k].re * y[k].re + x[k].im * y[k].im;
            im[k] += x[k].re * y[k].im - x[k].im * y[k].re;
        }
    }
    for (x, y) in rest {
        re[0] += x.re * y.re + x.im * y.im;
        im[0] += x.re * y.im - x.im * y.re;
    }
    (re.iter().sum(), im.iter().sum())
}

#[inline(always)]
fn overlap_here(lam: &[C], psi: &[C], kind: u8, a: usize, b: usize) -> f64 {
    let mut total = 0.0;
    if matches!(kind, RX | RY | RZ | P) {
        let half = 1usize << a;
        let blocks = lam.chunks_exact(2 * half).zip(psi.chunks_exact(2 * half));
        for (l, p) in blocks {
            let ((l0, l1), (p0, p1)) = (l.split_at(half), p.split_at(half));
            total += match kind {
                RX => dot(l0, p1).1 + dot(l1, p0).1,
                RY => dot(l1, p0).0 - dot(l0, p1).0,
                RZ => dot(l0, p0).1 - dot(l1, p1).1,
                _ => -2.0 * dot(l1, p1).1,
            };
        }
        return total;
    }
    let (inner, outer) = (1usize << a.min(b), 1usize << a.max(b));
    // where a is 1 and b is 0, and the other way round
    let (at_a, at_b) = (1usize << a, 1usize << b);
    for start in (0..psi.len()).step_by(2 * outer) {
        for at in (start..start + outer).step_by(2 * inner) {
            let im = |from: usize| dot(&lam[from..from + inner], &psi[from..from + inner]).1;
            total += match kind {
                RZZ => im(at) + im(at + at_a + at_b) - im(at + at_a) - im(at + at_b),
                CP => -2.0 * im(at + at_a + at_b),
                CRZ => im(at + at_a) - im(at + at_a + at_b),
                _ => unreachable!("only rotations carry parameters"),
            };
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn apply_avx2(psi: &mut [C], kind: u8, a: usize, b: usize, theta: f64) {
    apply_here(psi, kind, a, b, theta);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn overlap_avx2(lam: &[C], psi: &[C], kind: u8, a: usize, b: usize) -> f64 {
    overlap_here(lam, psi, kind, a, b)
}

/// Apply a gate to `(a, b)`; gates on one qubit use `a` only. Not for `ccx`.
pub fn apply(psi: &mut [C], kind: u8, a: usize, b: usize, theta: f64) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { apply_avx2(psi, kind, a, b, theta) };
    }
    apply_here(psi, kind, a, b, theta);
}

/// `2 Re <lam| (dU/dtheta) U^+ |psi>` for a gate with a parameter.
pub fn overlap(lam: &[C], psi: &[C], kind: u8, a: usize, b: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { overlap_avx2(lam, psi, kind, a, b) };
    }
    overlap_here(lam, psi, kind, a, b)
}
