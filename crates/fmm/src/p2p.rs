//! P2P direct kernel: mutual Newton's-third-law-exact pair summation.
//!
//! SoA slots, FP64 accumulation, rsqrt+NR reciprocal sqrt. Two paths:
//!   - scalar (portable, exact reference)
//!   - AVX-512 (8 FP64 lanes/iter, runtime-dispatched)
//! Both compute the *same* mutual update: a_i += m_j·d/r³, a_j -= m_i·d/r³
//! with the identical dx/dy/dz and inv3 on both sides, so the total force
//! vanishes to machine precision in either path.

use crate::bodies::{BodyAccumView, BodyCoords};

/// Scalar mutual kernel for one leaf cell (i < j pairs).
pub fn p2p_self_scalar(coords: &BodyCoords, accum: &mut BodyAccumView, first: usize, count: usize) {
    for i in 0..count {
        let xi = coords.x[first + i];
        let yi = coords.y[first + i];
        let zi = coords.z[first + i];
        let mi = coords.m[first + i];
        let mut axi = 0.0;
        let mut ayi = 0.0;
        let mut azi = 0.0;
        let mut poti = 0.0;
        for j in i + 1..count {
            let dx = coords.x[first + j] - xi;
            let dy = coords.y[first + j] - yi;
            let dz = coords.z[first + j] - zi;
            let r2 = dx * dx + dy * dy + dz * dz;
            let inv = 1.0 / r2.sqrt();
            let inv3 = inv * inv * inv;
            let mj = coords.m[first + j];
            axi += mj * inv3 * dx;
            ayi += mj * inv3 * dy;
            azi += mj * inv3 * dz;
            poti += mj * inv;
            let fm = mi * inv3;
            accum.ax[first + j] -= fm * dx;
            accum.ay[first + j] -= fm * dy;
            accum.az[first + j] -= fm * dz;
            accum.pot[first + j] += mi * inv;
        }
        accum.ax[first + i] += axi;
        accum.ay[first + i] += ayi;
        accum.az[first + i] += azi;
        accum.pot[first + i] += poti;
    }
}

/// Scalar mutual kernel between two leaf cells (all i × j pairs).
pub fn p2p_pair_scalar(
    coords: &BodyCoords, accum: &mut BodyAccumView,
    a_first: usize,
    a_count: usize,
    b_first: usize,
    b_count: usize,
) {
    for i in 0..a_count {
        let xi = coords.x[a_first + i];
        let yi = coords.y[a_first + i];
        let zi = coords.z[a_first + i];
        let mi = coords.m[a_first + i];
        let mut axi = 0.0;
        let mut ayi = 0.0;
        let mut azi = 0.0;
        let mut poti = 0.0;
        for j in 0..b_count {
            let dx = coords.x[b_first + j] - xi;
            let dy = coords.y[b_first + j] - yi;
            let dz = coords.z[b_first + j] - zi;
            let r2 = dx * dx + dy * dy + dz * dz;
            let inv = 1.0 / r2.sqrt();
            let inv3 = inv * inv * inv;
            let mj = coords.m[b_first + j];
            axi += mj * inv3 * dx;
            ayi += mj * inv3 * dy;
            azi += mj * inv3 * dz;
            poti += mj * inv;
            let fm = mi * inv3;
            accum.ax[b_first + j] -= fm * dx;
            accum.ay[b_first + j] -= fm * dy;
            accum.az[b_first + j] -= fm * dz;
            accum.pot[b_first + j] += mi * inv;
        }
        accum.ax[a_first + i] += axi;
        accum.ay[a_first + i] += ayi;
        accum.az[a_first + i] += azi;
        accum.pot[a_first + i] += poti;
    }
}

/// Scalar mutual update for a single pair; shared by the AVX-512 kernels' tails.
#[inline(always)]
fn scalar_mutual(coords: &BodyCoords, accum: &mut BodyAccumView, first: usize, i: usize, j: usize) {
    let dx = coords.x[first + j] - coords.x[first + i];
    let dy = coords.y[first + j] - coords.y[first + i];
    let dz = coords.z[first + j] - coords.z[first + i];
    let r2 = dx * dx + dy * dy + dz * dz;
    let inv = 1.0 / r2.sqrt();
    let inv3 = inv * inv * inv;
    let mi = coords.m[first + i];
    let mj = coords.m[first + j];
    accum.ax[first + i] += mj * inv3 * dx;
    accum.ay[first + i] += mj * inv3 * dy;
    accum.az[first + i] += mj * inv3 * dz;
    accum.pot[first + i] += mj * inv;
    let fm = mi * inv3;
    accum.ax[first + j] -= fm * dx;
    accum.ay[first + j] -= fm * dy;
    accum.az[first + j] -= fm * dz;
    accum.pot[first + j] += mi * inv;
}

/// AVX-512 FP64 kernel for one leaf cell, i-unrolled 2. j-lanes start at i+1 so
/// every full block is a valid pair; the intra-pair (i0,i1) is scalar and the
/// final partial block uses masked lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn p2p_self_avx512(coords: &BodyCoords, accum: &mut BodyAccumView, first: usize, count: usize) {
    use std::arch::x86_64::*;
    let three = _mm512_set1_pd(3.0);
    let half = _mm512_set1_pd(0.5);
    let zero = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 2 <= count {
        let i0 = i;
        let i1 = i + 1;
        let x0 = _mm512_set1_pd(coords.x[first + i0]);
        let y0 = _mm512_set1_pd(coords.y[first + i0]);
        let z0 = _mm512_set1_pd(coords.z[first + i0]);
        let x1 = _mm512_set1_pd(coords.x[first + i1]);
        let y1 = _mm512_set1_pd(coords.y[first + i1]);
        let z1 = _mm512_set1_pd(coords.z[first + i1]);
        let m0 = _mm512_set1_pd(coords.m[first + i0]);
        let m1 = _mm512_set1_pd(coords.m[first + i1]);
        let mut a0x = zero;
        let mut a0y = zero;
        let mut a0z = zero;
        let mut p0 = zero;
        let mut a1x = zero;
        let mut a1y = zero;
        let mut a1z = zero;
        let mut p1 = zero;
        scalar_mutual(coords, accum, first, i0, i1);
        let mut jj = i1 + 1;
        while jj + 8 <= count {
            let o = jj;
            let xb = _mm512_loadu_pd(coords.x.as_ptr().add(first + o));
            let yb = _mm512_loadu_pd(coords.y.as_ptr().add(first + o));
            let zb = _mm512_loadu_pd(coords.z.as_ptr().add(first + o));
            let mb = _mm512_loadu_pd(coords.m.as_ptr().add(first + o));
            let dx0 = _mm512_sub_pd(xb, x0);
            let dy0 = _mm512_sub_pd(yb, y0);
            let dz0 = _mm512_sub_pd(zb, z0);
            let r2 = _mm512_fmadd_pd(dz0, dz0, _mm512_fmadd_pd(dy0, dy0, _mm512_mul_pd(dx0, dx0)));
            let inv = _mm512_rsqrt14_pd(r2);
            let inv = _mm512_mul_pd(
                _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
                half,
            );
            let inv = _mm512_mul_pd(
                _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
                half,
            );
            let inv3 = _mm512_mul_pd(_mm512_mul_pd(inv, inv), inv);
            let f = _mm512_mul_pd(mb, inv3);
            a0x = _mm512_fmadd_pd(f, dx0, a0x);
            a0y = _mm512_fmadd_pd(f, dy0, a0y);
            a0z = _mm512_fmadd_pd(f, dz0, a0z);
            p0 = _mm512_fmadd_pd(mb, inv, p0);
            let fm0 = _mm512_mul_pd(m0, inv3);
            let dx1 = _mm512_sub_pd(xb, x1);
            let dy1 = _mm512_sub_pd(yb, y1);
            let dz1 = _mm512_sub_pd(zb, z1);
            let r2b = _mm512_fmadd_pd(dz1, dz1, _mm512_fmadd_pd(dy1, dy1, _mm512_mul_pd(dx1, dx1)));
            let invb = _mm512_rsqrt14_pd(r2b);
            let invb = _mm512_mul_pd(
                _mm512_mul_pd(
                    invb,
                    _mm512_fnmadd_pd(_mm512_mul_pd(invb, invb), r2b, three),
                ),
                half,
            );
            let invb = _mm512_mul_pd(
                _mm512_mul_pd(
                    invb,
                    _mm512_fnmadd_pd(_mm512_mul_pd(invb, invb), r2b, three),
                ),
                half,
            );
            let inv3b = _mm512_mul_pd(_mm512_mul_pd(invb, invb), invb);
            let fb = _mm512_mul_pd(mb, inv3b);
            a1x = _mm512_fmadd_pd(fb, dx1, a1x);
            a1y = _mm512_fmadd_pd(fb, dy1, a1y);
            a1z = _mm512_fmadd_pd(fb, dz1, a1z);
            p1 = _mm512_fmadd_pd(mb, invb, p1);
            let fm1 = _mm512_mul_pd(m1, inv3b);
            let axj = _mm512_loadu_pd(accum.ax.as_ptr().add(first + o));
            _mm512_storeu_pd(
                accum.ax.as_mut_ptr().add(first + o),
                _mm512_fnmadd_pd(fm0, dx0, _mm512_fnmadd_pd(fm1, dx1, axj)),
            );
            let ayj = _mm512_loadu_pd(accum.ay.as_ptr().add(first + o));
            _mm512_storeu_pd(
                accum.ay.as_mut_ptr().add(first + o),
                _mm512_fnmadd_pd(fm0, dy0, _mm512_fnmadd_pd(fm1, dy1, ayj)),
            );
            let azj = _mm512_loadu_pd(accum.az.as_ptr().add(first + o));
            _mm512_storeu_pd(
                accum.az.as_mut_ptr().add(first + o),
                _mm512_fnmadd_pd(fm0, dz0, _mm512_fnmadd_pd(fm1, dz1, azj)),
            );
            let pj = _mm512_loadu_pd(accum.pot.as_ptr().add(first + o));
            _mm512_storeu_pd(
                accum.pot.as_mut_ptr().add(first + o),
                _mm512_fmadd_pd(m0, inv, _mm512_fmadd_pd(m1, invb, pj)),
            );
            jj += 8;
        }
        if jj < count {
            let rem = count - jj;
            let k = ((1u32 << rem) - 1) as __mmask8;
            let o = first + jj;
            let xb = _mm512_maskz_loadu_pd(k, coords.x.as_ptr().add(o));
            let yb = _mm512_maskz_loadu_pd(k, coords.y.as_ptr().add(o));
            let zb = _mm512_maskz_loadu_pd(k, coords.z.as_ptr().add(o));
            let mb = _mm512_maskz_loadu_pd(k, coords.m.as_ptr().add(o));

            let dx0 = _mm512_sub_pd(xb, x0);
            let dy0 = _mm512_sub_pd(yb, y0);
            let dz0 = _mm512_sub_pd(zb, z0);
            let r2 = _mm512_fmadd_pd(dz0, dz0, _mm512_fmadd_pd(dy0, dy0, _mm512_mul_pd(dx0, dx0)));
            let inv = _mm512_rsqrt14_pd(r2);
            let inv = _mm512_mul_pd(
                _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
                half,
            );
            let inv = _mm512_mul_pd(
                _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
                half,
            );
            let inv3 = _mm512_mul_pd(_mm512_mul_pd(inv, inv), inv);
            let f = _mm512_mul_pd(mb, inv3);
            a0x = _mm512_mask3_fmadd_pd(f, dx0, a0x, k);
            a0y = _mm512_mask3_fmadd_pd(f, dy0, a0y, k);
            a0z = _mm512_mask3_fmadd_pd(f, dz0, a0z, k);
            p0 = _mm512_mask3_fmadd_pd(mb, inv, p0, k);
            let fm0 = _mm512_mul_pd(m0, inv3);
            let mut dax = _mm512_mul_pd(fm0, dx0);
            let mut day = _mm512_mul_pd(fm0, dy0);
            let mut daz = _mm512_mul_pd(fm0, dz0);
            let mut dpot = _mm512_mul_pd(m0, inv);

            let dx1 = _mm512_sub_pd(xb, x1);
            let dy1 = _mm512_sub_pd(yb, y1);
            let dz1 = _mm512_sub_pd(zb, z1);
            let r2b = _mm512_fmadd_pd(dz1, dz1, _mm512_fmadd_pd(dy1, dy1, _mm512_mul_pd(dx1, dx1)));
            let invb = _mm512_rsqrt14_pd(r2b);
            let invb = _mm512_mul_pd(
                _mm512_mul_pd(
                    invb,
                    _mm512_fnmadd_pd(_mm512_mul_pd(invb, invb), r2b, three),
                ),
                half,
            );
            let invb = _mm512_mul_pd(
                _mm512_mul_pd(
                    invb,
                    _mm512_fnmadd_pd(_mm512_mul_pd(invb, invb), r2b, three),
                ),
                half,
            );
            let inv3b = _mm512_mul_pd(_mm512_mul_pd(invb, invb), invb);
            let fb = _mm512_mul_pd(mb, inv3b);
            a1x = _mm512_mask3_fmadd_pd(fb, dx1, a1x, k);
            a1y = _mm512_mask3_fmadd_pd(fb, dy1, a1y, k);
            a1z = _mm512_mask3_fmadd_pd(fb, dz1, a1z, k);
            p1 = _mm512_mask3_fmadd_pd(mb, invb, p1, k);
            let fm1 = _mm512_mul_pd(m1, inv3b);
            dax = _mm512_fmadd_pd(fm1, dx1, dax);
            day = _mm512_fmadd_pd(fm1, dy1, day);
            daz = _mm512_fmadd_pd(fm1, dz1, daz);
            dpot = _mm512_fmadd_pd(m1, invb, dpot);

            let axj = _mm512_maskz_loadu_pd(k, accum.ax.as_ptr().add(o));
            _mm512_mask_storeu_pd(
                accum.ax.as_mut_ptr().add(o),
                k,
                _mm512_mask_sub_pd(axj, k, axj, dax),
            );
            let ayj = _mm512_maskz_loadu_pd(k, accum.ay.as_ptr().add(o));
            _mm512_mask_storeu_pd(
                accum.ay.as_mut_ptr().add(o),
                k,
                _mm512_mask_sub_pd(ayj, k, ayj, day),
            );
            let azj = _mm512_maskz_loadu_pd(k, accum.az.as_ptr().add(o));
            _mm512_mask_storeu_pd(
                accum.az.as_mut_ptr().add(o),
                k,
                _mm512_mask_sub_pd(azj, k, azj, daz),
            );
            let pj = _mm512_maskz_loadu_pd(k, accum.pot.as_ptr().add(o));
            _mm512_mask_storeu_pd(
                accum.pot.as_mut_ptr().add(o),
                k,
                _mm512_mask_add_pd(pj, k, pj, dpot),
            );
        }
        accum.ax[first + i0] += hsum512(a0x);
        accum.ay[first + i0] += hsum512(a0y);
        accum.az[first + i0] += hsum512(a0z);
        accum.pot[first + i0] += hsum512(p0);
        accum.ax[first + i1] += hsum512(a1x);
        accum.ay[first + i1] += hsum512(a1y);
        accum.az[first + i1] += hsum512(a1z);
        accum.pot[first + i1] += hsum512(p1);
        i += 2;
    }
    for i in i..count {
        for j in i + 1..count {
            scalar_mutual(coords, accum, first, i, j);
        }
    }
}

/// One source row against all targets, with a masked final chunk.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn p2p_pair_row_avx512(
    coords: &BodyCoords, accum: &mut BodyAccumView,
    ai: usize,
    b_first: usize,
    b_count: usize,
    three: std::arch::x86_64::__m512d,
    half: std::arch::x86_64::__m512d,
) {
    use std::arch::x86_64::*;
    let xi = _mm512_set1_pd(coords.x[ai]);
    let yi = _mm512_set1_pd(coords.y[ai]);
    let zi = _mm512_set1_pd(coords.z[ai]);
    let mi = coords.m[ai];
    let mut axacc = _mm512_setzero_pd();
    let mut ayacc = _mm512_setzero_pd();
    let mut azacc = _mm512_setzero_pd();
    let mut potacc = _mm512_setzero_pd();
    let mut jj = 0usize;
    while jj + 8 <= b_count {
        let bp = b_first + jj;
        let xb = _mm512_loadu_pd(coords.x.as_ptr().add(bp));
        let yb = _mm512_loadu_pd(coords.y.as_ptr().add(bp));
        let zb = _mm512_loadu_pd(coords.z.as_ptr().add(bp));
        let mb = _mm512_loadu_pd(coords.m.as_ptr().add(bp));
        let dx = _mm512_sub_pd(xb, xi);
        let dy = _mm512_sub_pd(yb, yi);
        let dz = _mm512_sub_pd(zb, zi);
        let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
        let inv = _mm512_rsqrt14_pd(r2);
        let inv = _mm512_mul_pd(
            _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
            half,
        );
        let inv = _mm512_mul_pd(
            _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
            half,
        );
        let inv3 = _mm512_mul_pd(_mm512_mul_pd(inv, inv), inv);
        let f = _mm512_mul_pd(mb, inv3);
        axacc = _mm512_fmadd_pd(f, dx, axacc);
        ayacc = _mm512_fmadd_pd(f, dy, ayacc);
        azacc = _mm512_fmadd_pd(f, dz, azacc);
        potacc = _mm512_fmadd_pd(mb, inv, potacc);
        let fm = _mm512_mul_pd(_mm512_set1_pd(mi), inv3);
        let axj = _mm512_loadu_pd(accum.ax.as_ptr().add(bp));
        _mm512_storeu_pd(accum.ax.as_mut_ptr().add(bp), _mm512_fnmadd_pd(fm, dx, axj));
        let ayj = _mm512_loadu_pd(accum.ay.as_ptr().add(bp));
        _mm512_storeu_pd(accum.ay.as_mut_ptr().add(bp), _mm512_fnmadd_pd(fm, dy, ayj));
        let azj = _mm512_loadu_pd(accum.az.as_ptr().add(bp));
        _mm512_storeu_pd(accum.az.as_mut_ptr().add(bp), _mm512_fnmadd_pd(fm, dz, azj));
        let pj = _mm512_loadu_pd(accum.pot.as_ptr().add(bp));
        _mm512_storeu_pd(
            accum.pot.as_mut_ptr().add(bp),
            _mm512_fmadd_pd(_mm512_set1_pd(mi), inv, pj),
        );
        jj += 8;
    }
    if jj < b_count {
        let rem = b_count - jj;
        let k = ((1u32 << rem) - 1) as __mmask8;
        let bp = b_first + jj;
        let xb = _mm512_maskz_loadu_pd(k, coords.x.as_ptr().add(bp));
        let yb = _mm512_maskz_loadu_pd(k, coords.y.as_ptr().add(bp));
        let zb = _mm512_maskz_loadu_pd(k, coords.z.as_ptr().add(bp));
        let mb = _mm512_maskz_loadu_pd(k, coords.m.as_ptr().add(bp));
        let dx = _mm512_sub_pd(xb, xi);
        let dy = _mm512_sub_pd(yb, yi);
        let dz = _mm512_sub_pd(zb, zi);
        let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
        let inv = _mm512_rsqrt14_pd(r2);
        let inv = _mm512_mul_pd(
            _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
            half,
        );
        let inv = _mm512_mul_pd(
            _mm512_mul_pd(inv, _mm512_fnmadd_pd(_mm512_mul_pd(inv, inv), r2, three)),
            half,
        );
        let inv3 = _mm512_mul_pd(_mm512_mul_pd(inv, inv), inv);
        let f = _mm512_mul_pd(mb, inv3);
        axacc = _mm512_mask3_fmadd_pd(f, dx, axacc, k);
        ayacc = _mm512_mask3_fmadd_pd(f, dy, ayacc, k);
        azacc = _mm512_mask3_fmadd_pd(f, dz, azacc, k);
        potacc = _mm512_mask3_fmadd_pd(mb, inv, potacc, k);
        let fm = _mm512_mul_pd(_mm512_set1_pd(mi), inv3);
        let axj = _mm512_maskz_loadu_pd(k, accum.ax.as_ptr().add(bp));
        let axj = _mm512_mask_sub_pd(axj, k, axj, _mm512_mul_pd(fm, dx));
        _mm512_mask_storeu_pd(accum.ax.as_mut_ptr().add(bp), k, axj);
        let ayj = _mm512_maskz_loadu_pd(k, accum.ay.as_ptr().add(bp));
        let ayj = _mm512_mask_sub_pd(ayj, k, ayj, _mm512_mul_pd(fm, dy));
        _mm512_mask_storeu_pd(accum.ay.as_mut_ptr().add(bp), k, ayj);
        let azj = _mm512_maskz_loadu_pd(k, accum.az.as_ptr().add(bp));
        let azj = _mm512_mask_sub_pd(azj, k, azj, _mm512_mul_pd(fm, dz));
        _mm512_mask_storeu_pd(accum.az.as_mut_ptr().add(bp), k, azj);
        let pj = _mm512_maskz_loadu_pd(k, accum.pot.as_ptr().add(bp));
        let pj = _mm512_mask_add_pd(pj, k, pj, _mm512_mul_pd(_mm512_set1_pd(mi), inv));
        _mm512_mask_storeu_pd(accum.pot.as_mut_ptr().add(bp), k, pj);
    }
    accum.ax[ai] += hsum512(axacc);
    accum.ay[ai] += hsum512(ayacc);
    accum.az[ai] += hsum512(azacc);
    accum.pot[ai] += hsum512(potacc);
}

/// AVX-512 FP64 kernel between two leaf cells (all i × j pairs). Two source
/// rows share each target load/store; a masked tail handles the last chunk.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn p2p_pair_avx512(
    coords: &BodyCoords, accum: &mut BodyAccumView,
    a_first: usize,
    a_count: usize,
    b_first: usize,
    b_count: usize,
) {
    use std::arch::x86_64::*;
    let three = _mm512_set1_pd(3.0);
    let half = _mm512_set1_pd(0.5);
    let zero = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 2 <= a_count {
        let i0 = a_first + i;
        let i1 = i0 + 1;
        let x0 = _mm512_set1_pd(coords.x[i0]);
        let y0 = _mm512_set1_pd(coords.y[i0]);
        let z0 = _mm512_set1_pd(coords.z[i0]);
        let m0 = _mm512_set1_pd(coords.m[i0]);
        let x1 = _mm512_set1_pd(coords.x[i1]);
        let y1 = _mm512_set1_pd(coords.y[i1]);
        let z1 = _mm512_set1_pd(coords.z[i1]);
        let m1 = _mm512_set1_pd(coords.m[i1]);
        let mut a0x = zero;
        let mut a0y = zero;
        let mut a0z = zero;
        let mut p0 = zero;
        let mut a1x = zero;
        let mut a1y = zero;
        let mut a1z = zero;
        let mut p1 = zero;
        let mut jj = 0usize;
        while jj + 8 <= b_count {
            let bp = b_first + jj;
            let xb = _mm512_loadu_pd(coords.x.as_ptr().add(bp));
            let yb = _mm512_loadu_pd(coords.y.as_ptr().add(bp));
            let zb = _mm512_loadu_pd(coords.z.as_ptr().add(bp));
            let mb = _mm512_loadu_pd(coords.m.as_ptr().add(bp));

            let dx0 = _mm512_sub_pd(xb, x0);
            let dy0 = _mm512_sub_pd(yb, y0);
            let dz0 = _mm512_sub_pd(zb, z0);
            let r20 = _mm512_fmadd_pd(dz0, dz0, _mm512_fmadd_pd(dy0, dy0, _mm512_mul_pd(dx0, dx0)));
            let inv0 = _mm512_rsqrt14_pd(r20);
            let inv0 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv0,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv0, inv0), r20, three),
                ),
                half,
            );
            let inv0 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv0,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv0, inv0), r20, three),
                ),
                half,
            );
            let inv30 = _mm512_mul_pd(_mm512_mul_pd(inv0, inv0), inv0);
            let f0 = _mm512_mul_pd(mb, inv30);
            a0x = _mm512_fmadd_pd(f0, dx0, a0x);
            a0y = _mm512_fmadd_pd(f0, dy0, a0y);
            a0z = _mm512_fmadd_pd(f0, dz0, a0z);
            p0 = _mm512_fmadd_pd(mb, inv0, p0);
            let fm0 = _mm512_mul_pd(m0, inv30);
            let mut dax = _mm512_mul_pd(fm0, dx0);
            let mut day = _mm512_mul_pd(fm0, dy0);
            let mut daz = _mm512_mul_pd(fm0, dz0);
            let mut dpot = _mm512_mul_pd(m0, inv0);

            let dx1 = _mm512_sub_pd(xb, x1);
            let dy1 = _mm512_sub_pd(yb, y1);
            let dz1 = _mm512_sub_pd(zb, z1);
            let r21 = _mm512_fmadd_pd(dz1, dz1, _mm512_fmadd_pd(dy1, dy1, _mm512_mul_pd(dx1, dx1)));
            let inv1 = _mm512_rsqrt14_pd(r21);
            let inv1 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv1,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv1, inv1), r21, three),
                ),
                half,
            );
            let inv1 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv1,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv1, inv1), r21, three),
                ),
                half,
            );
            let inv31 = _mm512_mul_pd(_mm512_mul_pd(inv1, inv1), inv1);
            let f1 = _mm512_mul_pd(mb, inv31);
            a1x = _mm512_fmadd_pd(f1, dx1, a1x);
            a1y = _mm512_fmadd_pd(f1, dy1, a1y);
            a1z = _mm512_fmadd_pd(f1, dz1, a1z);
            p1 = _mm512_fmadd_pd(mb, inv1, p1);
            let fm1 = _mm512_mul_pd(m1, inv31);
            dax = _mm512_fmadd_pd(fm1, dx1, dax);
            day = _mm512_fmadd_pd(fm1, dy1, day);
            daz = _mm512_fmadd_pd(fm1, dz1, daz);
            dpot = _mm512_fmadd_pd(m1, inv1, dpot);

            let axj = _mm512_loadu_pd(accum.ax.as_ptr().add(bp));
            _mm512_storeu_pd(accum.ax.as_mut_ptr().add(bp), _mm512_sub_pd(axj, dax));
            let ayj = _mm512_loadu_pd(accum.ay.as_ptr().add(bp));
            _mm512_storeu_pd(accum.ay.as_mut_ptr().add(bp), _mm512_sub_pd(ayj, day));
            let azj = _mm512_loadu_pd(accum.az.as_ptr().add(bp));
            _mm512_storeu_pd(accum.az.as_mut_ptr().add(bp), _mm512_sub_pd(azj, daz));
            let pj = _mm512_loadu_pd(accum.pot.as_ptr().add(bp));
            _mm512_storeu_pd(accum.pot.as_mut_ptr().add(bp), _mm512_add_pd(pj, dpot));
            jj += 8;
        }
        if jj < b_count {
            let rem = b_count - jj;
            let k = ((1u32 << rem) - 1) as __mmask8;
            let bp = b_first + jj;
            let xb = _mm512_maskz_loadu_pd(k, coords.x.as_ptr().add(bp));
            let yb = _mm512_maskz_loadu_pd(k, coords.y.as_ptr().add(bp));
            let zb = _mm512_maskz_loadu_pd(k, coords.z.as_ptr().add(bp));
            let mb = _mm512_maskz_loadu_pd(k, coords.m.as_ptr().add(bp));

            let dx0 = _mm512_sub_pd(xb, x0);
            let dy0 = _mm512_sub_pd(yb, y0);
            let dz0 = _mm512_sub_pd(zb, z0);
            let r20 = _mm512_fmadd_pd(dz0, dz0, _mm512_fmadd_pd(dy0, dy0, _mm512_mul_pd(dx0, dx0)));
            let inv0 = _mm512_rsqrt14_pd(r20);
            let inv0 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv0,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv0, inv0), r20, three),
                ),
                half,
            );
            let inv0 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv0,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv0, inv0), r20, three),
                ),
                half,
            );
            let inv30 = _mm512_mul_pd(_mm512_mul_pd(inv0, inv0), inv0);
            let f0 = _mm512_mul_pd(mb, inv30);
            a0x = _mm512_mask3_fmadd_pd(f0, dx0, a0x, k);
            a0y = _mm512_mask3_fmadd_pd(f0, dy0, a0y, k);
            a0z = _mm512_mask3_fmadd_pd(f0, dz0, a0z, k);
            p0 = _mm512_mask3_fmadd_pd(mb, inv0, p0, k);
            let fm0 = _mm512_mul_pd(m0, inv30);
            let mut dax = _mm512_mul_pd(fm0, dx0);
            let mut day = _mm512_mul_pd(fm0, dy0);
            let mut daz = _mm512_mul_pd(fm0, dz0);
            let mut dpot = _mm512_mul_pd(m0, inv0);

            let dx1 = _mm512_sub_pd(xb, x1);
            let dy1 = _mm512_sub_pd(yb, y1);
            let dz1 = _mm512_sub_pd(zb, z1);
            let r21 = _mm512_fmadd_pd(dz1, dz1, _mm512_fmadd_pd(dy1, dy1, _mm512_mul_pd(dx1, dx1)));
            let inv1 = _mm512_rsqrt14_pd(r21);
            let inv1 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv1,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv1, inv1), r21, three),
                ),
                half,
            );
            let inv1 = _mm512_mul_pd(
                _mm512_mul_pd(
                    inv1,
                    _mm512_fnmadd_pd(_mm512_mul_pd(inv1, inv1), r21, three),
                ),
                half,
            );
            let inv31 = _mm512_mul_pd(_mm512_mul_pd(inv1, inv1), inv1);
            let f1 = _mm512_mul_pd(mb, inv31);
            a1x = _mm512_mask3_fmadd_pd(f1, dx1, a1x, k);
            a1y = _mm512_mask3_fmadd_pd(f1, dy1, a1y, k);
            a1z = _mm512_mask3_fmadd_pd(f1, dz1, a1z, k);
            p1 = _mm512_mask3_fmadd_pd(mb, inv1, p1, k);
            let fm1 = _mm512_mul_pd(m1, inv31);
            dax = _mm512_fmadd_pd(fm1, dx1, dax);
            day = _mm512_fmadd_pd(fm1, dy1, day);
            daz = _mm512_fmadd_pd(fm1, dz1, daz);
            dpot = _mm512_fmadd_pd(m1, inv1, dpot);

            let axj = _mm512_maskz_loadu_pd(k, accum.ax.as_ptr().add(bp));
            _mm512_mask_storeu_pd(
                accum.ax.as_mut_ptr().add(bp),
                k,
                _mm512_mask_sub_pd(axj, k, axj, dax),
            );
            let ayj = _mm512_maskz_loadu_pd(k, accum.ay.as_ptr().add(bp));
            _mm512_mask_storeu_pd(
                accum.ay.as_mut_ptr().add(bp),
                k,
                _mm512_mask_sub_pd(ayj, k, ayj, day),
            );
            let azj = _mm512_maskz_loadu_pd(k, accum.az.as_ptr().add(bp));
            _mm512_mask_storeu_pd(
                accum.az.as_mut_ptr().add(bp),
                k,
                _mm512_mask_sub_pd(azj, k, azj, daz),
            );
            let pj = _mm512_maskz_loadu_pd(k, accum.pot.as_ptr().add(bp));
            _mm512_mask_storeu_pd(
                accum.pot.as_mut_ptr().add(bp),
                k,
                _mm512_mask_add_pd(pj, k, pj, dpot),
            );
        }
        accum.ax[i0] += hsum512(a0x);
        accum.ay[i0] += hsum512(a0y);
        accum.az[i0] += hsum512(a0z);
        accum.pot[i0] += hsum512(p0);
        accum.ax[i1] += hsum512(a1x);
        accum.ay[i1] += hsum512(a1y);
        accum.az[i1] += hsum512(a1z);
        accum.pot[i1] += hsum512(p1);
        i += 2;
    }
    if i < a_count {
        p2p_pair_row_avx512(coords, accum, a_first + i, b_first, b_count, three, half);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum512(v: std::arch::x86_64::__m512d) -> f64 {
    use std::arch::x86_64::*;
    _mm512_reduce_add_pd(v)
}

/// Mutual P2P within a leaf cell. Runtime-dispatch to AVX-512 when available.
pub fn p2p_self(coords: &BodyCoords, accum: &mut BodyAccumView, first: usize, count: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                p2p_self_avx512(coords, accum, first, count);
            }
            return;
        }
    }
    p2p_self_scalar(coords, accum, first, count);
}

/// Mutual P2P between two leaf cells. Runtime-dispatch to AVX-512.
pub fn p2p_pair(coords: &BodyCoords, accum: &mut BodyAccumView, a_first: usize, a_count: usize, b_first: usize, b_count: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                p2p_pair_avx512(coords, accum, a_first, a_count, b_first, b_count);
            }
            return;
        }
    }
    p2p_pair_scalar(coords, accum, a_first, a_count, b_first, b_count);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bodies::Bodies;
    use crate::models::plummer;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_matches_scalar() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let n = 24;
        let parts = plummer(n, [0.0; 3], 5);
        let tree = crate::tree::Octree::build(&parts, 16);
        let b = Bodies::from_parts(&parts, &tree.order);
        let mut ref_ = b.clone();
        let mut simd = b.clone();
        { let (c, mut a) = ref_.split_mut(); p2p_self_scalar(&c, &mut a, 0, n); }
        { let (c, mut a) = simd.split_mut(); unsafe { p2p_self_avx512(&c, &mut a, 0, n) } }
        for k in 0..n {
            let tol = 1e-12 * (1.0 + ref_.ax[k].abs() + simd.ax[k].abs());
            assert!((ref_.ax[k] - simd.ax[k]).abs() < tol, "ax[{k}]");
            assert!((ref_.ay[k] - simd.ay[k]).abs() < tol, "ay[{k}]");
            assert!((ref_.az[k] - simd.az[k]).abs() < tol, "az[{k}]");
            assert!(
                (ref_.pot[k] - simd.pot[k]).abs()
                    < 1e-12 * (1.0 + ref_.pot[k].abs() + simd.pot[k].abs()),
                "pot[{k}]"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_pair_matches_scalar() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let n = 40;
        let parts = plummer(n, [0.0; 3], 9);
        let tree = crate::tree::Octree::build(&parts, 16);
        let b = Bodies::from_parts(&parts, &tree.order);
        let mut ref_ = b.clone();
        let mut simd = b.clone();
        let half = n / 2;
        { let (c, mut a) = ref_.split_mut(); p2p_pair_scalar(&c, &mut a, 0, half, half, n - half); }
        { let (c, mut a) = simd.split_mut(); unsafe { p2p_pair_avx512(&c, &mut a, 0, half, half, n - half) } }
        for k in 0..n {
            let tol = 1e-12 * (1.0 + ref_.ax[k].abs() + simd.ax[k].abs());
            assert!((ref_.ax[k] - simd.ax[k]).abs() < tol, "ax[{k}]");
            assert!((ref_.ay[k] - simd.ay[k]).abs() < tol, "ay[{k}]");
            assert!((ref_.az[k] - simd.az[k]).abs() < tol, "az[{k}]");
            assert!(
                (ref_.pot[k] - simd.pot[k]).abs()
                    < 1e-12 * (1.0 + ref_.pot[k].abs() + simd.pot[k].abs()),
                "pot[{k}]"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_self_matches_scalar_all_counts() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let n = 128;
        let parts = plummer(n, [0.0; 3], 5);
        let tree = crate::tree::Octree::build(&parts, n);
        let b = Bodies::from_parts(&parts, &tree.order);
        for count in 1..=n {
            let mut r = b.clone();
            let mut s = b.clone();
            { let (c, mut a) = r.split_mut(); p2p_self_scalar(&c, &mut a, 0, count); }
            { let (c, mut a) = s.split_mut(); unsafe { p2p_self_avx512(&c, &mut a, 0, count) } }
            for k in 0..count {
                let tol = 1e-12 * (1.0 + r.ax[k].abs() + s.ax[k].abs());
                assert!((r.ax[k] - s.ax[k]).abs() < tol, "count={count} ax[{k}]");
                assert!((r.ay[k] - s.ay[k]).abs() < tol, "count={count} ay[{k}]");
                assert!((r.az[k] - s.az[k]).abs() < tol, "count={count} az[{k}]");
                assert!(
                    (r.pot[k] - s.pot[k]).abs() < 1e-12 * (1.0 + r.pot[k].abs() + s.pot[k].abs()),
                    "count={count} pot[{k}]"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_pair_matches_scalar_all_counts() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let n = 128;
        let parts = plummer(n, [0.0; 3], 9);
        let tree = crate::tree::Octree::build(&parts, n);
        let b = Bodies::from_parts(&parts, &tree.order);
        for a_count in 1..=33 {
            for b_count in 1..=33 {
                let mut r = b.clone();
                let mut s = b.clone();
                { let (c, mut a) = r.split_mut(); p2p_pair_scalar(&c, &mut a, 0, a_count, 40, b_count); }
                { let (c, mut a) = s.split_mut(); unsafe { p2p_pair_avx512(&c, &mut a, 0, a_count, 40, b_count) } }
                for k in 0..n {
                    let tol = 1e-12 * (1.0 + r.ax[k].abs() + s.ax[k].abs());
                    assert!(
                        (r.ax[k] - s.ax[k]).abs() < tol,
                        "a={a_count} b={b_count} ax[{k}]"
                    );
                    assert!(
                        (r.ay[k] - s.ay[k]).abs() < tol,
                        "a={a_count} b={b_count} ay[{k}]"
                    );
                    assert!(
                        (r.az[k] - s.az[k]).abs() < tol,
                        "a={a_count} b={b_count} az[{k}]"
                    );
                    assert!(
                        (r.pot[k] - s.pot[k]).abs()
                            < 1e-12 * (1.0 + r.pot[k].abs() + s.pot[k].abs()),
                        "a={a_count} b={b_count} pot[{k}]"
                    );
                }
            }
        }
    }

    #[test]
    fn scalar_momentum_exact() {
        let n = 200;
        let parts = plummer(n, [0.0; 3], 3);
        let tree = crate::tree::Octree::build(&parts, 8);
        let mut b = Bodies::from_parts(&parts, &tree.order);
        for c in 0..tree.cells.len() {
            let cell = tree.cells[c];
            if tree.is_leaf(c) {
                { let (c, mut a) = b.split_mut(); p2p_self(&c, &mut a, cell.first, cell.count); }
            }
        }
        let mut f = [0.0; 3];
        for k in 0..n {
            let m = b.m[k];
            f[0] += m * b.ax[k];
            f[1] += m * b.ay[k];
            f[2] += m * b.az[k];
        }
        let norm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        assert!(norm < 1e-14, "net force {norm}");
    }
}
