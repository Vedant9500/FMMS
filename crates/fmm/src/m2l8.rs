//! 8-source AVX-512 one-sided M2L for the dst-CSR replay.
//!
//! Each chunk packs 8 source cells' half-size multipoles and 8 Θ tables into
//! L1-resident lane arrays, then evaluates all m ≥ 0 outputs with two ZMM
//! accumulators. Sources and Θ are expanded to the full (p+1)² index space
//! (negative m reconstructed with the parity fold) so the inner loop has no
//! branches. Rows with fewer than 8 sources, and non-AVX-512 hosts, use the
//! scalar half-size kernel.

use crate::harmonic::{dim, dim_half, hidx, C};
use crate::tree::Octree;

/// Host supports the AVX-512 path the fast replay is tuned for.
pub fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub struct Scratch {
    src_re: Vec<f64>,
    src_im: Vec<f64>,
    th_re: Vec<f64>,
    th_im: Vec<f64>,
    th_c: Vec<C>,
    xs: [f64; 8],
    ys: [f64; 8],
    zs: [f64; 8],
    tr: [f64; 8],
    ti: [f64; 8],
    loc_re: Vec<f64>,
    loc_im: Vec<f64>,
    avx512: bool,
}

impl Scratch {
    pub fn new(p: usize) -> Self {
        let d = dim(p);
        let dh = dim_half(p);
        #[cfg(target_arch = "x86_64")]
        let avx512 = std::is_x86_feature_detected!("avx512f");
        #[cfg(not(target_arch = "x86_64"))]
        let avx512 = false;
        Scratch {
            src_re: vec![0.0; d * 8],
            src_im: vec![0.0; d * 8],
            th_re: vec![0.0; d * 8],
            th_im: vec![0.0; d * 8],
            th_c: vec![C::ZERO; d],
            xs: [0.0; 8],
            ys: [0.0; 8],
            zs: [0.0; 8],
            tr: [0.0; 8],
            ti: [0.0; 8],
            loc_re: vec![0.0; dh],
            loc_im: vec![0.0; dh],
            avx512,
        }
    }
}

/// Add the one-sided far field of `srcs` onto `dst` (half-size storage).
pub fn m2l_row(
    tree: &Octree,
    dst: usize,
    srcs: &[u32],
    mre: &[f64],
    mim: &[f64],
    lre: &mut [f64],
    lim: &mut [f64],
    p: usize,
    s: &mut Scratch,
) {
    let dh = dim_half(p);
    s.loc_re[..dh].fill(0.0);
    s.loc_im[..dh].fill(0.0);
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if s.avx512 {
        while i + 8 <= srcs.len() {
            let mut chunk = [0u32; 8];
            chunk.copy_from_slice(&srcs[i..i + 8]);
            unsafe {
                avx_chunk(tree, dst, &chunk, mre, mim, p, s);
            }
            i += 8;
        }
    }
    for &a in &srcs[i..] {
        crate::translate::m2l_one_half_scratch_at(
            tree,
            a as usize,
            dst,
            mre,
            mim,
            &mut s.loc_re,
            &mut s.loc_im,
            0,
            p,
            &mut s.th_c,
        );
    }
    for k in 0..dh {
        lre[k] += s.loc_re[k];
        lim[k] += s.loc_im[k];
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn ld8(v: &[f64], i: usize) -> std::arch::x86_64::__m512d {
    std::arch::x86_64::_mm512_loadu_pd(v.as_ptr().add(i * 8))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn st8(v: &mut [f64], i: usize, x: std::arch::x86_64::__m512d) {
    std::arch::x86_64::_mm512_storeu_pd(v.as_mut_ptr().add(i * 8), x);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn build_theta(
    s: &mut Scratch,
    p: usize,
    inv: std::arch::x86_64::__m512d,
    ir: std::arch::x86_64::__m512d,
) {
    use crate::harmonic::{hsign, idx};
    use std::arch::x86_64::*;
    let (x, y, z) = (
        _mm512_loadu_pd(s.xs.as_ptr()),
        _mm512_loadu_pd(s.ys.as_ptr()),
        _mm512_loadu_pd(s.zs.as_ptr()),
    );
    let zero = _mm512_setzero_pd();
    st8(&mut s.th_re, idx(0, 0), ir);
    st8(&mut s.th_im, idx(0, 0), zero);
    for n in 1..=p {
        let a = _mm512_mul_pd(_mm512_set1_pd((2 * n - 1) as f64), z);
        let b = _mm512_set1_pd(((n - 1) * (n - 1)) as f64);
        let p1r = ld8(&s.th_re, idx(n - 1, 0));
        let p1i = ld8(&s.th_im, idx(n - 1, 0));
        let (p2r, p2i) = if n >= 2 {
            (ld8(&s.th_re, idx(n - 2, 0)), ld8(&s.th_im, idx(n - 2, 0)))
        } else {
            (zero, zero)
        };
        let vr = _mm512_mul_pd(
            _mm512_sub_pd(_mm512_mul_pd(a, p1r), _mm512_mul_pd(b, p2r)),
            inv,
        );
        let vi = _mm512_mul_pd(
            _mm512_sub_pd(_mm512_mul_pd(a, p1i), _mm512_mul_pd(b, p2i)),
            inv,
        );
        st8(&mut s.th_re, idx(n, 0), vr);
        st8(&mut s.th_im, idx(n, 0), vi);
    }
    for m in 1..=p {
        let mi = m as i32;
        let sc = _mm512_mul_pd(_mm512_set1_pd((2 * m - 1) as f64), inv);
        let pr = ld8(&s.th_re, idx(m - 1, mi - 1));
        let pi = ld8(&s.th_im, idx(m - 1, mi - 1));
        let vr = _mm512_mul_pd(
            sc,
            _mm512_sub_pd(_mm512_mul_pd(x, pr), _mm512_mul_pd(y, pi)),
        );
        let vi = _mm512_mul_pd(
            sc,
            _mm512_add_pd(_mm512_mul_pd(x, pi), _mm512_mul_pd(y, pr)),
        );
        st8(&mut s.th_re, idx(m, mi), vr);
        st8(&mut s.th_im, idx(m, mi), vi);
        for n in m + 1..=p {
            let a = _mm512_mul_pd(_mm512_set1_pd((2 * n - 1) as f64), z);
            let b = _mm512_set1_pd(((n - 1) * (n - 1) - m * m) as f64);
            let p1r = ld8(&s.th_re, idx(n - 1, mi));
            let p1i = ld8(&s.th_im, idx(n - 1, mi));
            let p2r = ld8(&s.th_re, idx(n - 2, mi));
            let p2i = ld8(&s.th_im, idx(n - 2, mi));
            let vr = _mm512_mul_pd(
                _mm512_sub_pd(_mm512_mul_pd(a, p1r), _mm512_mul_pd(b, p2r)),
                inv,
            );
            let vi = _mm512_mul_pd(
                _mm512_sub_pd(_mm512_mul_pd(a, p1i), _mm512_mul_pd(b, p2i)),
                inv,
            );
            st8(&mut s.th_re, idx(n, mi), vr);
            st8(&mut s.th_im, idx(n, mi), vi);
        }
    }
    for m in 1..=p {
        let sgn = _mm512_set1_pd(hsign(m));
        for n in m..=p {
            let r = ld8(&s.th_re, idx(n, m as i32));
            let i = ld8(&s.th_im, idx(n, m as i32));
            st8(&mut s.th_re, idx(n, -(m as i32)), _mm512_mul_pd(sgn, r));
            st8(
                &mut s.th_im,
                idx(n, -(m as i32)),
                _mm512_mul_pd(sgn, _mm512_sub_pd(zero, i)),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn build_src(s: &mut Scratch, cells: &[u32; 8], mre: &[f64], mim: &[f64], p: usize) {
    use crate::harmonic::{dim_half, hidx, hsign, idx};
    use std::arch::x86_64::*;
    let dh = dim_half(p);
    let zero = _mm512_setzero_pd();
    for n in 0..=p {
        for m in 0..=n {
            let h = hidx(n, m);
            for lane in 0..8 {
                let off = cells[lane] as usize * dh + h;
                s.tr[lane] = mre[off];
                s.ti[lane] = mim[off];
            }
            let re = _mm512_loadu_pd(s.tr.as_ptr());
            let im = _mm512_loadu_pd(s.ti.as_ptr());
            st8(&mut s.src_re, idx(n, m as i32), re);
            st8(&mut s.src_im, idx(n, m as i32), _mm512_sub_pd(zero, im));
            if m > 0 {
                let sgn = _mm512_set1_pd(hsign(m));
                st8(&mut s.src_re, idx(n, -(m as i32)), _mm512_mul_pd(sgn, re));
                st8(&mut s.src_im, idx(n, -(m as i32)), _mm512_mul_pd(sgn, im));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx_chunk(
    tree: &Octree,
    dst: usize,
    cells: &[u32; 8],
    mre: &[f64],
    mim: &[f64],
    p: usize,
    s: &mut Scratch,
) {
    use std::arch::x86_64::*;
    let dc = tree.cells[dst].cen;
    for lane in 0..8 {
        let c = tree.cells[cells[lane] as usize].cen;
        s.xs[lane] = dc[0] - c[0];
        s.ys[lane] = dc[1] - c[1];
        s.zs[lane] = dc[2] - c[2];
    }
    let x = _mm512_loadu_pd(s.xs.as_ptr());
    let y = _mm512_loadu_pd(s.ys.as_ptr());
    let z = _mm512_loadu_pd(s.zs.as_ptr());
    let one = _mm512_set1_pd(1.0);
    let r2 = _mm512_fmadd_pd(z, z, _mm512_fmadd_pd(y, y, _mm512_mul_pd(x, x)));
    let inv = _mm512_div_pd(one, r2);
    let ir = _mm512_sqrt_pd(inv);
    build_theta(s, p, inv, ir);
    build_src(s, cells, mre, mim, p);

    for n in 0..=p {
        for m in 0..=n {
            let mut ar = _mm512_setzero_pd();
            let mut ai = _mm512_setzero_pd();
            for k in 0..=(p - n) {
                let sk = n + k;
                let mut si = (k * k) * 8;
                let mut ti = ((sk * (sk + 1)) as isize + m as isize - k as isize) as usize * 8;
                if m == 0 {
                    for _ in -(k as isize)..=k as isize {
                        let sr = _mm512_loadu_pd(s.src_re.as_ptr().add(si));
                        let sr_i = _mm512_loadu_pd(s.src_im.as_ptr().add(si));
                        let tr = _mm512_loadu_pd(s.th_re.as_ptr().add(ti));
                        let ti_v = _mm512_loadu_pd(s.th_im.as_ptr().add(ti));
                        ar = _mm512_fmadd_pd(sr, tr, ar);
                        ar = _mm512_fnmadd_pd(sr_i, ti_v, ar);
                        si += 8;
                        ti += 8;
                    }
                } else {
                    for _ in -(k as isize)..=k as isize {
                        let sr = _mm512_loadu_pd(s.src_re.as_ptr().add(si));
                        let sr_i = _mm512_loadu_pd(s.src_im.as_ptr().add(si));
                        let tr = _mm512_loadu_pd(s.th_re.as_ptr().add(ti));
                        let ti_v = _mm512_loadu_pd(s.th_im.as_ptr().add(ti));
                        ar = _mm512_fmadd_pd(sr, tr, ar);
                        ar = _mm512_fnmadd_pd(sr_i, ti_v, ar);
                        ai = _mm512_fmadd_pd(sr, ti_v, ai);
                        ai = _mm512_fmadd_pd(sr_i, tr, ai);
                        si += 8;
                        ti += 8;
                    }
                }
            }
            let i = hidx(n, m);
            s.loc_re[i] += _mm512_reduce_add_pd(ar);
            if m > 0 {
                s.loc_im[i] += _mm512_reduce_add_pd(ai);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::plummer;

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn build_theta_test(s: &mut Scratch, p: usize, inv: f64, ir: f64) {
        use std::arch::x86_64::*;
        build_theta(s, p, _mm512_set1_pd(inv), _mm512_set1_pd(ir));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn build_src_test(
        s: &mut Scratch,
        cells: &[u32; 8],
        mre: &[f64],
        mim: &[f64],
        p: usize,
    ) {
        build_src(s, cells, mre, mim, p);
    }

    #[test]
    fn avx_theta_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                for p in [1usize, 3, 5, 8, 12] {
                    let r = [0.31, -0.72, 1.13];
                    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                    let mut s = Scratch::new(p);
                    for lane in 0..8 {
                        s.xs[lane] = r[0];
                        s.ys[lane] = r[1];
                        s.zs[lane] = r[2];
                    }
                    unsafe {
                        build_theta_test(&mut s, p, 1.0 / r2, 1.0 / r2.sqrt());
                    }
                    let t = crate::harmonic::theta_table(r, p);
                    for n in 0..=p {
                        for m in -(n as i32)..=n as i32 {
                            let i = crate::harmonic::idx(n, m);
                            let tr = s.th_re[i * 8];
                            let ti = s.th_im[i * 8];
                            let tol = 1e-12 * (1.0 + t[i].re.abs() + t[i].im.abs());
                            assert!(
                                (t[i].re - tr).abs() < tol && (t[i].im - ti).abs() < tol,
                                "p={p} n={n} m={m}: scalar {t:?} avx ({tr},{ti})",
                                t = t[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn avx_src_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                let p = 6;
                let parts = plummer(512, [0.0; 3], 9);
                let tree = Octree::build(&parts, 24);
                let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
                let ncells = tree.cells.len();
                let mut m = crate::harmonic::HalfExp::zeros(ncells, p);
                crate::moments::compute_moments_half(&bodies.coords(), &tree, p, &mut m);
                let cells: [u32; 8] = [0u32, 1, 2, 3, 4, 5, 6, 7];
                let mut s = Scratch::new(p);
                unsafe {
                    build_src_test(&mut s, &cells, &m.re, &m.im, p);
                }
                let dh = crate::harmonic::dim_half(p);
                for n in 0..=p {
                    for l in -(n as i32)..=n as i32 {
                        let i = crate::harmonic::idx(n, l);
                        for lane in 0..8 {
                            let off = cells[lane] as usize * dh;
                            let want = crate::harmonic::hget(&m.re, &m.im, off, n, l).conj();
                            let got = (s.src_re[i * 8 + lane], s.src_im[i * 8 + lane]);
                            assert_eq!(want.re, got.0, "n={n} l={l} lane={lane}");
                            assert_eq!(want.im, got.1, "n={n} l={l} lane={lane}");
                        }
                    }
                }
            }
        }
    }

    fn check(p: usize, count: usize) {
        let parts = plummer(1024, [0.0; 3], 41 + p as u64);
        let tree = Octree::build(&parts, 24);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let ncells = tree.cells.len();
        let mut moments = crate::harmonic::HalfExp::zeros(ncells, p);
        crate::moments::compute_moments_half(&bodies.coords(), &tree, p, &mut moments);

        let dst = (1..ncells)
            .find(|&c| tree.is_leaf(c) && tree.cells[c].count > 0)
            .unwrap();
        let dc = tree.cells[dst].cen;
        let srcs: Vec<u32> = (0..ncells)
            .filter(|&c| c != dst)
            .filter(|&c| tree.cells[c].cen != dc)
            .take(count)
            .map(|c| c as u32)
            .collect();

        let dh = crate::harmonic::dim_half(p);
        let mut want = crate::harmonic::HalfExp::zeros(ncells, p);
        let mut th = vec![C::ZERO; crate::harmonic::dim(p)];
        for &a in &srcs {
            crate::translate::m2l_one_half_scratch(
                &tree,
                a as usize,
                dst,
                &moments.re,
                &moments.im,
                &mut want.re,
                &mut want.im,
                p,
                &mut th,
            );
        }
        let off = dst * dh;
        let mut got = crate::harmonic::HalfExp::zeros(ncells, p);
        let mut s = Scratch::new(p);
        m2l_row(
            &tree,
            dst,
            &srcs,
            &moments.re,
            &moments.im,
            &mut got.re[off..off + dh],
            &mut got.im[off..off + dh],
            p,
            &mut s,
        );
        for i in 0..dh {
            let tol = 1e-10 * (1.0 + want.re[off + i].abs() + want.im[off + i].abs());
            assert!(
                (want.re[off + i] - got.re[off + i]).abs() < tol,
                "p={p} count={count} re[{i}]"
            );
            assert!(
                (want.im[off + i] - got.im[off + i]).abs() < tol,
                "p={p} count={count} im[{i}]"
            );
        }
    }

    #[test]
    fn avx_chunks_match_scalar() {
        for p in [2usize, 3, 5, 8, 12, 19] {
            for count in [1usize, 7, 8, 9, 16, 17, 33] {
                check(p, count);
            }
        }
    }
}
