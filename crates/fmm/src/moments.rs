//! Multipole construction: P2M and M2M kernels, and multipole power.
//!
//! P2M  (eq 3c):  M_n^m(z) = Σ_a μ_a Υ_n^m(x_a - z)
//! M2M  (eq 3d):  M_n^m(z') = Σ_{k=0}^n Σ_{l=-k}^k Υ_k^l(z-z') M_{n-k}^{m-l}(z)
//! Multipole power (eq 12): P_n² = Σ_{m=-n}^n (n-m)!(n+m)! |M_n^m|².

use crate::harmonic::{idx, upsilon_table_into, C};
use crate::tree::Octree;

/// Factorials 0!..=2p.
pub fn factorials(p: usize) -> Vec<f64> {
    let mut f = vec![1.0; 2 * p + 1];
    for i in 1..f.len() {
        f[i] = f[i - 1] * i as f64;
    }
    f
}

/// Binomial C(p, k) for k = 0..=p.
pub fn binomials(p: usize) -> Vec<f64> {
    let fact = factorials(p);
    let mut b = vec![1.0; p + 1];
    for k in 0..=p {
        b[k] = fact[p] / (fact[k] * fact[p - k]);
    }
    b
}

/// P2M for one leaf cell into `moments` (scratch Υ table, no allocation).
fn p2m_cell(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    c: usize,
    p: usize,
    moments: &mut [C],
    u: &mut [C],
) {
    let dim = crate::harmonic::dim(p);
    let cell = tree.cells[c];
    let off = c * dim;
    let z = cell.cen;
    for k in cell.first..cell.first + cell.count {
        upsilon_table_into(
            [bodies.x[k] - z[0], bodies.y[k] - z[1], bodies.z[k] - z[2]],
            p,
            u,
        );
        let m = bodies.m[k];
        for i in 0..dim {
            moments[off + i] = moments[off + i].add(u[i].scale(m));
        }
    }
}

/// M2M for one internal cell from its children (scratch Υ table).
fn m2m_cell(tree: &Octree, c: usize, p: usize, moments: &mut [C], u: &mut [C]) {
    let dim = crate::harmonic::dim(p);
    let cell = tree.cells[c];
    let off = c * dim;
    let z = cell.cen;
    for &ch in &cell.children() {
        if ch < 0 {
            continue;
        }
        let child = tree.cells[ch as usize];
        let d = [
            child.cen[0] - z[0],
            child.cen[1] - z[1],
            child.cen[2] - z[2],
        ];
        upsilon_table_into(d, p, u);
        let coff = ch as usize * dim;
        for n in 0..=p {
            for m in -(n as i32)..=n as i32 {
                // M_n^m(z') += Σ_k Σ_l Υ_k^l(z-z') M_{n-k}^{m-l}(z)
                let mut s = C::ZERO;
                for k in 0..=n {
                    let nk = n - k;
                    // |m - l| <= nk and |l| <= k, solved for l.
                    let lo = (-(k as i32)).max(m - nk as i32);
                    let hi = (k as i32).min(m + nk as i32);
                    for l in lo..=hi {
                        s = s.add(u[idx(k, l)].mul(moments[coff + idx(nk, m - l)]));
                    }
                }
                moments[off + idx(n, m)] = moments[off + idx(n, m)].add(s);
            }
        }
    }
}

/// Compute multipole moments for every cell.
///
/// `moments` is a flat array of `cells.len() * dim` complex coefficients.
/// Upward pass: leaves are built by P2M, internal cells by M2M from children.
pub fn compute_moments(bodies: &crate::bodies::BodyCoords, tree: &Octree, p: usize, moments: &mut [C]) {
    let dim = crate::harmonic::dim(p);
    let ncells = tree.cells.len();
    assert_eq!(moments.len(), ncells * dim);
    let mut u = vec![C::ZERO; dim];
    for c in (0..ncells).rev() {
        if tree.is_leaf(c) {
            p2m_cell(bodies, tree, c, p, moments, &mut u);
        } else {
            m2m_cell(tree, c, p, moments, &mut u);
        }
    }
}

/// Level-sweep parallel `compute_moments` (deepest level first; cells within a
/// level touch disjoint `moments` ranges and read only deeper-level children).
/// Bit-identical to the serial pass — per-cell arithmetic and child order are
/// unchanged; parallelism only reorders cells within a level.
pub fn compute_moments_par(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    p: usize,
    moments: &mut [C],
    nthreads: usize,
) {
    let dim = crate::harmonic::dim(p);
    let total = moments.len();
    let off = tree.level_bounds();
    for l in (0..off.len() - 1).rev() {
        let lo = off[l];
        let cells = &tree.cells[lo..off[l + 1]];
        let chunk = cells.len().div_ceil(nthreads.max(1) * 4).max(1);
        let base = crate::SendPtr(moments.as_mut_ptr());
        std::thread::scope(|s| {
            for (pi, piece) in cells.chunks(chunk.max(1)).enumerate() {
                let start = lo + pi * chunk.max(1);
                let base = crate::SendPtr(base.ptr());
                let mut u = vec![C::ZERO; dim];
                s.spawn(move || {
                    let moments: &mut [C] =
                        unsafe { std::slice::from_raw_parts_mut(base.ptr(), total) };
                    for (k, _) in piece.iter().enumerate() {
                        let c = start + k;
                        if tree.is_leaf(c) {
                            p2m_cell(bodies, tree, c, p, moments, &mut u);
                        } else {
                            m2m_cell(tree, c, p, moments, &mut u);
                        }
                    }
                });
            }
        });
    }
}

/// Multipole power P_n for every cell (eq 12). Returns flat array of
/// `cells.len() * (p+1)` values P_n (already square-rooted).
pub fn multipole_power(moments: &[C], ncells: usize, p: usize) -> Vec<f64> {
    let mut pp = Vec::new();
    multipole_power_into(moments, ncells, p, &mut pp, 1);
    pp
}

fn power_cells_full(moments: &[C], ncells: usize, p: usize, fact: &[f64], pp: &mut [f64]) {
    let dim = crate::harmonic::dim(p);
    for c in 0..ncells {
        let off = c * dim;
        for n in 0..=p {
            let mut s = 0.0;
            for m in -(n as i32)..=n as i32 {
                let am = m.unsigned_abs() as usize;
                let mc = moments[off + idx(n, m)];
                let w = fact[n - am] * fact[n + am];
                s += w * (mc.re * mc.re + mc.im * mc.im);
            }
            pp[c * (p + 1) + n] = s.sqrt();
        }
    }
}

/// Buffer-reusing `multipole_power` (workspace path); assigns every entry.
/// Parallel over disjoint cell ranges when `nthreads > 1` (per-cell sums are
/// independent, so results are identical to the serial pass).
pub fn multipole_power_into(
    moments: &[C],
    ncells: usize,
    p: usize,
    pp: &mut Vec<f64>,
    nthreads: usize,
) {
    let fact = factorials(p);
    pp.clear();
    pp.resize(ncells * (p + 1), 0.0);
    if nthreads <= 1 || ncells == 0 {
        power_cells_full(moments, ncells, p, &fact, pp);
        return;
    }
    let dim = crate::harmonic::dim(p);
    let cell_chunk = ncells.div_ceil(nthreads).max(1);
    std::thread::scope(|s| {
        for (ms, ps) in moments
            .chunks(cell_chunk * dim)
            .zip(pp.chunks_mut(cell_chunk * (p + 1)))
        {
            let fact = &fact;
            s.spawn(move || {
                let nc_local = ps.len() / (p + 1);
                power_cells_full(ms, nc_local, p, fact, ps);
            });
        }
    });
}

/// Half-size P2M for one leaf cell (`m ≥ 0` coefficients only).
fn p2m_cell_half(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    c: usize,
    p: usize,
    re: &mut [f64],
    im: &mut [f64],
    u: &mut [C],
) {
    let dh = crate::harmonic::dim_half(p);
    let cell = tree.cells[c];
    let off = c * dh;
    let z = cell.cen;
    for k in cell.first..cell.first + cell.count {
        crate::harmonic::upsilon_table_into(
            [bodies.x[k] - z[0], bodies.y[k] - z[1], bodies.z[k] - z[2]],
            p,
            u,
        );
        let mass = bodies.m[k];
        let mut h = 0usize;
        for n in 0..=p {
            for mi in 0..=n {
                let v = u[idx(n, mi as i32)];
                re[off + h] += v.re * mass;
                im[off + h] += v.im * mass;
                h += 1;
            }
        }
        debug_assert_eq!(h, dh);
    }
}

/// Half-size M2M for one internal cell from its children.
fn m2m_cell_half(tree: &Octree, c: usize, p: usize, re: &mut [f64], im: &mut [f64], u: &mut [C]) {
    use crate::harmonic::{hget, hidx};
    let dh = crate::harmonic::dim_half(p);
    let cell = tree.cells[c];
    let off = c * dh;
    let z = cell.cen;
    for &ch in &cell.children() {
        if ch < 0 {
            continue;
        }
        let child = tree.cells[ch as usize];
        let d = [
            child.cen[0] - z[0],
            child.cen[1] - z[1],
            child.cen[2] - z[2],
        ];
        crate::harmonic::upsilon_table_into(d, p, u);
        let coff = ch as usize * dh;
        for n in 0..=p {
            for m in 0..=n {
                let mut s = C::ZERO;
                for k in 0..=n {
                    let nk = n - k;
                    let lo = (-(k as i32)).max(m as i32 - nk as i32);
                    let hi = (k as i32).min(m as i32 + nk as i32);
                    for l in lo..=hi {
                        let mv = hget(re, im, coff, nk, m as i32 - l);
                        s = s.add(u[idx(k, l)].mul(mv));
                    }
                }
                let i = off + hidx(n, m);
                re[i] += s.re;
                im[i] += s.im;
            }
        }
    }
}

/// Compute half-size multipoles for every cell (`m ≥ 0` only).
pub fn compute_moments_half(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    p: usize,
    exp: &mut crate::harmonic::HalfExp,
) {
    let dim = crate::harmonic::dim(p);
    let dh = crate::harmonic::dim_half(p);
    let ncells = tree.cells.len();
    assert_eq!(exp.re.len(), ncells * dh);
    assert_eq!(exp.im.len(), ncells * dh);
    let mut u = vec![C::ZERO; dim];
    for c in (0..ncells).rev() {
        if tree.is_leaf(c) {
            p2m_cell_half(bodies, tree, c, p, &mut exp.re, &mut exp.im, &mut u);
        } else {
            m2m_cell_half(tree, c, p, &mut exp.re, &mut exp.im, &mut u);
        }
    }
}

/// Level-sweep parallel `compute_moments_half`; same order as the serial pass.
pub fn compute_moments_half_par(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    p: usize,
    exp: &mut crate::harmonic::HalfExp,
    nthreads: usize,
) {
    let dim = crate::harmonic::dim(p);
    let dh = crate::harmonic::dim_half(p);
    let total = exp.re.len();
    assert_eq!(total, tree.cells.len() * dh);
    let off = tree.level_bounds();
    for l in (0..off.len() - 1).rev() {
        let lo = off[l];
        let cells = &tree.cells[lo..off[l + 1]];
        let chunk = cells.len().div_ceil(nthreads.max(1) * 4).max(1);
        let re = crate::SendPtr(exp.re.as_mut_ptr());
        let im = crate::SendPtr(exp.im.as_mut_ptr());
        std::thread::scope(|s| {
            for (pi, piece) in cells.chunks(chunk.max(1)).enumerate() {
                let start = lo + pi * chunk.max(1);
                let re = crate::SendPtr(re.ptr());
                let im = crate::SendPtr(im.ptr());
                let mut u = vec![C::ZERO; dim];
                s.spawn(move || {
                    let re = unsafe { std::slice::from_raw_parts_mut(re.ptr(), total) };
                    let im = unsafe { std::slice::from_raw_parts_mut(im.ptr(), total) };
                    for (k, _) in piece.iter().enumerate() {
                        let c = start + k;
                        if tree.is_leaf(c) {
                            p2m_cell_half(bodies, tree, c, p, re, im, &mut u);
                        } else {
                            m2m_cell_half(tree, c, p, re, im, &mut u);
                        }
                    }
                });
            }
        });
    }
}

/// Half-size multipole power; m > 0 occurs in ± pairs with equal |M|.
pub fn multipole_power_half(exp: &crate::harmonic::HalfExp, ncells: usize, p: usize) -> Vec<f64> {
    let mut pp = Vec::new();
    multipole_power_half_into(exp, ncells, p, &mut pp, 1);
    pp
}

fn power_cells_half(re: &[f64], im: &[f64], ncells: usize, p: usize, fact: &[f64], pp: &mut [f64]) {
    let dh = crate::harmonic::dim_half(p);
    for c in 0..ncells {
        let off = c * dh;
        for n in 0..=p {
            let mut s = 0.0;
            let mut i = off + crate::harmonic::hidx(n, 0);
            for m in 0..=n {
                let w = fact[n - m] * fact[n + m];
                let mag2 = re[i] * re[i] + im[i] * im[i];
                s += if m == 0 { w * mag2 } else { 2.0 * w * mag2 };
                i += 1;
            }
            pp[c * (p + 1) + n] = s.sqrt();
        }
    }
}

/// Buffer-reusing `multipole_power_half` (workspace path); assigns every
/// entry. Parallel over disjoint cell ranges when `nthreads > 1`.
pub fn multipole_power_half_into(
    exp: &crate::harmonic::HalfExp,
    ncells: usize,
    p: usize,
    pp: &mut Vec<f64>,
    nthreads: usize,
) {
    let fact = factorials(p);
    pp.clear();
    pp.resize(ncells * (p + 1), 0.0);
    if nthreads <= 1 || ncells == 0 {
        power_cells_half(&exp.re, &exp.im, ncells, p, &fact, pp);
        return;
    }
    let dh = crate::harmonic::dim_half(p);
    let cell_chunk = ncells.div_ceil(nthreads).max(1);
    std::thread::scope(|s| {
        for ((re, im), ps) in exp
            .re
            .chunks(cell_chunk * dh)
            .zip(exp.im.chunks(cell_chunk * dh))
            .zip(pp.chunks_mut(cell_chunk * (p + 1)))
        {
            let fact = &fact;
            s.spawn(move || {
                let nc_local = ps.len() / (p + 1);
                power_cells_half(re, im, nc_local, p, fact, ps);
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{plummer, Particle};

    #[test]
    fn compute_moments_par_matches_serial() {
        let parts = plummer(2048, [0.0; 3], 13);
        let tree = crate::tree::Octree::build(&parts, 16);
        let p = 6;
        let dim = crate::harmonic::dim(p);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let mut m1 = vec![C::ZERO; tree.cells.len() * dim];
        compute_moments(&bodies.coords(), &tree, p, &mut m1);
        let mut m2 = vec![C::ZERO; tree.cells.len() * dim];
        compute_moments_par(&bodies.coords(), &tree, p, &mut m2, 8);
        assert_eq!(m1, m2);
    }

    #[test]
    fn monopole_is_mass() {
        let parts = vec![
            Particle {
                mass: 2.0,
                pos: [1.0, 0.0, 0.0],
            },
            Particle {
                mass: 3.0,
                pos: [0.0, 2.0, 0.0],
            },
        ];
        let tree = Octree::build(&parts, 1);
        let dim = crate::harmonic::dim(2);
        let mut moments = vec![C::ZERO; tree.cells.len() * dim];
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        compute_moments(&bodies.coords(), &tree, 2, &mut moments);
        // Root cell is index 0 with all mass.
        let m00 = moments[idx(0, 0)];
        assert!((m00.re - 5.0).abs() < 1e-12);
        assert!((m00.im - 0.0).abs() < 1e-12);
        // Dipole about the CoM vanishes.
        let m10 = moments[idx(1, 0)];
        let m11 = moments[idx(1, 1)];
        assert!(m10.re.abs() < 1e-12 && m10.im.abs() < 1e-12);
        assert!(m11.re.abs() < 1e-12 && m11.im.abs() < 1e-12);
    }

    #[test]
    fn binomial_and_fact() {
        let f = factorials(4);
        assert_eq!(&f[..6], &[1.0, 1.0, 2.0, 6.0, 24.0, 120.0]);
        let b = binomials(4);
        assert_eq!(b, vec![1.0, 4.0, 6.0, 4.0, 1.0]);
    }

    #[test]
    fn half_moments_match_full() {
        use crate::harmonic::HalfExp;
        let parts = plummer(4096, [0.0; 3], 31);
        let tree = Octree::build(&parts, 24);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let p = 8;
        let ncells = tree.cells.len();
        let d = crate::harmonic::dim(p);
        let mut full = vec![C::ZERO; ncells * d];
        compute_moments(&bodies.coords(), &tree, p, &mut full);
        let mut half = HalfExp::zeros(ncells, p);
        compute_moments_half(&bodies.coords(), &tree, p, &mut half);
        for c in 0..ncells {
            for n in 0..=p {
                for m in 0..=n {
                    let a = full[c * d + idx(n, m as i32)];
                    let b = half.get(c, n, m as i32, p);
                    let tol = 1e-12 * (1.0 + a.re.abs() + b.re.abs());
                    assert!((a.re - b.re).abs() <= tol, "re c={c} n={n} m={m}");
                    let tol = 1e-12 * (1.0 + a.im.abs() + b.im.abs());
                    assert!((a.im - b.im).abs() <= tol, "im c={c} n={n} m={m}");
                }
            }
        }
        let mut par = HalfExp::zeros(ncells, p);
        compute_moments_half_par(&bodies.coords(), &tree, p, &mut par, 8);
        assert_eq!(half.re, par.re);
        assert_eq!(half.im, par.im);
        let pf = multipole_power(&full, ncells, p);
        let ph = multipole_power_half(&half, ncells, p);
        for i in 0..pf.len() {
            assert!(
                (pf[i] - ph[i]).abs() <= 1e-12 * (1.0 + pf[i].abs()),
                "pows[{i}]"
            );
        }
    }
}
