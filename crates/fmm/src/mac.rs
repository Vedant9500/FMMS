//! Multipole acceptance criterion and the f pre-pass.
//!
//! Error estimate (Dehnen 2014):
//!   E_{A→B} = (1/M_A) Σ_{k=0}^p C(p,k) P_{k,A} ρ_{s,B}^{p-k} / r^p   (eq 13)
//!   E~_{A→B} = 8 max{ρ_z,A, ρ_s,B}/(ρ_z,A+ρ_s,B) E_{A→B}            (eq 15)
//! with z = s = com, so ρ_z = ρ_s = ρ.
//!
//! Acceptance (eq 16b):
//!   θ < 1  ∧  E~_{A→B} M_A/r² < ε · min_{b∈B}{f_b}
//! where f_b = Σ_{a≠b} m_a/|x_a-x_b|² (eq 4) is estimated by a p=0 treecode
//! monopole pre-pass with θ<1 (Dehnen §5.4.2).

use crate::tree::Octree;

/// Opening angle θ = (ρ_A + ρ_B) / r.
#[inline]
pub fn theta(ca: &crate::tree::Cell, cb: &crate::tree::Cell, r: f64) -> f64 {
    (ca.rho + cb.rho) / r
}

/// E~_{A→B} (eq 13 + 15). `pows` is the flat per-cell multipole-power array
/// (cells.len() * (p+1)); `binom` is the C(p,k) table. Returns None if r == 0.
pub fn error_estimate(
    ca_idx: usize,
    cb: &crate::tree::Cell,
    ca_mass: f64,
    ca_rho: f64,
    pows: &[f64],
    binom: &[f64],
    p: usize,
    r: f64,
) -> Option<f64> {
    if r == 0.0 {
        return None;
    }
    let r2 = r * r;
    let mut rp = 1.0f64;
    for _ in 0..p / 2 {
        rp *= r2;
    }
    if p % 2 == 1 {
        rp *= r;
    }
    // rho_B^j for j = 0..=p (stack array; p is bounded by ROT_P usage <= ~30).
    let mut rpows = [1.0f64; 64];
    for j in 1..=p {
        rpows[j] = rpows[j - 1] * cb.rho;
    }
    let base = ca_idx * (p + 1);
    let mut s = 0.0;
    for k in 0..=p {
        s += binom[k] * pows[base + k] * rpows[p - k];
    }
    let e = s / (ca_mass * rp);
    let denom = ca_rho + cb.rho;
    if denom == 0.0 {
        // Both cells are points: the monopole estimate is exact.
        return Some(0.0);
    }
    Some(8.0 * ca_rho.max(cb.rho) / denom * e)
}

/// Whether cell a may act on cell b via a multipole expansion (eq 16b).
pub fn accept(
    ca_idx: usize,
    cb_idx: usize,
    cells: &[crate::tree::Cell],
    pows: &[f64],
    binom: &[f64],
    p: usize,
    eps: f64,
    fmin: &[f64],
) -> bool {
    let ca = &cells[ca_idx];
    let cb = &cells[cb_idx];
    let dx = cb.cen[0] - ca.cen[0];
    let dy = cb.cen[1] - ca.cen[1];
    let dz = cb.cen[2] - ca.cen[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    // θ = (ρ_A+ρ_B)/r < 1 ⇔ r > ρ_A+ρ_B; compare in r² to defer the sqrt.
    let sum_rho = ca.rho + cb.rho;
    if r2 <= sum_rho * sum_rho {
        return false;
    }
    let r = r2.sqrt();
    match error_estimate(ca_idx, cb, ca.mass, ca.rho, pows, binom, p, r) {
        None => false,
        Some(est) => {
            if est == 0.0 {
                return true;
            }
            est * ca.mass / r2 < eps * fmin[cb_idx]
        }
    }
}

/// Fused mutual acceptance: `accept(a, b) && accept(b, a)` with the shared
/// geometry (dx/dy/dz, r2, sum_rho, r) computed once. Both asymmetric
/// checks and the `r == 0` / `denom == 0` / `est == 0` short-circuits kept,
/// so the result is identical to the two-call form.
pub fn accept_mutual(
    a_idx: usize,
    b_idx: usize,
    cells: &[crate::tree::Cell],
    pows: &[f64],
    binom: &[f64],
    p: usize,
    eps: f64,
    fmin: &[f64],
) -> bool {
    let ca = &cells[a_idx];
    let cb = &cells[b_idx];
    let dx = cb.cen[0] - ca.cen[0];
    let dy = cb.cen[1] - ca.cen[1];
    let dz = cb.cen[2] - ca.cen[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    let sum_rho = ca.rho + cb.rho;
    if r2 <= sum_rho * sum_rho {
        return false;
    }
    let r = r2.sqrt();
    match error_estimate(a_idx, cb, ca.mass, ca.rho, pows, binom, p, r) {
        None => false,
        Some(0.0) => match error_estimate(b_idx, ca, cb.mass, cb.rho, pows, binom, p, r) {
            None => false,
            Some(0.0) => true,
            Some(est) => est * cb.mass / r2 < eps * fmin[a_idx],
        },
        Some(est) => {
            if est * ca.mass / r2 >= eps * fmin[b_idx] {
                return false;
            }
            match error_estimate(b_idx, ca, cb.mass, cb.rho, pows, binom, p, r) {
                None => false,
                Some(0.0) => true,
                Some(est) => est * cb.mass / r2 < eps * fmin[a_idx],
            }
        }
    }
}

/// Monopole (p=0, θ<1) tree-walk estimate of f_b for one particle.
/// `stack` is caller-owned scratch, cleared per call.
fn f_walk(bodies: &crate::bodies::BodyCoords, tree: &Octree, i: usize, stack: &mut Vec<usize>) -> f64 {
    let pb = [bodies.x[i], bodies.y[i], bodies.z[i]];
    stack.clear();
    stack.push(0);
    let mut fi = 0.0;
    while let Some(c) = stack.pop() {
        let cell = tree.cells[c];
        if tree.is_leaf(c) {
            // Split the scan at slot i (when i sits in this leaf) so the
            // self-interaction branch leaves the inner loops. Both halves
            // clamp to the leaf's own slot range: i may lie outside it.
            let below = i.min(cell.first + cell.count);
            let above = cell.first.max(i + 1);
            for k in cell.first..below {
                let dx = pb[0] - bodies.x[k];
                let dy = pb[1] - bodies.y[k];
                let dz = pb[2] - bodies.z[k];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 0.0 {
                    fi += bodies.m[k] / r2;
                }
            }
            for k in above..cell.first + cell.count {
                let dx = pb[0] - bodies.x[k];
                let dy = pb[1] - bodies.y[k];
                let dz = pb[2] - bodies.z[k];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 0.0 {
                    fi += bodies.m[k] / r2;
                }
            }
        } else {
            let dx = pb[0] - cell.cen[0];
            let dy = pb[1] - cell.cen[1];
            let dz = pb[2] - cell.cen[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > cell.rho * cell.rho {
                fi += cell.mass / d2;
            } else {
                for &ch in &cell.children() {
                    if ch >= 0 {
                        stack.push(ch as usize);
                    }
                }
            }
        }
    }
    fi
}

const FAR_BUF: usize = 64;

fn leaf_ids(tree: &Octree) -> Vec<u32> {
    (0..tree.cells.len())
        .filter(|&c| tree.is_leaf(c))
        .map(|c| c as u32)
        .collect()
}

/// Add the monopole contribution of buffered far-field cells to one leaf's
/// particles (8-wide, masked tail).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn flush_far_avx512(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    first: usize,
    far: &[u32],
    f: &mut [f64],
) {
    use std::arch::x86_64::*;
    let count = f.len();
    let one = _mm512_set1_pd(1.0);
    for &cid in far {
        let cell = &tree.cells[cid as usize];
        let cx = _mm512_set1_pd(cell.cen[0]);
        let cy = _mm512_set1_pd(cell.cen[1]);
        let cz = _mm512_set1_pd(cell.cen[2]);
        let mass = _mm512_set1_pd(cell.mass);
        let mut k = 0usize;
        while k + 8 <= count {
            let px = _mm512_loadu_pd(bodies.x.as_ptr().add(first + k));
            let py = _mm512_loadu_pd(bodies.y.as_ptr().add(first + k));
            let pz = _mm512_loadu_pd(bodies.z.as_ptr().add(first + k));
            let dx = _mm512_sub_pd(px, cx);
            let dy = _mm512_sub_pd(py, cy);
            let dz = _mm512_sub_pd(pz, cz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let inv = _mm512_div_pd(one, r2);
            let fv = _mm512_loadu_pd(f.as_ptr().add(k));
            _mm512_storeu_pd(f.as_mut_ptr().add(k), _mm512_fmadd_pd(mass, inv, fv));
            k += 8;
        }
        if k < count {
            let rem = count - k;
            let mask = ((1u32 << rem) - 1) as __mmask8;
            let px = _mm512_maskz_loadu_pd(mask, bodies.x.as_ptr().add(first + k));
            let py = _mm512_maskz_loadu_pd(mask, bodies.y.as_ptr().add(first + k));
            let pz = _mm512_maskz_loadu_pd(mask, bodies.z.as_ptr().add(first + k));
            let dx = _mm512_sub_pd(px, cx);
            let dy = _mm512_sub_pd(py, cy);
            let dz = _mm512_sub_pd(pz, cz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let inv = _mm512_div_pd(one, r2);
            let fv = _mm512_maskz_loadu_pd(mask, f.as_ptr().add(k));
            _mm512_mask_storeu_pd(
                f.as_mut_ptr().add(k),
                mask,
                _mm512_add_pd(fv, _mm512_mul_pd(mass, inv)),
            );
        }
    }
}

/// Add exact near-field particle contributions from one leaf to another.
/// `r2 > 0` excludes self and coincident pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_near_avx512(
    bodies: &crate::bodies::BodyCoords,
    p_first: usize,
    p_count: usize,
    q_first: usize,
    q_count: usize,
    f: &mut [f64],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_pd();
    for k in 0..p_count {
        let px = _mm512_set1_pd(bodies.x[p_first + k]);
        let py = _mm512_set1_pd(bodies.y[p_first + k]);
        let pz = _mm512_set1_pd(bodies.z[p_first + k]);
        let mut acc = zero;
        let mut jj = 0usize;
        while jj + 8 <= q_count {
            let qx = _mm512_loadu_pd(bodies.x.as_ptr().add(q_first + jj));
            let qy = _mm512_loadu_pd(bodies.y.as_ptr().add(q_first + jj));
            let qz = _mm512_loadu_pd(bodies.z.as_ptr().add(q_first + jj));
            let mq = _mm512_loadu_pd(bodies.m.as_ptr().add(q_first + jj));
            let dx = _mm512_sub_pd(px, qx);
            let dy = _mm512_sub_pd(py, qy);
            let dz = _mm512_sub_pd(pz, qz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let valid = _mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ);
            acc = _mm512_add_pd(acc, _mm512_maskz_div_pd(valid, mq, r2));
            jj += 8;
        }
        if jj < q_count {
            let rem = q_count - jj;
            let mask = ((1u32 << rem) - 1) as __mmask8;
            let qx = _mm512_maskz_loadu_pd(mask, bodies.x.as_ptr().add(q_first + jj));
            let qy = _mm512_maskz_loadu_pd(mask, bodies.y.as_ptr().add(q_first + jj));
            let qz = _mm512_maskz_loadu_pd(mask, bodies.z.as_ptr().add(q_first + jj));
            let mq = _mm512_maskz_loadu_pd(mask, bodies.m.as_ptr().add(q_first + jj));
            let dx = _mm512_sub_pd(px, qx);
            let dy = _mm512_sub_pd(py, qy);
            let dz = _mm512_sub_pd(pz, qz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let valid = _mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ) & mask;
            acc = _mm512_add_pd(acc, _mm512_maskz_div_pd(valid, mq, r2));
        }
        f[k] += _mm512_reduce_add_pd(acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn walk_leaf_avx512(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    leaf: usize,
    f: &mut [f64],
    stack: &mut Vec<usize>,
    far: &mut [u32; FAR_BUF],
) {
    let lc = tree.cells[leaf];
    let first = lc.first;
    let mut nfar = 0usize;
    stack.clear();
    stack.push(0);
    while let Some(c) = stack.pop() {
        let cell = &tree.cells[c];
        let dx = cell.cen[0] - lc.cen[0];
        let dy = cell.cen[1] - lc.cen[1];
        let dz = cell.cen[2] - lc.cen[2];
        let rs = cell.rho + lc.rho;
        if dx * dx + dy * dy + dz * dz > rs * rs {
            far[nfar] = c as u32;
            nfar += 1;
            if nfar == FAR_BUF {
                flush_far_avx512(bodies, tree, first, &far[..nfar], f);
                nfar = 0;
            }
        } else if tree.is_leaf(c) {
            let q = tree.cells[c];
            add_near_avx512(bodies, first, f.len(), q.first, q.count, f);
        } else {
            for &ch in &cell.children() {
                if ch >= 0 {
                    stack.push(ch as usize);
                }
            }
        }
    }
    if nfar > 0 {
        flush_far_avx512(bodies, tree, first, &far[..nfar], f);
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn f_prepass_shared_avx512(bodies: &crate::bodies::BodyCoords, tree: &Octree, f: &mut [f64]) {
    let leaves = leaf_ids(tree);
    let mut stack: Vec<usize> = Vec::with_capacity(256);
    let mut far = [0u32; FAR_BUF];
    for &l in &leaves {
        let cell = tree.cells[l as usize];
        let fs = &mut f[cell.first..cell.first + cell.count];
        walk_leaf_avx512(bodies, tree, l as usize, fs, &mut stack, &mut far);
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn f_prepass_shared_par_avx512(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    f: &mut [f64],
    nthreads: usize,
) {
    let leaves = leaf_ids(tree);
    if nthreads <= 1 || leaves.len() <= 1 {
        f_prepass_shared_avx512(bodies, tree, f);
        return;
    }
    let target = f.len().div_ceil(nthreads);
    let mut bounds = vec![0usize];
    let mut acc = 0usize;
    for (i, &l) in leaves.iter().enumerate() {
        acc += tree.cells[l as usize].count;
        if acc >= target && bounds.len() < nthreads {
            bounds.push(i + 1);
            acc = 0;
        }
    }
    let nb = bounds.len();
    let base = crate::SendPtr(f.as_mut_ptr());
    std::thread::scope(|s| {
        for j in 0..nb {
            let lo = bounds[j];
            let hi = if j + 1 < nb {
                bounds[j + 1]
            } else {
                leaves.len()
            };
            if hi <= lo {
                continue;
            }
            let leaves = &leaves;
            let base = crate::SendPtr(base.ptr());
            s.spawn(move || {
                let mut stack: Vec<usize> = Vec::with_capacity(256);
                let mut far = [0u32; FAR_BUF];
                for &l in &leaves[lo..hi] {
                    let cell = tree.cells[l as usize];
                    let fs = std::slice::from_raw_parts_mut(base.ptr().add(cell.first), cell.count);
                    walk_leaf_avx512(bodies, tree, l as usize, fs, &mut stack, &mut far);
                }
            });
        }
    });
}

/// Per-cell fmin from per-particle f (children appear after parents in the
/// cell array, so the reverse sweep sees leaves first).
fn fmin_of_into(f: &[f64], tree: &Octree, fmin: &mut Vec<f64>) {
    let ncells = tree.cells.len();
    fmin.clear();
    fmin.resize(ncells, f64::INFINITY);
    for c in (0..ncells).rev() {
        let cell = tree.cells[c];
        if tree.is_leaf(c) {
            let mut m = f64::INFINITY;
            for k in cell.first..cell.first + cell.count {
                m = m.min(f[k]);
            }
            fmin[c] = m;
        } else {
            let mut m = f64::INFINITY;
            for &ch in &cell.children() {
                if ch >= 0 {
                    m = m.min(fmin[ch as usize]);
                }
            }
            fmin[c] = m;
        }
    }
}

/// Estimate f_b = Σ_{a≠b} m_a/|x_a-x_b|² for every particle with a p=0
/// treecode (monopole, θ<1). Returns (per-particle f_b, per-cell min).
pub fn f_prepass(bodies: &crate::bodies::BodyCoords, tree: &Octree) -> (Vec<f64>, Vec<f64>) {
    let mut f = Vec::new();
    let mut fmin = Vec::new();
    f_prepass_into(bodies, tree, &mut f, &mut fmin);
    (f, fmin)
}

/// Buffer-reusing `f_prepass` (workspace path). `f` is zeroed first: the
/// shared walk accumulates into it with `+=`.
pub fn f_prepass_into(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    f: &mut Vec<f64>,
    fmin: &mut Vec<f64>,
) {
    let n = bodies.len();
    f.clear();
    f.resize(n, 0.0);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                f_prepass_shared_avx512(bodies, tree, f);
            }
            fmin_of_into(f, tree, fmin);
            return;
        }
    }
    let mut stack: Vec<usize> = Vec::with_capacity(64);
    for i in 0..n {
        f[i] = f_walk(bodies, tree, i, &mut stack);
    }
    fmin_of_into(f, tree, fmin);
}

/// Parallel `f_prepass`: disjoint contiguous particle ranges per thread.
/// Bit-identical to `f_prepass` — each f_b is an independent serial sum, and
/// the fmin sweep is unchanged. Bodies are in Morton order, so contiguous
/// chunks each span many octants, which balances the walk cost.
pub fn f_prepass_par(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    nthreads: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut f = Vec::new();
    let mut fmin = Vec::new();
    f_prepass_par_into(bodies, tree, nthreads, &mut f, &mut fmin);
    (f, fmin)
}

/// Buffer-reusing parallel `f_prepass` (workspace path); see `f_prepass_into`.
pub fn f_prepass_par_into(
    bodies: &crate::bodies::BodyCoords,
    tree: &Octree,
    nthreads: usize,
    f: &mut Vec<f64>,
    fmin: &mut Vec<f64>,
) {
    let n = bodies.len();
    f.clear();
    f.resize(n, 0.0);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                f_prepass_shared_par_avx512(bodies, tree, f, nthreads);
            }
            fmin_of_into(f, tree, fmin);
            return;
        }
    }
    let chunk = n.div_ceil(nthreads.max(1));
    std::thread::scope(|s| {
        for (t, piece) in f.chunks_mut(chunk).enumerate() {
            let base = t * chunk;
            s.spawn(move || {
                let mut stack: Vec<usize> = Vec::with_capacity(64);
                for (off, v) in piece.iter_mut().enumerate() {
                    *v = f_walk(bodies, tree, base + off, &mut stack);
                }
            });
        }
    });
    fmin_of_into(f, tree, fmin);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{plummer, Particle};

    #[test]
    fn f_prepass_small() {
        // Two particles: f = m/d² each.
        let parts = vec![
            Particle {
                mass: 1.0,
                pos: [0.0, 0.0, 0.0],
            },
            Particle {
                mass: 2.0,
                pos: [3.0, 0.0, 0.0],
            },
        ];
        let tree = Octree::build(&parts, 1);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let (f, _) = f_prepass(&bodies.coords(), &tree);
        assert!((f[0] - 2.0 / 9.0).abs() < 1e-12);
        assert!((f[1] - 1.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn accept_mutual_matches_pair_of_accepts() {
        let parts = plummer(512, [0.0; 3], 11);
        let tree = Octree::build(&parts, 16);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let p = 6;
        let d = crate::harmonic::dim(p);
        let ncells = tree.cells.len();
        let mut moments = vec![crate::harmonic::C::ZERO; ncells * d];
        crate::moments::compute_moments(&bodies.coords(), &tree, p, &mut moments);
        let pows = crate::moments::multipole_power(&moments, ncells, p);
        let binom = crate::moments::binomials(p);
        let (_, fmin) = f_prepass(&bodies.coords(), &tree);
        for eps in [1e-6, 1e-4, 1e-2] {
            for a in 0..ncells {
                for b in 0..ncells {
                    let want = accept(a, b, &tree.cells, &pows, &binom, p, eps, &fmin)
                        && accept(b, a, &tree.cells, &pows, &binom, p, eps, &fmin);
                    let got = accept_mutual(
                        a, b, &tree.cells, &pows, &binom, p, eps, &fmin,
                    );
                    assert_eq!(got, want, "a={a} b={b} eps={eps}");
                }
            }
        }
    }

    #[test]
    fn f_prepass_par_matches_serial() {
        let parts = plummer(2048, [0.0; 3], 11);
        let tree = Octree::build(&parts, 16);
        let bodies = crate::bodies::Bodies::from_parts(&parts, &tree.order);
        let (f1, m1) = f_prepass(&bodies.coords(), &tree);
        let (f2, m2) = f_prepass_par(&bodies.coords(), &tree, 8);
        assert_eq!(f1, f2);
        assert_eq!(m1, m2);
    }
}
