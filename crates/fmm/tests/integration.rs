//! Integration: FMM vs direct O(N²) for small random configurations.
//! The FMM should converge to the direct solution as p grows.
//! Error metric is the scaled error δa/f (eq 16b), not δa/|a| which
//! diverges for particles near the centre of mass.

use fmm::direct::{direct, scaled_error};
use fmm::fmm::{Fmm, FmmWorkspace};
use fmm::models::plummer;

#[test]
fn fmm_matches_direct_small() {
    let n = 256;
    let parts = plummer(n, [0.0; 3], 1234);
    let (a_ref, pot_ref) = direct(&parts);

    for (p, eps) in [(2, 1e-2), (3, 1e-3), (4, 1e-4), (5, 1e-5)] {
        let fmm = Fmm::new(&parts, p, eps, 16);
        let res = fmm.run(&parts);
        let (max_s, _, rms_s, rms_rel) = scaled_error(&a_ref, &res.accel, &parts);
        assert!(
            max_s < 10.0 * eps,
            "p={p} eps={eps}: max scaled error {max_s} too large"
        );
        assert!(
            rms_rel < 1e-2,
            "p={p} eps={eps}: rms relative error {rms_rel} too large"
        );
        assert!(
            rms_s < 10.0 * eps,
            "p={p} eps={eps}: rms scaled error {rms_s} too large"
        );
        // Potential: compare relative RMS.
        let mut rel = 0.0;
        for i in 0..n {
            let d = (res.pot[i] - pot_ref[i]).abs();
            let scale = pot_ref[i].abs().max(1e-12);
            rel += (d / scale) * (d / scale);
        }
        rel = (rel / n as f64).sqrt();
        assert!(rel < 1e-3, "p={p} eps={eps}: potential rel err {rel}");
    }
}

#[test]
fn momentum_conserved() {
    // Mutual kernel -> Newton's third law exact; total force must vanish to
    // machine precision.
    let n = 512;
    let parts = plummer(n, [0.0; 3], 99);
    let fmm = Fmm::new(&parts, 4, 1e-4, 16);
    let res = fmm.run(&parts);
    let mut fsum = [0.0; 3];
    let mut ftot = 0.0;
    for i in 0..n {
        let m = parts[i].mass;
        for d in 0..3 {
            fsum[d] += m * res.accel[i][d];
        }
        ftot += m
            * (res.accel[i][0].powi(2) + res.accel[i][1].powi(2) + res.accel[i][2].powi(2)).sqrt();
    }
    let norm = (fsum[0].powi(2) + fsum[1].powi(2) + fsum[2].powi(2)).sqrt();
    assert!(
        norm / ftot < 1e-14,
        "net force {norm} (rel {})",
        norm / ftot
    );
}

/// Workspace reuse must match fresh runs: the explicit zeroing of
/// accumulated buffers is what keeps step t-1 values out of step t.
#[test]
fn workspace_reuse_matches_fresh_runs() {
    let parts_a = plummer(512, [0.0; 3], 7);
    let parts_b = plummer(384, [0.0; 3], 8);
    for (p, eps, nthreads) in [(8usize, 1e-5f64, 4usize), (4, 1e-3, 1), (28, 1e-5, 4)] {
        let mut ws = FmmWorkspace::new();
        for parts in [&parts_a, &parts_b, &parts_a] {
            let f = Fmm::new(parts, p, eps, 32);
            let n_cells = f.run_threaded_into(parts, nthreads, &mut ws);
            let want = f.run_threaded(parts, nthreads);
            assert_eq!(n_cells, want.n_cells, "p={p} nthreads={nthreads}");
            // Tolerance, not equality: steal order varies run to run, so the
            // CSR source order (hence FP summation order) differs between
            // any two parallel runs. Stale-buffer carryover would show up
            // at O(1) relative magnitude, orders above this bound.
            let mut max_diff = 0.0f64;
            for i in 0..parts.len() {
                let tol = 1e-9 * (1.0 + want.accel[i][0].abs() + want.pot[i].abs());
                max_diff = max_diff.max((ws.accel[i][0] - want.accel[i][0]).abs() / tol);
                max_diff = max_diff.max((ws.accel[i][1] - want.accel[i][1]).abs() / tol);
                max_diff = max_diff.max((ws.accel[i][2] - want.accel[i][2]).abs() / tol);
                max_diff = max_diff.max((ws.pot[i] - want.pot[i]).abs() / tol);
            }
            assert!(
                max_diff < 1.0,
                "workspace reuse diverges (stale buffers?): p={p} nt={nthreads} n={} scaled_diff={max_diff:e}",
                parts.len()
            );
        }
    }
}
