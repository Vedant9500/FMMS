//! FMM orchestration: build tree, bodies, moments, power, f pre-pass, walk,
//! L2L, L2P, scatter to particle-id order.

use crate::bodies::Bodies;
use crate::harmonic::{dim, C, HalfExp};
use crate::models::Particle;
use crate::rotation::RotCtx;
use crate::tree::{CenterMode, Octree};

pub struct Fmm {
    pub tree: Octree,
    pub p: usize,
    pub eps: f64,
    pub n_leaf: usize,
}

pub struct Result {
    pub accel: Vec<[f64; 3]>,
    pub pot: Vec<f64>,
    pub n_cells: usize,
}

/// Persistent per-run buffers, reused across timesteps (Stage 2 zero-churn
/// workspace). Buffers are resized as needed; every `+=`-accumulated buffer
/// (`moments`, `locals`, body accumulators, `f`, outputs) is explicitly
/// zeroed at the start of each run so stale values from step t-1 cannot
/// leak into step t. Pair lists/scratch inside the walk are still allocated
/// per call (they are returned/collected by the record phase, whose GPU
/// consumer shares that API).
#[derive(Default)]
pub struct FmmWorkspace {
    pub bodies: Bodies,
    pub moments: Vec<C>,
    pub locals: Vec<C>,
    pub moments_half: HalfExp,
    pub locals_half: HalfExp,
    pub pows: Vec<f64>,
    pub f: Vec<f64>,
    pub fmin: Vec<f64>,
    pub pot: Vec<f64>,
    pub accel: Vec<[f64; 3]>,
}

impl FmmWorkspace {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Gather `parts` into the workspace bodies (reallocating only when the
/// particle count changed) and zero the accumulators.
fn prepare_bodies(parts: &[Particle], tree: &Octree, ws: &mut FmmWorkspace) {
    if ws.bodies.x.len() != parts.len() {
        ws.bodies = Bodies::from_parts(parts, &tree.order);
    } else {
        ws.bodies.gather_into(parts, &tree.order);
    }
    ws.bodies.zero_accum();
}

fn prepare_out(n: usize, ws: &mut FmmWorkspace) {
    ws.pot.resize(n, 0.0);
    ws.pot.fill(0.0);
    ws.accel.resize(n, [0.0; 3]);
    ws.accel.fill([0.0; 3]);
}

impl Fmm {
    /// Build with expansion centers at the cell center of mass (Phase-0
    /// default; momentum-conserving).
    pub fn new(parts: &[Particle], p: usize, eps: f64, n_leaf: usize) -> Self {
        Fmm {
            tree: Octree::build(parts, n_leaf),
            p,
            eps,
            n_leaf,
        }
    }

    /// Build with an explicit center mode (com or Ritter bounding sphere).
    pub fn with_center(
        parts: &[Particle],
        p: usize,
        eps: f64,
        n_leaf: usize,
        mode: CenterMode,
    ) -> Self {
        Fmm {
            tree: Octree::build_with_mode(parts, n_leaf, mode),
            p,
            eps,
            n_leaf,
        }
    }

    /// Rebuild the tree in place for new positions (allocation reuse across
    /// timesteps). Identical result to dropping this `Fmm` and calling
    /// [`Fmm::new`] on the same parts.
    pub fn refresh(&mut self, parts: &[Particle]) {
        self.tree.refresh_with_mode(parts, self.tree.mode);
    }

    /// Run the full FMM (serial walk): returns accelerations and potentials
    /// (particle-id order).
    pub fn run(&self, parts: &[Particle]) -> Result {
        let mut ws = FmmWorkspace::new();
        let n_cells = self.run_impl_into(parts, 1, &mut ws);
        Result {
            accel: std::mem::take(&mut ws.accel),
            pot: std::mem::take(&mut ws.pot),
            n_cells,
        }
    }

    /// Run the full FMM with `nthreads` threads in the dual tree walk.
    pub fn run_threaded(&self, parts: &[Particle], nthreads: usize) -> Result {
        let mut ws = FmmWorkspace::new();
        let n_cells = self.run_impl_into(parts, nthreads.max(1), &mut ws);
        Result {
            accel: std::mem::take(&mut ws.accel),
            pot: std::mem::take(&mut ws.pot),
            n_cells,
        }
    }

    /// Run into a persistent workspace: results land in `ws.accel`/`ws.pot`
    /// (particle-id order); returns the cell count. Identical results to
    /// [`run_threaded`](Self::run_threaded) on the same inputs.
    pub fn run_threaded_into(
        &self,
        parts: &[Particle],
        nthreads: usize,
        ws: &mut FmmWorkspace,
    ) -> usize {
        self.run_impl_into(parts, nthreads.max(1), ws)
    }

    fn run_impl_into(&self, parts: &[Particle], nthreads: usize, ws: &mut FmmWorkspace) -> usize {
        if nthreads > 1 && self.p < crate::rotation::ROT_P && crate::m2l8::avx512_available() {
            return self.run_fast_into(parts, nthreads, ws);
        }
        let p = self.p;
        let d = dim(p);
        let ncells = self.tree.cells.len();
        let n = parts.len();
        prepare_bodies(parts, &self.tree, ws);
        ws.moments.resize(ncells * d, C::ZERO);
        ws.moments.fill(C::ZERO);
        {
            let coords = ws.bodies.coords();
            if nthreads > 1 {
                crate::moments::compute_moments_par(&coords, &self.tree, p, &mut ws.moments, nthreads);
            } else {
                crate::moments::compute_moments(&coords, &self.tree, p, &mut ws.moments);
            }
            crate::moments::multipole_power_into(&ws.moments, ncells, p, &mut ws.pows, nthreads);
            if nthreads > 1 {
                crate::mac::f_prepass_par_into(&coords, &self.tree, nthreads, &mut ws.f, &mut ws.fmin);
            } else {
                crate::mac::f_prepass_into(&coords, &self.tree, &mut ws.f, &mut ws.fmin);
            }
        }
        let binom = crate::moments::binomials(p);
        ws.locals.resize(ncells * d, C::ZERO);
        ws.locals.fill(C::ZERO);
        if nthreads <= 1 {
            let mut rot = if p >= crate::rotation::ROT_P {
                Some(RotCtx::new(p))
            } else {
                None
            };
            let (coords, mut accum) = ws.bodies.split_mut();
            crate::walk::dual_walk(
                &coords,
                &mut accum,
                &self.tree,
                p,
                self.eps,
                &ws.pows,
                &binom,
                &ws.fmin,
                &ws.moments,
                &mut ws.locals,
                rot.as_mut(),
            );
        } else {
            let (coords, mut accum) = ws.bodies.split_mut();
            crate::walk::dual_walk_par(
                &coords,
                &mut accum,
                &self.tree,
                p,
                self.eps,
                &ws.pows,
                &binom,
                &ws.fmin,
                &ws.moments,
                &mut ws.locals,
                nthreads,
            );
        }
        // L2L pass down: each cell adds its expansion to its children.
        if nthreads > 1 {
            crate::translate::l2l_down_par(&self.tree, &mut ws.locals, p, nthreads);
        } else {
            crate::translate::l2l_down(&self.tree, &mut ws.locals, p);
        }
        // L2P at particles + scatter slot -> particle id.
        prepare_out(n, ws);
        let (coords, accum) = ws.bodies.split_mut();
        if nthreads > 1 {
            crate::translate::l2p_scatter_par(
                &self.tree, &coords, &accum, &ws.locals, p, &mut ws.pot, &mut ws.accel, nthreads,
            );
        } else {
            crate::translate::l2p_scatter(
                &self.tree, &coords, &accum, &ws.locals, p, &mut ws.pot, &mut ws.accel,
            );
        }
        ncells
    }

    /// Half-size harmonics + directed dst-CSR replay (p < ROT_P only).
    fn run_fast_into(
        &self,
        parts: &[Particle],
        nthreads: usize,
        ws: &mut FmmWorkspace,
    ) -> usize {
        let p = self.p;
        let ncells = self.tree.cells.len();
        let n = parts.len();
        prepare_bodies(parts, &self.tree, ws);
        ws.moments_half.reset(ncells, p);
        {
            let coords = ws.bodies.coords();
            crate::moments::compute_moments_half_par(
                &coords,
                &self.tree,
                p,
                &mut ws.moments_half,
                nthreads,
            );
            crate::moments::multipole_power_half_into(&ws.moments_half, ncells, p, &mut ws.pows, nthreads);
            crate::mac::f_prepass_par_into(&coords, &self.tree, nthreads, &mut ws.f, &mut ws.fmin);
        }
        let binom = crate::moments::binomials(p);
        ws.locals_half.reset(ncells, p);
        {
            let (coords, mut accum) = ws.bodies.split_mut();
            crate::walk::dual_walk_par_half(
                &coords,
                &mut accum,
                &self.tree,
                p,
                self.eps,
                &ws.pows,
                &binom,
                &ws.fmin,
                &ws.moments_half,
                &mut ws.locals_half,
                nthreads,
            );
        }
        crate::translate::l2l_down_half_par(
            &self.tree,
            &mut ws.locals_half.re,
            &mut ws.locals_half.im,
            p,
            nthreads,
        );
        prepare_out(n, ws);
        {
            let (coords, accum) = ws.bodies.split_mut();
            crate::translate::l2p_scatter_half_par(
                &self.tree,
                &coords,
                &accum,
                &ws.locals_half.re,
                &ws.locals_half.im,
                p,
                &mut ws.pot,
                &mut ws.accel,
                nthreads,
            );
        }
        ncells
    }
}
