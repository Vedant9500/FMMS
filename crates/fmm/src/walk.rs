//! Mutual dual tree walk (Dehnen 2002).
//!
//! Starting from (root, root), a cell pair (A, B) is either
//!   - accepted on both sides -> mutual M2L (momentum-conserving);
//!   - split into the daughters of the larger cell;
//!   - computed directly (P2P) when both are leaves.
//!
//! P2P writes straight into `Bodies` (SoA slots, mutual/antisymmetric).
//! M2L dispatches to the rotation kernel for p >= ROT_P when a `RotCtx`
//! is supplied, else the naive O(p⁴) kernel.
//!
//! `dual_walk_par` runs in two phases with the same pair decomposition: a
//! work-stealing walk that records accepted M2L pairs (near-field P2P is done
//! inline into per-thread `Bodies` accumulators), then a bucketed replay of
//! the recorded pairs into per-thread `locals` accumulators, reduced into the
//! shared ones at the end. The set of (A, B) pairs processed is identical to
//! the serial walk; only accumulation order differs, so results agree to fp
//! reassociation rounding.

use crate::harmonic::C;
use crate::mac::accept_mutual;
use crate::rotation::RotCtx;
use crate::translate::{m2l_mutual_scratch, M2lScratch};
use crate::tree::Octree;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
static N_POP: AtomicU64 = AtomicU64::new(0);
static N_ACCEPT: AtomicU64 = AtomicU64::new(0);
static N_M2L: AtomicU64 = AtomicU64::new(0);
static N_P2P_SELF: AtomicU64 = AtomicU64::new(0);
static N_P2P_PAIR: AtomicU64 = AtomicU64::new(0);
static N_M2L_OPS: AtomicU64 = AtomicU64::new(0);
/// Reset walk counters; returns previous counts for printing.
pub fn walk_counts() -> (u64, u64, u64, u64, u64, u64) {
    (
        N_POP.swap(0, Ordering::Relaxed),
        N_ACCEPT.swap(0, Ordering::Relaxed),
        N_M2L.swap(0, Ordering::Relaxed),
        N_P2P_SELF.swap(0, Ordering::Relaxed),
        N_P2P_PAIR.swap(0, Ordering::Relaxed),
        N_M2L_OPS.swap(0, Ordering::Relaxed),
    )
}

/// Per-worker walk counters (folded into the globals at thread end so the
/// parallel path never does contended atomic RMWs per pair).
#[derive(Default, Clone, Copy)]
struct Counters {
    pop: u64,
    accept: u64,
    m2l: u64,
    selfp: u64,
    pair: u64,
    m2l_ops: u64,
}

// TEMPORARY phase instrumentation for Unit-1 optimization work.
static T_RECORD_MS: AtomicU64 = AtomicU64::new(0);
static T_MERGE_MS: AtomicU64 = AtomicU64::new(0);
static T_PART_MS: AtomicU64 = AtomicU64::new(0);
static T_ALLOC_MS: AtomicU64 = AtomicU64::new(0);
static T_REPLAY_MS: AtomicU64 = AtomicU64::new(0);
static T_REDUCE_MS: AtomicU64 = AtomicU64::new(0);

/// Reset + return the parallel-walk phase timings (ms).
pub fn walk_phase_ms() -> (u64, u64, u64, u64, u64, u64) {
    (
        T_RECORD_MS.swap(0, Ordering::Relaxed),
        T_MERGE_MS.swap(0, Ordering::Relaxed),
        T_PART_MS.swap(0, Ordering::Relaxed),
        T_ALLOC_MS.swap(0, Ordering::Relaxed),
        T_REPLAY_MS.swap(0, Ordering::Relaxed),
        T_REDUCE_MS.swap(0, Ordering::Relaxed),
    )
}

impl Counters {
    fn fold(&self) {
        N_POP.fetch_add(self.pop, Ordering::Relaxed);
        N_ACCEPT.fetch_add(self.accept, Ordering::Relaxed);
        N_M2L.fetch_add(self.m2l, Ordering::Relaxed);
        N_P2P_SELF.fetch_add(self.selfp, Ordering::Relaxed);
        N_P2P_PAIR.fetch_add(self.pair, Ordering::Relaxed);
        N_M2L_OPS.fetch_add(self.m2l_ops, Ordering::Relaxed);
    }
}

/// Handle one cell pair in the mutual walk, pushing any split daughters onto
/// `pending`. Shared by the serial `process_stack` and the parallel workers.
/// With `record = Some`, accepted M2L pairs are appended to the recorder
/// instead of being evaluated (used by `dual_walk_par` phase 1; phase 2
/// replays them). The evaluated pair set is identical either way.
#[inline]
fn process_pair(
    coords: &crate::bodies::BodyCoords, accum: &mut crate::bodies::BodyAccumView,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    locals: &mut [C],
    rot: Option<&mut RotCtx>,
    record: Option<&mut Vec<(u32, u32)>>,
    record_p2p: Option<&mut Vec<(u32, u32)>>,
    a: usize,
    b: usize,
    pending: &mut Vec<(usize, usize)>,
    cnt: &mut Counters,
    scratch: &mut M2lScratch,
) {
    let mut rot = rot;
    cnt.pop += 1;
    let ca = &tree.cells[a];
    let cb = &tree.cells[b];
    if a == b {
        if tree.is_leaf(a) {
            // P2P within the leaf.
            cnt.selfp += 1;
            if let Some(rp) = record_p2p {
                rp.push((a as u32, a as u32));
            }
            crate::p2p::p2p_self(coords, accum, ca.first, ca.count);
        } else {
            // All pairs of daughters including (i,i).
            for i in 0..8 {
                if ca.child_at(i as u32) < 0 {
                    continue;
                }
                for j in i..8 {
                    if ca.child_at(j as u32) >= 0 {
                        pending.push((ca.child_at(i as u32) as usize, ca.child_at(j as u32) as usize));
                    }
                }
            }
        }
    } else if accept_mutual(a, b, &tree.cells, pows, binom, p, eps, fmin) {
        cnt.accept += 1;
        cnt.m2l += 1;
        cnt.m2l_ops += 1;
        if let Some(rec) = record {
            rec.push((a as u32, b as u32));
        } else if p >= crate::rotation::ROT_P {
            if let Some(r) = rot.as_deref_mut() {
                r.m2l_pair(tree, a, b, moments, locals);
            } else {
                m2l_mutual_scratch(tree, a, b, moments, locals, p, scratch);
            }
        } else {
            m2l_mutual_scratch(tree, a, b, moments, locals, p, scratch);
        }
    } else if tree.is_leaf(a) && tree.is_leaf(b) {
        cnt.pair += 1;
        if let Some(rp) = record_p2p {
            rp.push((a as u32, b as u32));
        }
        crate::p2p::p2p_pair(coords, accum, ca.first, ca.count, cb.first, cb.count);
    } else if tree.is_leaf(a) {
        // Split the larger (non-leaf) cell b.
        for j in 0..8 {
            if cb.child_at(j as u32) >= 0 {
                pending.push((a, cb.child_at(j as u32) as usize));
            }
        }
    } else if tree.is_leaf(b) {
        for i in 0..8 {
            if ca.child_at(i as u32) >= 0 {
                pending.push((ca.child_at(i as u32) as usize, b));
            }
        }
    } else {
        // Split the larger cell (higher level = smaller; compare rho).
        if ca.rho >= cb.rho {
            for i in 0..8 {
                if ca.child_at(i as u32) >= 0 {
                    pending.push((ca.child_at(i as u32) as usize, b));
                }
            }
        } else {
            for j in 0..8 {
                if cb.child_at(j as u32) >= 0 {
                    pending.push((a, cb.child_at(j as u32) as usize));
                }
            }
        }
    }
}

/// Drain a stack of cell pairs, doing the M2L/P2P work. This is the serial
/// walk body (and the reference for the parallel walk's pair decomposition).
#[inline]
fn process_stack(
    coords: &crate::bodies::BodyCoords, accum: &mut crate::bodies::BodyAccumView,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    locals: &mut [C],
    rot: Option<&mut RotCtx>,
    stack: &mut Vec<(usize, usize)>,
) {
    let mut rot = rot;
    let mut cnt = Counters::default();
    let mut scratch = M2lScratch::new(p);
    while let Some((a, b)) = stack.pop() {
        process_pair(
            coords,
            accum,
            tree,
            p,
            eps,
            pows,
            binom,
            fmin,
            moments,
            locals,
            rot.as_deref_mut(),
            None,
            None,
            a,
            b,
            stack,
            &mut cnt,
            &mut scratch,
        );
    }
    cnt.fold();
}

/// Perform the dual tree walk, filling `locals` (from M2L) and updating
/// `bodies` in place (near-field P2P). The far-field potential is added
/// later by L2L + L2P.
pub fn dual_walk(
    coords: &crate::bodies::BodyCoords, accum: &mut crate::bodies::BodyAccumView,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    locals: &mut [C],
    rot: Option<&mut RotCtx>,
) {
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(1024);
    stack.push((0, 0));
    process_stack(
        coords, accum, tree, p, eps, pows, binom, fmin, moments, locals, rot, &mut stack,
    );
}

/// Pairs popped from the shared stack per lock acquisition. Small batches
/// keep a worker's M2L writes localized to the few parent cells of one
/// subtree (sibling pairs share cells), avoiding L2/DRAM write misses.
const BATCH: usize = 64;

/// In-place partition of recorded pairs into contiguous buckets (American-
/// flag MSD sort, one level) keyed by `key`. Cell ids are level-order
/// (BFS), so buckets group pairs by level proximity rather than subtree;
/// correctness is order-independent, only the old mutual replay's cache
/// locality assumption changed. Returns bucket end offsets (length
/// `nbuckets + 1`).
fn partition_pairs_by(
    pairs: &mut [(u32, u32)],
    ncells: usize,
    nbuckets: usize,
    key: impl Fn((u32, u32)) -> u32,
) -> Vec<usize> {
    let bucket = |id: u32| -> usize { (id as usize * nbuckets / ncells.max(1)).min(nbuckets - 1) };
    let mut ends = vec![0usize; nbuckets + 1];
    for &pr in pairs.iter() {
        ends[bucket(key(pr)) + 1] += 1;
    }
    for i in 0..nbuckets {
        ends[i + 1] += ends[i];
    }
    let mut next = ends.clone();
    for i in 0..nbuckets {
        while next[i] < ends[i + 1] {
            let pr = pairs[next[i]];
            let j = bucket(key(pr));
            if j == i {
                next[i] += 1;
            } else {
                let d = next[j];
                next[j] += 1;
                pairs.swap(next[i], d);
            }
        }
    }
    ends
}

/// Partition by `min(a, b)` — each mutual pair sits in its earlier cell's
/// subtree bucket.
fn partition_pairs(pairs: &mut [(u32, u32)], ncells: usize, nbuckets: usize) -> Vec<usize> {
    partition_pairs_by(pairs, ncells, nbuckets, |(a, b)| a.min(b))
}

/// Parallel dual tree walk with the same pair decomposition as `dual_walk`.
///
/// Two phases, to keep M2L accumulation cache-local:
///
/// 1. Work-stealing dual walk (per-thread stacks, half-stealing, `left`
///    counter for termination) that only *records* accepted M2L pairs;
///    near-field P2P accumulates directly into per-thread `Bodies` copies.
/// 2. The recorded pairs are partitioned in place into `min(a,b)` buckets
///    (subtree ranges) and replayed — mutual kernel (or the rotation kernel
///    for p ≥ ROT_P) — into per-thread `locals` accumulators, contiguous
///    bucket ranges per thread, then reduced.
///
/// A one-directional "dst-slab" replay (shared locals, no per-thread copies,
/// see `m2l_one_sided_scratch`) was prototyped and measured 2026-08-16: it
/// lost ~1.9× on kernel cost — the mutual kernel computes both directions
/// per inner-loop iteration sharing loads and one Θ table, while two
/// one-sided ops pay table build + loop overhead twice — and the memory
/// saving did not compensate at p=8. Revisit only with a cheaper one-sided
/// kernel (stage 3).
///
/// The set of (A, B) M2L pairs is identical to the serial walk; only
/// accumulation order differs, so results agree to fp reassociation rounding.
/// Requires `nthreads * (ncells·dim + N)·16` bytes of transient memory for
/// the accumulators plus `8` bytes per recorded M2L pair.
/// Phase 1 of the parallel walk as a reusable unit (GPU replay path consumes
/// it): work-stealing traversal that records accepted M2L pairs and
/// accumulates near-field P2P into per-thread `Bodies` copies.
/// Returns the merged pair list plus per-thread bodies.
/// The traversal is the former inlined phase 1 of `dual_walk_par`, moved
/// verbatim; the accepted-pair set is independent of steal order.
pub struct Recorded {
    pub pairs: Vec<(u32, u32)>,
    pub p2p: Vec<(u32, u32)>,
    pub tbodies: Vec<crate::bodies::BodyAccum>,
    pub record_ms: u64,
    pub merge_ms: u64,
}

/// Per-thread worker slot, cache-line padded so adjacent threads' mutable
/// headers never share a 64 B line (false sharing).
#[repr(align(64))]
struct WorkerSlot {
    pairs: Vec<(u32, u32)>,
    p2p: Vec<(u32, u32)>,
    accum: crate::bodies::BodyAccum,
}

/// Per-thread work stack, cache-line padded (see `WorkerSlot`).
#[repr(align(64))]
struct PaddedStack(std::sync::Mutex<Vec<(usize, usize)>>);

/// Per-worker recorded pair lists (not merged), for the dst-CSR replay.
pub struct RecordedSplit {
    pub pair_lists: Vec<Vec<(u32, u32)>>,
    pub p2p: Vec<(u32, u32)>,
    pub tbodies: Vec<crate::bodies::BodyAccum>,
    pub record_ms: u64,
}

pub fn record_pairs_par_split(
    coords: &crate::bodies::BodyCoords,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    nthreads: usize,
    need_p2p: bool,
) -> RecordedSplit {
    let t_start = std::time::Instant::now();
    let mut workers: Vec<WorkerSlot> = (0..nthreads)
        .map(|_| WorkerSlot {
            pairs: Vec::new(),
            p2p: Vec::new(),
            accum: crate::bodies::BodyAccum::zeros(coords.len()),
        })
        .collect();

    let stacks: Vec<PaddedStack> = (0..nthreads)
        .map(|_| PaddedStack(std::sync::Mutex::new(Vec::new())))
        .collect();
    stacks[0].0.lock().unwrap().push((0, 0));
    let left = AtomicUsize::new(1);
    let park = std::sync::Mutex::new(());
    let cv = std::sync::Condvar::new();

    std::thread::scope(|s| {
        let stacks = &stacks;
        let left = &left;
        let park = &park;
        let cv = &cv;
        for (i, slot) in workers.iter_mut().enumerate() {
            let (rec, rec_p2p, tb) = (&mut slot.pairs, &mut slot.p2p, &mut slot.accum);
            s.spawn(move || {
                let mut batch: Vec<(usize, usize)> = Vec::with_capacity(BATCH);
                let mut pending: Vec<(usize, usize)> = Vec::with_capacity(BATCH * 8);
                let mut cnt = Counters::default();
                let mut scratch = M2lScratch::new(p);
                let mut nolocals: [C; 0] = [];
                loop {
                    batch.clear();
                    {
                        let mut g = stacks[i].0.lock().unwrap();
                        let take = g.len().min(BATCH);
                        if take > 0 {
                            let total = g.len();
                            batch.extend(g.split_off(total - take));
                        }
                    }
                    if batch.is_empty() {
                        let mut stolen = false;
                        for v in 0..nthreads {
                            if v == i {
                                continue;
                            }
                            let mut g = stacks[v].0.lock().unwrap();
                            let n = g.len();
                            if n > 1 {
                                batch.extend(g.split_off(n - n / 2));
                                stolen = true;
                                break;
                            }
                        }
                        if !stolen && batch.is_empty() {
                            if left.load(Ordering::Acquire) == 0 {
                                break;
                            }
                            let mut g = park.lock().unwrap();
                            while left.load(Ordering::Acquire) > 0 {
                                g = cv.wait(g).unwrap();
                            }
                            if left.load(Ordering::Acquire) == 0 {
                                break;
                            }
                            continue;
                        }
                    }

                    pending.clear();
                    let mut aview = tb.view();
                    for &(a, b) in batch.iter() {
                        process_pair(
                            coords,
                            &mut aview,
                            tree,
                            p,
                            eps,
                            pows,
                            binom,
                            fmin,
                            moments,
                            &mut nolocals,
                            None,
                            Some(rec),
                            if need_p2p { Some(rec_p2p) } else { None },
                            a,
                            b,
                            &mut pending,
                            &mut cnt,
                            &mut scratch,
                        );
                    }

                    let k = pending.len();
                    let s = batch.len();
                    let mut g = stacks[i].0.lock().unwrap();
                    let was_empty = g.is_empty();
                    g.append(&mut pending);
                    let old = left.fetch_sub(s, Ordering::Relaxed);
                    let l = old - s + k;
                    left.fetch_add(k, Ordering::Release);
                    drop(g);
                    if was_empty || l == 0 {
                        cv.notify_all();
                    }
                }
                cnt.fold();
            });
        }
    });

    let t_record = t_start.elapsed().as_millis() as u64;
    let np2p: usize = workers.iter().map(|w| w.p2p.len()).sum();
    let mut p2p: Vec<(u32, u32)> = Vec::with_capacity(np2p);
    let mut pair_lists: Vec<Vec<(u32, u32)>> = Vec::with_capacity(workers.len());
    for w in &mut workers {
        pair_lists.push(std::mem::take(&mut w.pairs));
        p2p.append(&mut w.p2p);
    }
    let tbodies: Vec<crate::bodies::BodyAccum> =
        workers.into_iter().map(|w| w.accum).collect();
    T_RECORD_MS.store(t_record, Ordering::Relaxed);
    T_MERGE_MS.store(0, Ordering::Relaxed);
    RecordedSplit {
        pair_lists,
        p2p,
        tbodies,
        record_ms: t_record,
    }
}

pub fn record_pairs_par(
    coords: &crate::bodies::BodyCoords,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    nthreads: usize,
    need_p2p: bool,
) -> Recorded {
    let t_start = std::time::Instant::now();
    let split = record_pairs_par_split(
        coords, tree, p, eps, pows, binom, fmin, moments, nthreads, need_p2p,
    );
    let npairs: usize = split.pair_lists.iter().map(|l| l.len()).sum();
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(npairs);
    for l in split.pair_lists {
        pairs.extend(l);
    }
    let t_merge = t_start.elapsed().as_millis() as u64 - split.record_ms;
    T_MERGE_MS.store(t_merge, Ordering::Relaxed);
    Recorded {
        pairs,
        p2p: split.p2p,
        tbodies: split.tbodies,
        record_ms: split.record_ms,
        merge_ms: t_merge,
    }
}

/// Directed CSR rows: `src[row_ptr[c]..row_ptr[c+1]]` are the source cells of
/// `dst = c`. Every mutual pair contributes one entry to each endpoint.
pub struct DstCsr {
    pub row_ptr: Vec<usize>,
    pub src: Vec<u32>,
}

/// Two-pass lock-free build of the directed CSR from per-worker pair lists.
/// Histogram and scatter passes run in parallel (one task per worker list,
/// writing only its own `counts[t]`/`cursor[t]` segments); the prefix scan
/// between them is serial over `(cell, thread)`. Output is identical to the
/// fully serial build.
pub fn build_dst_csr(lists: &[Vec<(u32, u32)>], ncells: usize) -> DstCsr {
    let nt = lists.len();
    let mut counts = vec![0u32; nt * ncells];
    if nt > 1 && ncells > 0 {
        let mut pieces = counts.chunks_mut(ncells);
        std::thread::scope(|s| {
            for (list, piece) in lists.iter().zip(pieces.by_ref()) {
                s.spawn(move || {
                    for &(a, b) in list {
                        piece[a as usize] += 1;
                        piece[b as usize] += 1;
                    }
                });
            }
        });
    } else {
        for (t, list) in lists.iter().enumerate() {
            let base = t * ncells;
            for &(a, b) in list {
                counts[base + a as usize] += 1;
                counts[base + b as usize] += 1;
            }
        }
    }
    let mut row_ptr = vec![0usize; ncells + 1];
    let mut cursor = vec![0u32; nt * ncells];
    for c in 0..ncells {
        let mut sum = 0usize;
        for t in 0..nt {
            let n = counts[t * ncells + c] as usize;
            cursor[t * ncells + c] = (row_ptr[c] + sum) as u32;
            sum += n;
        }
        row_ptr[c + 1] = row_ptr[c] + sum;
    }
    let mut src = vec![0u32; row_ptr[ncells]];
    if nt > 1 && ncells > 0 {
        let src_ptr = crate::SendPtr(src.as_mut_ptr());
        let mut pieces = cursor.chunks_mut(ncells);
        std::thread::scope(|s| {
            for (list, piece) in lists.iter().zip(pieces.by_ref()) {
                let src_ptr = crate::SendPtr(src_ptr.ptr());
                s.spawn(move || {
                    for &(a, b) in list {
                        unsafe {
                            let ia = a as usize;
                            *src_ptr.ptr().add(piece[ia] as usize) = b;
                            piece[ia] += 1;
                            let ib = b as usize;
                            *src_ptr.ptr().add(piece[ib] as usize) = a;
                            piece[ib] += 1;
                        }
                    }
                });
            }
        });
    } else {
        for (t, list) in lists.iter().enumerate() {
            let base = t * ncells;
            for &(a, b) in list {
                let ia = base + a as usize;
                src[cursor[ia] as usize] = b;
                cursor[ia] += 1;
                let ib = base + b as usize;
                src[cursor[ib] as usize] = a;
                cursor[ib] += 1;
            }
        }
    }
    DstCsr { row_ptr, src }
}

pub fn dual_walk_par(
    coords: &crate::bodies::BodyCoords, accum: &mut crate::bodies::BodyAccumView,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &[C],
    locals: &mut [C],
    nthreads: usize,
) {
    let d = crate::harmonic::dim(p);
    let ncells = tree.cells.len();
    let n = coords.len();
    let use_rot = p >= crate::rotation::ROT_P;
    let t_start = std::time::Instant::now();

    // Phase 1: walk + record; P2P into private bodies copies.
    let rec = record_pairs_par(coords, tree, p, eps, pows, binom, fmin, moments, nthreads, false);
    let (t_record, t_merge) = (rec.record_ms, rec.merge_ms);
    let mut pairs = rec.pairs;
    let workers = rec.tbodies;
    let npairs = pairs.len();
    let nbuckets = 1024.min(ncells).max(1);
    let ends = partition_pairs(&mut pairs, ncells, nbuckets);
    let t_part = t_start.elapsed().as_millis() as u64 - t_record - t_merge;

    // Phase 2: replay into per-thread locals, contiguous bucket ranges.
    let t_alloc0 = t_start.elapsed().as_millis() as u64;
    let mut tls: Vec<Vec<C>> = (0..nthreads).map(|_| vec![C::ZERO; ncells * d]).collect();
    let target = npairs.div_ceil(nthreads);
    let mut bounds: Vec<usize> = vec![0];
    let mut acc = 0usize;
    for i in 0..nbuckets {
        acc += ends[i + 1] - ends[i];
        if acc >= target && bounds.len() < nthreads {
            acc = 0;
            bounds.push(ends[i + 1]);
        }
    }
    std::thread::scope(|s| {
        let mut it = tls.iter_mut();
        let pairs = &pairs;
        let nb = bounds.len();
        for j in 0..nb {
            let lo = bounds[j];
            let hi = if j + 1 < nb { bounds[j + 1] } else { npairs };
            let tl = it.next().unwrap();
            if hi <= lo {
                continue;
            }
            let mut rot = if use_rot { Some(RotCtx::new(p)) } else { None };
            let mut scratch = M2lScratch::new(p);
            s.spawn(move || {
                for &(a, b) in &pairs[lo..hi] {
                    match rot.as_mut() {
                        Some(r) => r.m2l_pair(tree, a as usize, b as usize, moments, tl),
                        None => m2l_mutual_scratch(
                            tree,
                            a as usize,
                            b as usize,
                            moments,
                            tl,
                            p,
                            &mut scratch,
                        ),
                    }
                }
            });
        }
    });

    // Reduce private accumulators into the shared ones. Split by element
    // range across threads; each element still sums its accumulators in
    // thread order, so the result is bit-identical to a serial reduce.
    let t_replay_done = t_start.elapsed().as_millis() as u64;
    {
        let total = ncells * d;
        let chunk = total.div_ceil(nthreads.max(1));
        let base = crate::SendPtr(locals.as_mut_ptr());
        let tls = &tls;
        std::thread::scope(|s| {
            for piece in locals.chunks_mut(chunk.max(1)) {
                let lo = unsafe { piece.as_ptr().offset_from(base.ptr()) } as usize;
                let base = crate::SendPtr(base.ptr());
                s.spawn(move || {
                    let locals: &mut [C] =
                        unsafe { std::slice::from_raw_parts_mut(base.ptr().add(lo), piece.len()) };
                    for (i, l) in locals.iter_mut().enumerate() {
                        let mut acc = *l;
                        for tl in tls.iter() {
                            acc = acc.add(tl[lo + i]);
                        }
                        *l = acc;
                    }
                });
            }
        });
    }
    {
        let chunk = n.div_ceil(nthreads.max(1));
        let bax = crate::SendPtr(accum.ax.as_mut_ptr());
        let bay = crate::SendPtr(accum.ay.as_mut_ptr());
        let baz = crate::SendPtr(accum.az.as_mut_ptr());
        let bpot = crate::SendPtr(accum.pot.as_mut_ptr());
        let workers = &workers;
        std::thread::scope(|s| {
            for k0 in (0..n).step_by(chunk.max(1)) {
                let k1 = (k0 + chunk).min(n);
                let (bax, bay, baz, bpot) = (
                    crate::SendPtr(bax.ptr()),
                    crate::SendPtr(bay.ptr()),
                    crate::SendPtr(baz.ptr()),
                    crate::SendPtr(bpot.ptr()),
                );
                s.spawn(move || unsafe {
                    for k in k0..k1 {
                        *bax.ptr().add(k) += workers.iter().map(|tb| tb.ax[k]).sum::<f64>();
                        *bay.ptr().add(k) += workers.iter().map(|tb| tb.ay[k]).sum::<f64>();
                        *baz.ptr().add(k) += workers.iter().map(|tb| tb.az[k]).sum::<f64>();
                        *bpot.ptr().add(k) += workers.iter().map(|tb| tb.pot[k]).sum::<f64>();
                    }
                });
            }
        });
    }
    let t_end = t_start.elapsed().as_millis() as u64;
    T_PART_MS.store(t_part, Ordering::Relaxed);
    T_ALLOC_MS.store(t_alloc0 - t_record - t_merge - t_part, Ordering::Relaxed);
    T_REPLAY_MS.store(t_replay_done - t_alloc0, Ordering::Relaxed);
    T_REDUCE_MS.store(t_end - t_replay_done, Ordering::Relaxed);
}

/// Half-size parallel walk: record, build the directed dst-CSR, and replay
/// one-sided M2L directly into disjoint shared `locals` rows. `locals` must
/// be zeroed by the caller.
pub fn dual_walk_par_half(
    coords: &crate::bodies::BodyCoords, accum: &mut crate::bodies::BodyAccumView,
    tree: &Octree,
    p: usize,
    eps: f64,
    pows: &[f64],
    binom: &[f64],
    fmin: &[f64],
    moments: &crate::harmonic::HalfExp,
    locals: &mut crate::harmonic::HalfExp,
    nthreads: usize,
) {
    let dh = crate::harmonic::dim_half(p);
    let ncells = tree.cells.len();
    let n = coords.len();
    let t_start = std::time::Instant::now();

    let split = record_pairs_par_split(coords, tree, p, eps, pows, binom, fmin, &[], nthreads, false);
    let t_record = split.record_ms;
    let workers = split.tbodies;
    let csr = build_dst_csr(&split.pair_lists, ncells);
    let t_part = t_start.elapsed().as_millis() as u64 - t_record;
    drop(split.pair_lists);

    let total = csr.row_ptr[ncells];
    let target = total.div_ceil(nthreads.max(1));
    let mut bounds: Vec<usize> = vec![0];
    let mut acc = 0usize;
    for c in 0..ncells {
        acc += csr.row_ptr[c + 1] - csr.row_ptr[c];
        if acc >= target && bounds.len() < nthreads {
            bounds.push(c + 1);
            acc = 0;
        }
    }
    bounds.push(ncells);
    let nb = bounds.len() - 1;
    let re = crate::SendPtr(locals.re.as_mut_ptr());
    let im = crate::SendPtr(locals.im.as_mut_ptr());
    std::thread::scope(|s| {
        for j in 0..nb {
            let lo = bounds[j];
            let hi = bounds[j + 1];
            if hi <= lo {
                continue;
            }
            let re = crate::SendPtr(re.ptr());
            let im = crate::SendPtr(im.ptr());
            let mut scratch = crate::m2l8::Scratch::new(p);
            let csr = &csr;
            s.spawn(move || {
                let lre = unsafe {
                    std::slice::from_raw_parts_mut(re.ptr().add(lo * dh), (hi - lo) * dh)
                };
                let lim = unsafe {
                    std::slice::from_raw_parts_mut(im.ptr().add(lo * dh), (hi - lo) * dh)
                };
                for c in lo..hi {
                    let a = csr.row_ptr[c];
                    let b = csr.row_ptr[c + 1];
                    if a == b {
                        continue;
                    }
                    let o = (c - lo) * dh;
                    crate::m2l8::m2l_row(
                        tree,
                        c,
                        &csr.src[a..b],
                        &moments.re,
                        &moments.im,
                        &mut lre[o..o + dh],
                        &mut lim[o..o + dh],
                        p,
                        &mut scratch,
                    );
                }
            });
        }
    });
    let t_replay_done = t_start.elapsed().as_millis() as u64;

    {
        let chunk = n.div_ceil(nthreads.max(1));
        let bax = crate::SendPtr(accum.ax.as_mut_ptr());
        let bay = crate::SendPtr(accum.ay.as_mut_ptr());
        let baz = crate::SendPtr(accum.az.as_mut_ptr());
        let bpot = crate::SendPtr(accum.pot.as_mut_ptr());
        let workers = &workers;
        std::thread::scope(|s| {
            for k0 in (0..n).step_by(chunk.max(1)) {
                let k1 = (k0 + chunk).min(n);
                let (bax, bay, baz, bpot) = (
                    crate::SendPtr(bax.ptr()),
                    crate::SendPtr(bay.ptr()),
                    crate::SendPtr(baz.ptr()),
                    crate::SendPtr(bpot.ptr()),
                );
                s.spawn(move || unsafe {
                    for k in k0..k1 {
                        *bax.ptr().add(k) += workers.iter().map(|tb| tb.ax[k]).sum::<f64>();
                        *bay.ptr().add(k) += workers.iter().map(|tb| tb.ay[k]).sum::<f64>();
                        *baz.ptr().add(k) += workers.iter().map(|tb| tb.az[k]).sum::<f64>();
                        *bpot.ptr().add(k) += workers.iter().map(|tb| tb.pot[k]).sum::<f64>();
                    }
                });
            }
        });
    }
    let t_end = t_start.elapsed().as_millis() as u64;
    T_PART_MS.store(t_part, Ordering::Relaxed);
    T_ALLOC_MS.store(0, Ordering::Relaxed);
    T_REPLAY_MS.store(t_replay_done - t_record - t_part, Ordering::Relaxed);
    T_REDUCE_MS.store(t_end - t_replay_done, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bodies::Bodies;
    use crate::harmonic::dim;
    use crate::models::{plummer, Particle};

    #[test]
    fn partition_pairs_buckets_and_preserves_multiset() {
        let ncells = 1000;
        let nbuckets = 16;
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut rng = 12345u64;
        let mut next = move || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u32 % ncells as u32
        };
        for _ in 0..5000 {
            pairs.push((next(), next()));
        }
        let mut sorted = pairs.clone();
        sorted.sort_unstable();
        let ends = partition_pairs(&mut pairs, ncells, nbuckets);
        assert_eq!(ends.len(), nbuckets + 1);
        assert_eq!(*ends.last().unwrap(), pairs.len());
        for i in 0..nbuckets {
            assert!(ends[i] <= ends[i + 1]);
            for &(a, b) in &pairs[ends[i]..ends[i + 1]] {
                let expect = (a.min(b) as usize * nbuckets / ncells).min(nbuckets - 1);
                assert_eq!(expect, i, "pair ({a},{b}) in bucket {i}");
            }
        }
        pairs.sort_unstable();
        assert_eq!(pairs, sorted);
    }

    #[test]
    fn dst_csr_matches_directed_pairs() {
        let ncells = 64;
        let mut lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 3];
        let mut rng = 987654321u64;
        let mut next = move || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u32 % ncells as u32
        };
        for t in 0..3 {
            for _ in 0..500 {
                let a = next();
                let b = next();
                if a != b {
                    lists[t].push((a, b));
                }
            }
        }
        let csr = build_dst_csr(&lists, ncells);
        let mut want: Vec<Vec<u32>> = vec![Vec::new(); ncells];
        for l in &lists {
            for &(a, b) in l {
                want[a as usize].push(b);
                want[b as usize].push(a);
            }
        }
        assert_eq!(
            csr.row_ptr[ncells],
            2 * lists.iter().map(|l| l.len()).sum::<usize>()
        );
        for c in 0..ncells {
            let mut got = csr.src[csr.row_ptr[c]..csr.row_ptr[c + 1]].to_vec();
            got.sort_unstable();
            want[c].sort_unstable();
            assert_eq!(got, want[c], "row {c}");
        }
    }

    #[test]
    fn parallel_half_matches_serial() {
        let n = 2048;
        let (p, eps, n_leaf, nthreads) = (8, 1e-5, 32, 8);
        let parts = plummer(n, [0.0; 3], 77);
        let tree = Octree::build(&parts, n_leaf);
        let ncells = tree.cells.len();
        let d = dim(p);
        let bodies0 = Bodies::from_parts(&parts, &tree.order);
        let mut moments = vec![C::ZERO; ncells * d];
        crate::moments::compute_moments(&bodies0.coords(), &tree, p, &mut moments);
        let pows = crate::moments::multipole_power(&moments, ncells, p);
        let binom = crate::moments::binomials(p);
        let (_, fmin) = crate::mac::f_prepass(&bodies0.coords(), &tree);

        let mut bs = bodies0.clone();
        let mut ls = vec![C::ZERO; ncells * d];
        {
            let (c, mut a) = bs.split_mut();
            dual_walk(&c, &mut a, &tree, p, eps, &pows, &binom, &fmin, &moments, &mut ls, None);
        }

        let mut half = crate::harmonic::HalfExp::zeros(ncells, p);
        crate::moments::compute_moments_half(&bodies0.coords(), &tree, p, &mut half);
        let hpows = crate::moments::multipole_power_half(&half, ncells, p);
        let mut bp = bodies0.clone();
        let mut lp = crate::harmonic::HalfExp::zeros(ncells, p);
        {
            let (c, mut a) = bp.split_mut();
            dual_walk_par_half(&c, &mut a, &tree, p, eps, &hpows, &binom, &fmin, &half, &mut lp, nthreads);
        }

        for c in 0..ncells {
            for ni in 0..=p {
                for m in 0..=ni {
                    let a = ls[c * d + crate::harmonic::idx(ni, m as i32)];
                    let b = lp.get(c, ni, m as i32, p);
                    let tol = 1e-6 * (1.0 + a.re.abs() + b.re.abs() + a.im.abs() + b.im.abs());
                    assert!(
                        (a.re - b.re).abs() < tol && (a.im - b.im).abs() < tol,
                        "locals c={c} n={ni} m={m}: ({},{}) vs ({},{})",
                        a.re,
                        a.im,
                        b.re,
                        b.im
                    );
                }
            }
        }
        for k in 0..n {
            for (a, b) in [
                (bs.ax[k], bp.ax[k]),
                (bs.ay[k], bp.ay[k]),
                (bs.az[k], bp.az[k]),
                (bs.pot[k], bp.pot[k]),
            ] {
                assert!(
                    (a - b).abs() < 1e-9 * (1.0 + a.abs() + b.abs()),
                    "particle {k}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn record_pairs_deterministic_set() {
        let n = 2048;
        let (p, eps, n_leaf, nthreads) = (4, 1e-2, 16, 4);
        let parts = plummer(n, [0.0; 3], 77);
        let tree = Octree::build(&parts, n_leaf);
        let d = dim(p);
        let ncells = tree.cells.len();
        let mut moments = vec![C::ZERO; ncells * d];
        let bodies = Bodies::from_parts(&parts, &tree.order);
        crate::moments::compute_moments(&bodies.coords(), &tree, p, &mut moments);
        let pows = crate::moments::multipole_power(&moments, ncells, p);
        let binom = crate::moments::binomials(p);
        let (_, fmin) = crate::mac::f_prepass(&bodies.coords(), &tree);
        let run = || {
            let rec = record_pairs_par(
                &bodies.coords(), &tree, p, eps, &pows, &binom, &fmin, &moments, nthreads, true,
            );
            assert!(!rec.pairs.is_empty());
            let mut s = rec.pairs;
            s.sort_unstable();
            s
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn record_p2p_leaf_pairs() {
        let n = 2048;
        let (p, eps, n_leaf, nthreads) = (4, 1e-2, 16, 4);
        let parts = plummer(n, [0.0; 3], 77);
        let tree = Octree::build(&parts, n_leaf);
        let d = dim(p);
        let ncells = tree.cells.len();
        let mut moments = vec![C::ZERO; ncells * d];
        let bodies = Bodies::from_parts(&parts, &tree.order);
        crate::moments::compute_moments(&bodies.coords(), &tree, p, &mut moments);
        let pows = crate::moments::multipole_power(&moments, ncells, p);
        let binom = crate::moments::binomials(p);
        let (_, fmin) = crate::mac::f_prepass(&bodies.coords(), &tree);
        let rec = record_pairs_par(
            &bodies.coords(), &tree, p, eps, &pows, &binom, &fmin, &moments, nthreads, true,
        );
        assert!(!rec.p2p.is_empty());
        for &(a, b) in &rec.p2p {
            assert!(tree.is_leaf(a as usize) && tree.is_leaf(b as usize));
        }
        // Every leaf appears (self pairs cover all leaves).
        let mut seen = vec![false; ncells];
        for &(a, b) in &rec.p2p {
            seen[a as usize] = true;
            seen[b as usize] = true;
        }
        for c in 0..ncells {
            if tree.is_leaf(c) {
                assert!(seen[c], "leaf {c} missing");
            }
        }
    }

    /// Run the walk both serial and threaded and check the M2L locals and the
    /// near-field accelerations agree to fp reassociation tolerance.
    /// `local_tol` is relative; p=8 locals are O(1) (reassociation ~1e-9),
    /// p=28 locals reach ~1e57 with cancellation (reassociation ~4e-6) but
    /// the forces from them cancel to 1e-8 (see end-to-end test).
    fn compare_walks(n: usize, p: usize, eps: f64, n_leaf: usize, nthreads: usize, local_tol: f64) {
        let parts = plummer(n, [0.0; 3], 77);
        let tree = Octree::build(&parts, n_leaf);
        let d = dim(p);
        let ncells = tree.cells.len();
        let mut moments = vec![C::ZERO; ncells * d];
        let bodies0 = Bodies::from_parts(&parts, &tree.order);
        crate::moments::compute_moments(&bodies0.coords(), &tree, p, &mut moments);
        let pows = crate::moments::multipole_power(&moments, ncells, p);
        let binom = crate::moments::binomials(p);
        let (_, fmin) = crate::mac::f_prepass(&bodies0.coords(), &tree);

        let mut bs = bodies0.clone();
        let mut ls = vec![C::ZERO; ncells * d];
        {
            let (c, mut a) = bs.split_mut();
            dual_walk(&c, &mut a, &tree, p, eps, &pows, &binom, &fmin, &moments, &mut ls, None);
        }

        let mut bp = bodies0.clone();
        let mut lp = vec![C::ZERO; ncells * d];
        {
            let (c, mut a) = bp.split_mut();
            dual_walk_par(&c, &mut a, &tree, p, eps, &pows, &binom, &fmin, &moments, &mut lp, nthreads);
        }

        for i in 0..ncells * d {
            // Any real pair-split bug would differ at the level of the summed
            // terms (~1 relative); `local_tol` sits well above reassociation
            // rounding while staying far below that.
            let tol = local_tol
                * (1.0 + ls[i].re.abs() + lp[i].re.abs() + ls[i].im.abs() + lp[i].im.abs());
            assert!(
                (ls[i].re - lp[i].re).abs() < tol && (ls[i].im - lp[i].im).abs() < tol,
                "locals[{i}]: serial ({},{}) vs par ({},{})",
                ls[i].re,
                ls[i].im,
                lp[i].re,
                lp[i].im
            );
        }
        let ntol = |a: f64, b: f64| 1e-10 * (1.0 + a.abs() + b.abs());
        for k in 0..n {
            assert!(
                (bs.ax[k] - bp.ax[k]).abs() < ntol(bs.ax[k], bp.ax[k]),
                "ax[{k}]"
            );
            assert!(
                (bs.ay[k] - bp.ay[k]).abs() < ntol(bs.ay[k], bp.ay[k]),
                "ay[{k}]"
            );
            assert!(
                (bs.az[k] - bp.az[k]).abs() < ntol(bs.az[k], bp.az[k]),
                "az[{k}]"
            );
            assert!(
                (bs.pot[k] - bp.pot[k]).abs() < ntol(bs.pot[k], bp.pot[k]),
                "pot[{k}]"
            );
        }
    }

    #[test]
    fn parallel_matches_serial_naive() {
        compare_walks(2048, 8, 1e-5, 16, 8, 1e-6);
    }

    #[test]
    fn parallel_matches_serial_rotation() {
        compare_walks(2048, 28, 1e-5, 16, 8, 1e-3);
    }

    #[test]
    fn parallel_single_thread_matches_serial() {
        compare_walks(1024, 6, 1e-4, 8, 1, 1e-6);
    }

    #[test]
    fn parallel_end_to_end_forces_match_serial() {
        // Physical output (accelerations) of threaded vs serial FMM.
        let parts = plummer(4096, [0.0; 3], 5);
        for (p, eps) in [(8, 1e-5), (28, 1e-5)] {
            let f = crate::fmm::Fmm::new(&parts, p, eps, 16);
            let sr = f.run(&parts);
            let pr = f.run_threaded(&parts, 8);
            for i in 0..parts.len() {
                for d in 0..3 {
                    let (a, b) = (sr.accel[i][d], pr.accel[i][d]);
                    let tol = 1e-8 * (1.0 + a.abs() + b.abs());
                    assert!(
                        (a - b).abs() < tol,
                        "accel[{i}][{d}] p={p}: serial {a} vs par {b}"
                    );
                }
                let (a, b) = (sr.pot[i], pr.pot[i]);
                assert!(
                    (a - b).abs() < 1e-8 * (1.0 + a.abs() + b.abs()),
                    "pot[{i}] p={p}"
                );
            }
        }
    }
}
