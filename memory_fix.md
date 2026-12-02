# FMMS Memory-Bandwidth & Traversal Optimization Plan

## Overview & Baseline

Profiling and code inspection of `crates/fmm` show that FMMS is not bottlenecked by tree traversal or floating-point math. On the CPU science path (`N = 10^6`, `p = 8`, `eps = 1e-5`, 8 threads), Phase-1 dual-tree walk (`record_pairs_par`) takes only **0.44 s** out of a **7.0-8.1 s** step. The real wall is DRAM traffic during M2L replay, per-step allocator churn, redundant harmonic storage, and an oversized tree from `n_leaf = 16`.

### Target Hardware & Active Workloads

| Parameter | Value |
|---|---|
| Target CPU | AMD Ryzen 7 7840HS (Zen 4): 32 KiB 8-way L1d/core, 1 MiB L2/core, 16 MiB L3, 32 ZMM AVX-512 regs, ~18.5 GB/s STREAM |
| CPU Science Path (`energy_gate.rs`, `fmm-bench`) | `N = 10^6`, `p = 8`, `eps = 1e-5`, KDK leapfrog (1,000 steps). Current: ~7.0-8.1 s/step (M2L replay: 5.64 s, `f_prepass`: 0.54 s, `record`: 0.44 s, `partition`: 0.21 s, `refresh`: 0.10 s) |
| GPU Visual Path (`crates/visual/src/gpufmm.rs`) | `N = 100k-300k`, `p = 4`, `eps = 1e-2`, `n_leaf = 64`, `k = 8` frozen steps. Current: 12-13 ms GPU step, ~140 ms CPU refresh (`f_prepass` 70 ms + `record_pairs` 50 ms + table build 20 ms) |
| CPU Target | ~1.0-1.5 s/step at `N = 10^6, p = 8, 8T` (plus clean 16T scaling with no OOM) |

---

## 1. Root Cause Diagnosis

1. **M2L Replay DRAM Wall (~5.64 s, ~70% of CPU step)** (`walk.rs:545-558`, `translate.rs:47-136`)
   - `partition_pairs` (`nbuckets = 1024`) puts ~340 cells per bucket on the `min(a, b)` side, while `max(a, b)` jumps pseudo-randomly across ~900 MB (`moments` 450 MB + private `tl` 450 MB), blowing out L2 and L3.
   - ~20.6M M2L pairs transfer ~5.2 KB each (~107 GB/step against 18.5 GB/s STREAM = ~5.8 s floor).
   - Inside `m2l_mutual_scratch`, `cma`/`cmb` are re-conjugated 41.2M times instead of once per cell, `theta_table_into` runs ~60 scalar divisions, and the inner loop executes 1,365 scalar AoS complex iterations per pair.

2. **Redundant Negative-m Harmonic Storage (2x Memory & Bandwidth Tax)** (`harmonic.rs:122-128, 166-172`)
   - `harmonic.rs` explicitly mirrors `m < 0` from `m > 0` via conjugate symmetry:
     - `Theta_n^{-k} = (-1)^k * conj(Theta_n^k)`
     - `Upsilon_n^{-k} = (-1)^k * conj(Upsilon_n^k)`
     - `M_n^{-k} = (-1)^k * conj(M_n^k)`, `F_n^{-k} = (-1)^k * conj(F_n^k)`, with `M_n^0, F_n^0` purely real.
   - Every cell currently stores all `(p + 1)^2 = 81` complex `C` values (1,296 B/cell at `p = 8`), even though only `(p + 1)(p + 2) / 2 = 45` complex entries (`m >= 0`, 720 B/cell) or 81 real `f64`s (648 B/cell) are independent.

3. **Oversized Tree from `n_leaf = 16`** (`tree.rs:414`, `bench/src/main.rs:14`, `p2p.rs:144, 263`)
   - Produces ~350k cells and 205,395 leaves averaging **4.87 bodies/leaf**.
   - Starves the 8-wide AVX-512 P2P loop (`while jj + 8 <= count`), dropping real-tree P2P to 17.3 GFLOPS vs 153.6 GFLOPS synthetic.
   - Inflates `moments` and `locals` to 450 MB each, `tls` to 3.6 GB, and M2L pairs to 20.6M.

4. **Per-Step Allocator Churn, Contention, and Per-Particle `f_prepass`**
   - **4.6 GB/step mmap/zeroing churn:** `dual_walk_par` (`walk.rs:520`) allocates `nthreads * 450 MB = 3.6 GB` of private `tls` locals (triggering OOM at 15-16 threads). `record_pairs_par` (`walk.rs:354-363`) clones all 8 arrays of `Bodies` (64 MB/thread = 512 MB at 8T, half read-only) and records ~2.6M `rec_p2p` pairs (~21 MB) that `dual_walk_par` immediately drops. `Fmm::run_impl` (`fmm.rs:74-136`) reallocates every working buffer per step.
   - **False sharing & 96 B copies:** `stacks` (`walk.rs:365`) and `workers` (`walk.rs:378`) pack adjacent threads' mutated headers onto shared 64-byte cache lines. `walk.rs:115-116`, `mac.rs:105`, and `translate.rs:57-58` copy 96-byte `Cell` structs by value on every pop/call.
   - **`f_prepass` (`mac.rs:99-147, 192-213`):** Runs `N` independent monopole walks from root 0 (`10^6` walks on CPU = 0.54 s; 70 ms = 50% of GPU visual refresh).

---

## 2. Rejected Approaches & Hard Constraints

Documented to avoid revisiting dead ends:

- **Inline parallel Mutual DTT (zero list storage):** Already tested and proven slower (11.89 s inline vs 7.13 s bucketed replay at 8T) due to poor temporal locality and either 3.6 GB private `tls` or atomic/lock contention. Keep Mutual DTT strictly for Phase-1 pair discovery (`record_pairs_par`).
- **Shift-grouped `(dx, dy, dz)` BLAS-3 or FFT M2L:** `tree.rs` places expansion centers at Center-of-Mass (`Com`) or Ritter sphere (`Sphere`) and `mac.rs` accepts cross-level pairs, so every `(a, b)` pair has a unique continuous displacement `r = cb.cen - ca.cen` (group size = 1). FFT/plane-wave M2L loses to direct/rotation M2L at `p = 4` and `p = 8` (deferred to `p > 30`).
- **Temporal list freezing past `k = 8` on dynamics:** Already observed to trigger secular disk heating runaway in `spiral_30k_200steps_stays_bound` past `k = 8`. On CPU, refresh + `f_prepass` + record + partition is <= 16% of step time anyway. (At most, reusing `fmin` alone for 4-8 steps may be tested later against `energy_gate`.)
- **Leaf-center approximation for `f_prepass`:** `mac.rs:135` computes the scalar sum `f_b = sum(m_a / r^2)` (not `|sum a|`), which still varies steeply across particles in a central Plummer core leaf. Evaluating `f_b` at `leaf.cen` risks overestimating `fmin` and loosening the MAC on `energy_gate`.
- **Setting `M_n^{-m} = 0` when dropping `-m` storage:** Previous Unit 5/7 attempt failed (`idx(2, -1)`, `idx(2, -2)`) because consumers assumed negative-`m` terms were zero. Every consumer must reconstruct `(-1)^k * conj(M_n^k)` for `l < 0`.
- **Deleting scalar reference M2L:** Keep `m2l_mutual` (`translate.rs:40`) intact for `rotation.rs::tests::m2l_rot_matches_naive` and existing unit tests (`AGENTS.md` rule).

---

## 3. Staged Implementation Plan

| Stage | Scope | Est. Effort | Expected Impact | Primary Files |
|---|---|---|---|---|
| **1** | Unroll `p2p_pair_avx512` + masked `jj` tails + `n_leaf` sweep | ~2 h | 2-3x immediate step speedup; shrinks tree 4-6x | `p2p.rs`, `bench/src/main.rs`, `energy_gate.rs` |
| **2** | Zero-churn workspace, read-only `Bodies`, padded stacks, fused `accept_mutual` | ~3-4 h | Cuts 1-4 GB/step page-fault churn; unblocks 16T | `bodies.rs`, `p2p.rs`, `walk.rs`, `mac.rs`, `fmm.rs`, `energy_gate.rs`, `gpufmm.rs`, `bench/src/main.rs` |
| **3** | Shared leaf-sphere walk + streaming per-particle AVX-512 `f_prepass` | ~3-4 h | 5-20x faster `f_prepass` (0.54 s -> ~0.07 s CPU; 70 ms -> ~7 ms GPU refresh) | `mac.rs` (auto-inherited by `gpufmm.rs`) |
| **4** | Half-size SoA harmonics + lock-free 2-pass `dst`-CSR + 8-source AVX-512 M2L | ~1-2 d | M2L replay 5.64 s -> ~0.3-0.5 s; deletes 3.6 GB `tls`; hits ~1.0-1.5 s total | `harmonic.rs`, `moments.rs`, `translate.rs`, `rotation.rs`, `walk.rs`, `fmm.rs`, `gpufmm.rs` |
| **5** | (Optional) BFS Octree + 64 B `HotCell` split | ~1 d | Halves Phase-1 traversal footprint; deletes `levels_csr()` | `tree.rs`, `mac.rs`, `walk.rs`, `gpufmm.rs` |

---

### Stage 1: Unroll `p2p_pair_avx512` + Masked Tails + `n_leaf` Sweep (~2 hours)

**Why fix P2P before sweeping:** `p2p_self_avx512` (`p2p.rs:123`) is `i`-unrolled x2, whereas `p2p_pair_avx512` (`p2p.rs:242-326`) runs scalar `for i in 0..a_count`, reloading and storing `b.ax/ay/az/pot` on every single `i`. Furthermore, at `n_leaf = 32..64`, average leaf size is ~15-25, so plenty of leaves have `count < 8` or non-multiple-of-8 remainders that currently fall into scalar `1.0 / r2.sqrt()` loops (`p2p.rs:218-221, 303-320`). Fixing both prevents P2P from distorting the `n_leaf` crossover.

1. Unroll the outer `i` loop in `p2p_pair_avx512` by 2-4 so each `b` vector chunk is loaded/stored once per 2-4 `i` particles.
2. Replace the scalar `jj` remainder tails in **both** `p2p_pair_avx512` (`p2p.rs:303-320`) and `p2p_self_avx512` (`p2p.rs:218-221`) with `_mm512_mask_*` masked AVX-512 operations. Verify against `p2p.rs`'s `1e-12` `avx512_*_matches_scalar` tests.
3. Add a CLI/env override for `n_leaf` in `crates/bench/src/main.rs` (currently hardcoded to 16 at lines 14, 556, 645, 659) and `crates/fmm/tests/energy_gate.rs` (hardcoded to 16 at line 143; note `exit_gate.rs:16` hardcodes 32).
4. Sweep `n_leaf in {16, 32, 48, 64, 96}` on `fmm-bench` (`N = 10^6, p = 8, eps = 1e-5, 8T`) and pick the optimum (expected 48-64, dropping `ncells` from ~350k to ~60-90k and raising avg leaf size from 4.87 to ~15-25).
5. Verify `exit_gate` and `energy_gate`.

---

### Stage 2: Zero-Churn Cleanup & Contention Fixes (~3-4 hours)

Zero math changes; removes allocator overhead, wasted copies, and false sharing while keeping existing cross-crate call sites working:

1. **Kill dead `rec_p2p` on CPU** (`walk.rs:440, 509`): Add `need_p2p: bool` to `record_pairs_par`. Pass `false` from `dual_walk_par` (keep `true` for `crates/visual/src/gpufmm.rs`). Saves ~21 MB + merge cost per step.
2. **Split read-only vs mutable `Bodies`** (`bodies.rs`, `walk.rs:354-363`, `p2p.rs`): Share `&BodyCoords { x, y, z, m }` (32 MB) read-only across threads and give each worker only `BodyAccum { ax, ay, az, pot }`. Cuts 256 MB of per-step cloning at 8T. Update cross-crate callers in `crates/visual/src/gpufmm.rs` (1712, 1782, 2456) and `crates/bench/src/main.rs` (`p2p_bench`, `body_view` at 222-236) if `Bodies` or `p2p_*` signatures change.
3. **Persistent `FmmWorkspace` with explicit zeroing** (`fmm.rs:74-136`, `energy_gate.rs:163`):
   - Add `run_threaded_into(&self, ..., ws: &mut FmmWorkspace)` reusing `Bodies`, `moments`, `pows`, `f`, `fmin`, `locals`, `pot`, `accel`, pair buffers, and scratch across timesteps.
   - Keep `Fmm::run(&self)` and `Fmm::run_threaded(&self)` working by delegating to `run_threaded_into`.
   - **Zeroing invariant:** Because `p2m_cell`, `m2m_cell`, `m2l`, and `l2l` all accumulate via `+=`, `run_threaded_into` **must explicitly zero `moments`, `locals`, and `BodyAccum`** at the start of every call so stale expansions from step `t - 1` cannot corrupt step `t`.
4. **Eliminate false sharing & 96 B copies** (`walk.rs:115, 365, 378`, `mac.rs:33, 64-95, 105`):
   - Wrap per-thread `stacks` and `workers` slots in `#[repr(align(64))]`.
   - Pass `&tree.cells[a]` / `&tree.cells[b]` by reference everywhere.
   - Fuse `accept(a, b) && accept(b, a)` into `accept_mutual(&Cell, &Cell)` so `dx, dy, dz, r2, sum_rho, r` are computed once. Preserve both asymmetric checks (`est_{a->b} * ca.mass / r2 < eps * fmin[b]` and `est_{b->a} * cb.mass / r2 < eps * fmin[a]`) and the exact `r == 0.0`, `denom == 0.0`, and `est == 0.0` short-circuits so Stage 2 stays bit-identical.

---

### Stage 3: Shared Leaf-Sphere Walk + Streaming Per-Particle AVX-512 `f_prepass` (~3-4 hours)

Eliminates the `10^6` redundant monopole walks in `mac.rs:99-147` while preserving exact per-particle `fmin` safety for Plummer cores and avoiding unbounded per-leaf allocations:

1. Loop over **leaves** instead of particles, maintaining a tiny stack/scratch accumulator `f_leaf[0..count]` for the current leaf's particles.
2. Perform a single tree walk per leaf using the leaf's bounding sphere `(leaf.cen, leaf.rho)`:
   - Accept an internal/leaf cell whenever `|cell.cen - leaf.cen| > cell.rho + leaf.rho` (by the triangle inequality, this guarantees `|cell.cen - p_k| > cell.rho` for every particle `p_k` in the leaf).
   - **Bounded streaming flush (no unbounded `Vec` on fat halo leaves):** Push accepted far-field cells into a fixed-size L1-resident scratch buffer (e.g., capacity 64). Whenever the buffer fills (or the walk finishes), flush all buffered cells against the leaf's actual particle positions `bodies.x/y/z[first..first+count]` in 8-wide AVX-512 into `f_leaf`, then reset the buffer.
   - For unaccepted near-field leaves (including the leaf against itself), evaluate exact `m_j / |p_k - q_j|^2` in AVX-512 with a mandatory **self-skip and coincident-point guard** (`_mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ)` matching `mac.rs:117` and `tree.rs:483`) so `i == j` and coincident particles never divide by zero.
3. Set `fmin[leaf] = min(f_leaf[0..count])`.
4. Verify `fmin` matches the reference within `< 1e-6` relative tolerance and passes `energy_gate`.
5. `crates/visual/src/gpufmm.rs:1719` automatically inherits this speedup (expected 70 ms -> ~5-10 ms on 100k GPU refresh).

---

### Stage 4: Half-Size SoA Harmonics + Parallel `dst`-CSR + 8-Source AVX-512 M2L (~1-2 days)

This is the core architectural fix that breaks the 18.5 GB/s DRAM ceiling, deletes the 3.6 GB `tls` buffer, and unlocks full 16-thread scaling.

#### 4A. Half-Size (`m >= 0` or Real-Packed) Cell-Major SoA Expansions
- Change `moments` and `locals` from full `(p + 1)^2 = 81` AoS `C` (1,296 B/cell) to cell-major SoA storing only `m >= 0`:
  - `dim_half = (p + 1)(p + 2) / 2` (`45` complex entries at `p = 8`: `moments_re[cell * dim_half + i]`, `moments_im[cell * dim_half + i]`, 720 B/cell, 44% DRAM cut; or real-packed 81 `f64`s = 648 B/cell, 50% DRAM cut).
  - Combined with `n_leaf = 64`, total `moments` at `N = 10^6` shrinks from ~450 MB down to **~55-61 MB**.
- Pre-conjugate `moments` once at the end of `compute_moments_par` (or fold the sign directly into the M2L pack step) instead of 41.2M times during replay.
- **Correctness & cross-crate updates:**
  - `P2M`, `M2M`, `multipole_power`, `L2L`, `L2P`: fold or synthesize `M_n^{-k} = (-1)^k * conj(M_n^k)` whenever `l < 0`.
  - `rotation.rs` (`p >= 20`): `RotCtx::apply` (`rotation.rs:339`) already copies into `self.tmp`; reconstruct `m < 0` into `self.tmp` in ~6 lines without modifying swap matrices.
  - `crates/visual/src/gpufmm.rs` (`1715-1722`): update calls to `compute_moments_par`, `multipole_power`, and `record_pairs_par` (and GPU moment upload layout if affected) to match the new `moments` representation.
  - Keep `m2l_mutual` (`translate.rs:40`) intact for `rotation.rs::tests::m2l_rot_matches_naive` and existing unit tests.
  - Parallelize `multipole_power` (`moments.rs:150`) so it does not become a serial tail.

#### 4B. Lock-Free 2-Pass Parallel `dst`-Grouped CSR
Replaces single-threaded `partition_pairs` (`walk.rs:267-302`), private `tls` buffers, and the `locals` reduction:

1. Keep workers' per-thread pair lists `pairs_t: Vec<(u32, u32)>` separate (do not merge onto thread 0).
2. **Pass 1 (parallel):** Each worker `t` histograms degrees into `counts[t][a] += 1; counts[t][b] += 1` (at `n_leaf = 64`, `ncells ~ 80k` -> 320 KB/thread, fits inside 1 MiB L2).
3. **Prefix scan:** Compute exclusive scan across `(cell, thread)` to get global CSR offsets `row_ptr[c]` and disjoint per-thread write cursors `off[t][c]` into `gsrc`.
4. **Pass 2 (parallel):** Each worker scatters `b` into `gsrc[off[t][a]++]` and `a` into `gsrc[off[t][b]++]`. Zero atomics, zero locks, zero serial merge.
5. **Parallel replay:** Assign contiguous Morton/DFS slabs of `dst` cells to threads. Each thread writes directly to its disjoint slice of shared `locals` (deleting 3.6 GB `tls` completely) while consecutive `dst` cells reuse shared far-field `src` cells hot in L2/L3.

#### 4C. L1d-Resident 8-Source AVX-512 M2L Kernel (`m2l_dst_avx512`)
Designed for Zen 4's 32 ZMM registers and 32 KiB 8-way L1d, dynamically sized for arbitrary `p = 2..19` (before `ROT_P = 20`) with no `vgatherdpd` in the inner loop:

- **Per-worker dynamic scratch (`M2lAvxScratch`, ~21.5 KB at `p = 8`, leaving ~10.5 KB L1d headroom):**
  - `src_re[dim][8]`, `src_im[dim][8]` (~10.4 KB at `p = 8`): Transpose 8 consecutive sources from `gsrc` once per chunk, expanding `M_k^{-|l|} = (-1)^{|l|} * conj(M_k^{|l|})` during the pack. Software-prefetch the next 8 sources.
  - `th_re[dim][8]`, `th_im[dim][8]` (~10.4 KB at `p = 8`): Compute 8 `theta_table`s in lockstep AVX-512 using a single `_mm512_div_pd` for `1.0 / r2` (replacing ~60 scalar divisions).
  - **Why `src` and `th` stay at full `dim(p)` (81) while `loc` & DRAM stay at `dim_half` (45):** In M2L, `F_n^m` indexes `Theta_{n+k}^{m+l}` where `l` spans `-k..=k`, so `m + l` goes negative even when `m >= 0`. Keeping `src` and `th` expanded to `dim(p)` in L1d keeps the inner FMA loop 100% contiguous and branchless.
  - `loc_re[dim_half]`, `loc_im[dim_half]` (scalar `f64`, **720 B** at `p = 8` instead of 5.8 KB): Reduce each 8-source chunk into scalar `loc` once per `(n, m)` (~15 chunks/cell * 45 = ~675 reductions vs ~110k FMAs, `< 0.5%` overhead).
- **Inner loop (`m >= 0` outputs only: 741 `(n, m, k, l)` terms vs 1,365 at `p = 8`):**
  - For each 8-source chunk, loop over output `(n, m)` (`0..dim_half`), holding only **two** ZMM accumulators (`acc_re`, `acc_im`) across the entire `(k, l)` sum using branchless `_mm512_fmadd_pd` (skipping imaginary work for `m == 0`), then add `_mm512_reduce_add_pd` into scalar `loc_re[idx]` / `loc_im[idx]`.
  - Store `locals[dst]` once after all chunks for `dst` complete.
- **Momentum symmetry note:** Because the pair list `(A, B)` is still symmetric (`accept_mutual`), evaluating `A -> B` and `B -> A` preserves total momentum to FMA rounding (`~1e-15` to `1e-16`), and negating `r` identically keeps it near `1e-17`. This relaxes bit-identical mutual M2L to relative-error equivalence per `OPTIMIZATION-PLAN.md` Stage 3.

---

### Stage 5 (Optional Polish): BFS Octree + 64-Byte `HotCell` Split (~1 day)

Only unlocked after Stage 4 removes `partition_pairs`'s dependency on DFS cell numbering:

1. Switch `Octree` construction (`tree.rs:404-445`) from DFS pre-order to level-order BFS so every parent's non-empty children are contiguous.
2. Split `Cell` (96 B) into:
   - `HotCell` (`#[repr(C, align(64))]`, exactly 64 B / 1 cache line): `cen: [f64; 3]` (24 B), `rho: f64` (8 B), `mass: f64` (8 B), `fmin: f64` (8 B), `first_child: u32` (4 B), `child_mask: u8` (1 B) = 53 B, packing `leaf: bool` (1 B), `level: u8` (1 B), and leaf `count: u16` (2 B, valid for `n_leaf <= 65535`) directly into the remaining 11 padding bytes.
   - Cold leaf body offset (`first: u32`, plus fallback count if ever needed) in a separate flat array.
   - Optionally store `pows` as `f32` (72 B -> 36 B/cell at `p = 8`, fitting 1 cache line), gated on `exit_gate`.
3. Delete `Octree::levels_csr()` (`tree.rs:236-254`) since BFS levels are already contiguous slices.
4. Update host-side `Octree` reads in `crates/visual/src/gpufmm.rs::cell_tables` (`1566-1639`) to match BFS indexing (no WGSL shader rewrite required; expected Phase-1 GPU refresh `record_pairs` drop: ~50 ms -> ~25 ms).

---

## 4. Verification & Acceptance Gates

Run after every stage before advancing:

- **Kernel parity (`p2p.rs`, `rotation.rs`):** `avx512_*_matches_scalar` (`< 1e-12`) and `m2l_rot_matches_naive`.
- **Accuracy (`exit_gate`):** `rms_s < 1e-4` (especially after Stage 1 `n_leaf` change, Stage 3 `f_prepass`, Stage 4 half-size/AVX-512 M2L, and any `f32` `pows`).
- **Momentum conservation (`integration.rs:45`, `energy_gate.rs:274`):** `netF / |F| < 1e-14` (`< 1e-12` in `energy_gate`).
- **Long-term dynamics (`energy_gate.rs`):** Collisional Plummer cluster energy drift `< 1e-3` over 1,000 steps.
- **GPU visual stability (`spiral_30k_200steps_stays_bound`):** No secular heating runaway; verify refresh time drops from ~140 ms.
- **Performance & scaling (`fmm-bench`):** Track `N = 10^6, p = 8, eps = 1e-5` step time, breakdown (`refresh`, `f_prepass`, `record`, `csr`, `m2l`, `p2p`), peak RSS, and 16-thread scaling (zero OOM).
