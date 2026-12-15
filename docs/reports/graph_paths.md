# Graph round: BFS and PageRank, plus build fixes

The previous rounds covered reduce, sort, SpMV, FP8 GEMM, softmax, layer_norm
and SDPA. This round covers the last custom GPU kernels with a clear
algorithmic bottleneck (BFS and PageRank) and fixes issues found while
collecting the previous results.

## Environment and method

| Item       | Value                                                    |
| ---------- | -------------------------------------------------------- |
| GPU        | 8 x NVIDIA A100-SXM4-80GB, driver 595.45.04              |
| CUDA       | 12.9 (V12.9.86)                                          |
| Build      | Release (`-O3 -DNDEBUG`), sm_60/70/80/90 fat binary      |
| Benchmarks | Google Benchmark 1.9.1, `benchmark/benchmark_kernels.cu` |
| Runs       | one GPU at a time with `CUDA_VISIBLE_DEVICES=0`          |
| Sampling   | median of 3 repetitions, alternating baseline/current    |

The benchmark cases and the pre-optimization baseline are commit `afce0a7`.
The graph benchmark is a deterministic connected random graph with 8 out-edges
per vertex at 2^14, 2^16 and 2^18 vertices; PageRank runs 20 iterations and
BFS starts from vertex 0.

**Condition change during the round.** The clean baseline was measured at
13:55, before an external tenant occupied all eight GPUs (about 78 GiB per
device, 27-100% utilization). From about 14:20 onward, both binaries had to
run under that load. The old multi-kernel paths are much more sensitive to the
external scheduling delay than the new single-launch paths, so paired ratios
under that load are inflated and are not presented as clean numbers. The
table below therefore gives the clean baseline and the new implementation
measured while the tenant was still present; the new numbers are upper bounds
on its clean times, so the last column is a conservative lower bound on the
clean speedup.

| Benchmark              | Clean baseline us | New (under external load) us | Lower-bound speedup |
| ---------------------- | ----------------: | ---------------------------: | ------------------: |
| `BM_Bfs/16384`         |             563.5 |                        481.1 |               1.2x  |
| `BM_Bfs/65536`         |            1045.5 |                        546.4 |               1.9x  |
| `BM_Bfs/262144`        |            3936.9 |                       1285.6 |               3.1x  |
| `BM_PageRank/16384`    |            1709.7 |                        803.8 |               2.1x  |
| `BM_PageRank/65536`    |            3778.7 |                       1432.2 |               2.6x  |
| `BM_PageRank/262144`   |           13038.0 |                       6304.5 |               2.1x  |

An earlier revision of the cooperative PageRank path (four grid barriers per
iteration instead of the final two) was measured on idle GPUs at
607/1192/4622 us, i.e. 2.8x/3.2x/2.8x over the clean baseline. The final
version removes the two extra barriers; a clean final A/B is still open
because of the external tenant. `scripts/benchmark/ab_graph_gate.sh` passed
its 2x thresholds on a paired run under load (BFS 8-9x, PageRank 4-21x), but
that run is evidence for the structural change, not a clean performance
claim.

## What changed

### BFS

`bfs()` previously launched two kernels per level over all n vertices
(frontier scan plus merge), synchronised the host every level, and then
scanned every host distance to compute `visited_count`/`max_distance`.

The rewrite keeps a compact frontier double buffer and claims each newly
reached vertex with `atomicCAS` on its distance slot, so a vertex is written
once and appended once. A single cooperative launch runs all levels with one
`grid.sync()` per level, using a 512-slot per-block staging buffer for frontier
appends and falling back to a per-entry global append only for overflow. Result
statistics are reduced on device. Devices without cooperative launch keep a
multi-kernel fallback with the same frontier algorithm. `bfs()` returns with
the host arrays populated, as before; the graph is only uploaded when its
device arrays are missing, and `bfs.h` now says callers must re-upload after
editing host arrays.

### PageRank

`pagerank_iteration()` used to allocate and compute an out-degree array on
every call, and its scatter kernel binary-searched `row_offsets` for every
edge. `pagerank()` additionally downloaded every rank to the host on every
iteration to sum the L1 delta there, and synchronised per iteration.

Scatter is now one warp per CSR row: the source and degree come directly from
`row_offsets`, and lanes cover the row's edges. Finalize computes the L1 delta
on device. `pagerank()` runs the whole convergence loop in one cooperative
launch with ping-pong rank buffers, on-device stopping and a four-slot rotated
delta accumulator; the host synchronises once and receives the final ranks,
iteration count and last delta. A multi-kernel fallback is used when
cooperative launch is unavailable or refused. The documented sink-collapsing
semantics, option validation and `pagerank_iteration()` contract are
unchanged.

### Fixes from the previous round

- **FP8 backward scaling**: forward computes
  `C = scale_out * (A * scale_a)(B * scale_b)`, so `grad_B` must use
  `scale_out * scale_a`. The old code passed `scale_b` as its A scale, which
  was invisible while `scale_a == scale_b`. The code now passes `scale_a` and
  a new test pins asymmetric scales (`2`, `3`, `5`).
- **-Werror build**: three pre-existing diagnostics blocked
  `-DNOVA_WARNINGS_AS_ERRORS=ON`: a `size_t` to `unsigned` narrowing in
  `src/parallel/sort.cu`'s single-block branch, the unguarded duplicate
  `CUDA_CHECK` definition in `cuda/error/cuda_error.hpp`, and two ignored
  `[[nodiscard]]` `end_capture()` results in `fix_properties.cpp`. With those
  fixed, the full Werror build of `nova-tests`, `property_fixes` and
  `nova_benchmarks` succeeds.
- **matmul_batch stream regression**: a stream-capture test now proves
  `matmul_batch` runs on `options.stream` (the old behavior leaves the graph
  without the GEMM and the test sees a zero output).

## Verification

- Graph tests: `BFSTest` family 37/37 passed, including exact shortest paths
  on disconnected graphs, a 1024-level chain, parallel edges/self-loops,
  explicit streams, empty/zero-vertex errors and a 2048-leaf source that
  overflows the block staging buffer. PageRank 48/48 passed, including
  parallel edges, a hand-computed `pagerank_iteration` step, the one-iteration
  delta, and stream/upload refresh. Both families are included in the
  Release targeted run that also covers the earlier hot paths: 422 tests,
  413 passed, 9 multi-GPU tests skipped. The Debug run of the graph, FP8 and
  matmul filters is 104/104 passed.
- Properties: BFS 6/6 and PageRank 5/5 filtered runs passed; the full
  property suite is 424/424 on the Release build.
- Sanitizers: BFS memcheck/racecheck/synccheck 0 errors/hazards; PageRank
  memcheck 0 errors, racecheck 0 hazards.
- A 300-case random graph comparison against a host reference passed for both
  the cooperative and forced-fallback PageRank paths.
- FP8/Matmul targeted tests: 28/28 passed after the scaling and stream fixes.
- The full `-DNOVA_WARNINGS_AS_ERRORS=ON` build of `nova-tests`,
  `property_fixes` and `nova_benchmarks` succeeds.

## Limits

- The external tenant prevented a clean final graph A/B. The clean baseline
  and the under-load upper bounds above are separated explicitly; a clean
  paired rerun is the first thing to do when the GPUs are idle.
- BFS still uses one `grid.sync()` per level, so an extremely high-diameter
  chain pays one grid barrier per vertex. The 1024-level test passed; the old
  path paid a host round trip per level instead.
- If a device reports cooperative launch as supported but `cudaLaunchCooperativeKernel`
  fails for a transient reason, BFS throws rather than retrying the fallback;
  PageRank falls back for the configuration/unsupported errors it checks.
- `pagerank()` still uploads the graph on every call (the test pins that
  host-side edits are picked up), and its device-side L1 sum differs from the
  old host-order sum at float rounding level.
- The custom `cuda::algo::spmv` kernels remain unchanged and L2-bound, as
  described in `hot_paths.md`.
