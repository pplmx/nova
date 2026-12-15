# Other hot paths: SpMV, FP8 GEMM, softmax, layer_norm and attention

The first performance round covered reduce and sort (see
[performance.md](performance.md)). This follow-up round covers the next set of
public paths that still had in-tree kernels or per-call wrapper overhead: the
cuSPARSE SpMV wrapper, FP8 GEMM, the legacy softmax and layer_norm forward
paths, and multi-head scaled-dot-product attention (SDPA).

The graph kernels and the follow-up fixes are in
[graph_paths.md](graph_paths.md).

The benchmark cases were added in `ad9c003` (`benchmark/benchmark_kernels.cu`).
The baseline binary below is built from that commit, before the optimizations,
and the current binary from the tree that contains them. The two binaries were
run alternately on the same pinned GPU; the ratio in each table is the slower
baseline reading divided by the faster current reading of two rounds, which is
the conservative pairing.

## Environment

| Item       | Value                                                                                        |
| ---------- | -------------------------------------------------------------------------------------------- |
| GPU        | 8 x NVIDIA A100-SXM4-80GB, driver 595.45.04                                                  |
| CUDA       | 12.9 (V12.9.86)                                                                              |
| Build      | Release (`-O3 -DNDEBUG`), sm_60/70/80/90 fat binary                                          |
| Benchmarks | Google Benchmark 1.9.1, `benchmark/benchmark_kernels.cu`                                     |
| Runs       | one GPU at a time with `CUDA_VISIBLE_DEVICES=0`; each new case synchronises per iteration    |
| Sampling   | median of 3 repetitions; two alternating baseline/current rounds; conservative ratio pairing |

Host CPU was busy with concurrent builds during parts of the measurements;
the GPU used for each comparison was otherwise idle, and the alternating
rounds moved both binaries. Small cases include the per-iteration sync cost.

## Results

### SpMV

`BM_SparseSpmv` is the `nova::sparse::spmv` wrapper (cuSPARSE generic SpMV),
not the custom `cuda::algo::spmv` kernel.

| Benchmark              | Baseline us | Current us | Speedup |
| ---------------------- | ----------: | ---------: | ------: |
| `BM_SparseSpmv/262144` |        60.1 |       53.5 |   1.1x  |
| `BM_SparseSpmv/1048576`|       425.0 |      132.6 |   3.2x  |
| `BM_SparseSpmv/4194304`|       838.3 |      461.7 |   1.8x  |

The baseline allocated a fresh cuSPARSE workspace with `cuda::memory::Buffer`
(`cudaMalloc`/`cudaFree`) and called `cudaDeviceSynchronize()` on every call,
including the async entry points. The current code keeps a stream-ordered
per-(device, stream) workspace allocated with `cudaMallocAsync`, binds the
requested stream even when it is `nullptr`, and makes only the synchronous
entry points wait — on the operation's stream, not the whole device. The
baseline's `cudaMalloc`/`cudaFree` pair was measured at times stalling for
about 140 us; the 1M case measured between 3.2x and 5.3x across repeated
alternating rounds, which is the allocator-dependent spread this report keeps
instead of a single peak number. The 4M case is 1.6x-1.8x.

The custom `cuda::algo::spmv` CSR/CSC kernels were left unchanged: the
8-nonzero-per-row random benchmark is L2 sector-bound (Nsight Compute:
CSR `L2 Cache Throughput` 96.6%, CSC `LTS throughput` 98.5%), and tried
improvements (row vectorisation, warp-per-row, multiple rows per thread) were
measured slower and reverted. Their benchmark rows stay at 1.0x.

### FP8 GEMM

`FP8GEMM::forward`, `FP8E5M2GEMM::forward` and `FP8GEMM::backward` now use a
shared-memory tiled kernel with a per-block 256-entry decode table (the FP8
encodings are software formats; the table keeps the library's exact special
values and scales), vectorised shared reads and one-tile prefetch. The old
kernel was one thread per output element, decoding both operands for every k.

| Benchmark                   | Baseline us | Current us | Speedup |
| --------------------------- | ----------: | ---------: | ------: |
| `BM_Fp8GemmForward/64`      |        50.7 |       12.7 |   4.0x  |
| `BM_Fp8GemmForward/128`     |        91.3 |       14.6 |   6.2x  |
| `BM_Fp8GemmForward/256`     |       203.5 |       21.6 |   9.4x  |
| `BM_Fp8GemmForward/512`     |      1016.2 |       54.7 |  18.6x  |
| `BM_Fp8GemmBackward/64`     |        96.9 |       18.9 |   5.1x  |
| `BM_Fp8GemmBackward/128`    |       183.5 |       23.2 |   7.9x  |
| `BM_Fp8GemmBackward/256`    |       411.2 |       37.7 |  10.9x  |
| `BM_Fp8GemmBackward/512`    |      2042.3 |      102.4 |  19.9x  |

This is a CUDA-core tiled implementation on A100; A100 has no native FP8
tensor cores. The header comment was corrected from "uses FP8 Tensor Cores /
requires H100" to what the code actually does. `Config` scale semantics and
the non-positive-dimension checks are unchanged; `backward` still launches
its two gradient products on the caller's stream.

### softmax

`softmax()` had one thread per output element and each thread walked the whole
row to recompute the denominator, so a 64x1024 input did about 64x1024x1024
work. It now shares the row-wise reduction kernel with `softmax_stable()`; the
old per-element kernel was deleted.

| Benchmark               | Baseline us | Current us | Speedup |
| ----------------------- | ----------: | ---------: | ------: |
| `BM_Softmax/64/256`     |        22.8 |       12.0 |   1.9x  |
| `BM_Softmax/64/1024`    |       106.6 |       13.2 |   8.1x  |
| `BM_Softmax/64/4096`    |      1086.6 |       18.1 |  59.9x  |

`BM_SoftmaxStable` is the unchanged reference implementation (1.0x); it and
`BM_Softmax` now produce the same result by construction.

### layer_norm

The legacy `layer_norm()` ran one thread per row with serial sums and
stride-of-hidden accesses, so 1024x4096 took 7.2 ms. It now runs one block
per row with the same warp/block reduction helper as the trainable path.
`layer_norm_inference()` uses the same kernel with the stats stores compiled
out, so it no longer allocates two scratch buffers per call.

| Benchmark                            | Baseline us | Current us | Speedup |
| ------------------------------------ | ----------: | ---------: | ------: |
| `BM_LayerNorm/1024/1024`             |      1803.2 |       17.3 |  104.0x |
| `BM_LayerNorm/1024/2048`             |      3594.7 |       20.8 |  172.8x |
| `BM_LayerNorm/1024/4096`             |      7222.4 |       33.9 |  213.3x |
| `BM_LayerNormInference/1024/1024`    |      1812.3 |       17.0 |  106.6x |
| `BM_LayerNormInference/1024/2048`    |      3602.9 |       20.1 |  179.2x |
| `BM_LayerNormInference/1024/4096`    |      7233.3 |       33.3 |  216.9x |

The mean/variance output buffers keep their documented required status for
`layer_norm`; gamma/beta still act only when both are non-null.

### SDPA

The forward kernel used 256 threads per query row and accumulated every key
into a shared output buffer with atomicAdd; backward accumulated `dK`/`dV`
with O(m^2 x head_dim) global atomics. Forward now assigns one warp per query
row and keeps q and the output accumulator in registers (R=1/2/4/8 slots for
head_dim <= 32/64/128/256), with online softmax and no shared memory or
atomics. Backward is two warp-per-row passes: pass A writes `dQ` and three
per-query-row stats, pass B writes `dK`/`dV`; the fast path needs no global
atomics and fully overwrites all three gradients. head_dim > 256 keeps the
original block-per-row fallback.

| Benchmark                    | Baseline us | Current us | Speedup |
| ---------------------------- | ----------: | ---------: | ------: |
| `BM_SdpaForward/128/8/64`    |       628.5 |       63.1 |  10.0x  |
| `BM_SdpaForward/256/8/64`    |      1736.3 |      119.3 |  14.6x  |
| `BM_SdpaForward/512/8/64`    |      6192.3 |      311.6 |  19.9x  |
| `BM_SdpaBackward/128/8/64`   |      1052.6 |      132.3 |   8.0x  |
| `BM_SdpaBackward/256/8/64`   |      3533.8 |      267.1 |  13.2x  |
| `BM_SdpaBackward/512/8/64`   |     13122.1 |      963.3 |  13.6x  |

The backward workspace is `3 * m * local_heads` floats, allocated and freed
stream-ordered from a private per-device memory pool (32 MiB release
threshold, registered with the singleton reset registry). The dimension-check
formula and error contract are unchanged (they still budget for the fallback
shared memory).

## Verification

- `CUDA_VISIBLE_DEVICES=0 NOVA_BUILD_DIR=/workspace/nova/build-release
  NOVA_RELEASE_DIR=/workspace/nova/build-release scripts/verify_engineering.sh`:
  property suite 424/424, property ctest 50/50, formal checks 374/374, speed
  gate passed (reduce 115.1x, odd-even sort 536.6x at 1024 and 1990.2x at
  16384 on that run), exit 0.
- `scripts/benchmark/ab_hot_paths_gate.sh <baseline> <current>`: all 11
  thresholded cases passed; the thresholds are conservative versions of the
  ratios above.
- Release full suite (`CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build-release
  -j1 --output-on-failure --timeout 400`): 2933/2933 passed, exit 0
  (1763.70 s).
- Release targeted run (`*Softmax*:*LayerNorm*:*FP8*:*Fp8*:*Spmv*:*SpMV*:*Sparse*:*Attention*:*Sdpa*:*Matmul*:*TensorParallel*`):
  354 passed, 23 skipped (multi-GPU tests on one visible device).
- Debug targeted run (NCCL off): 326 passed, 9 skipped; Debug property suite
  424/424.
- `compute-sanitizer --tool racecheck` and `--tool memcheck` on
  `AttentionKernelsTest.*`: 0 hazards / 0 errors; `--tool memcheck` on the
  FP8 GEMM tests: 0 errors.

## Limits and non-claims

- The machine is shared. The ratios use alternating runs and conservative
  pairing; the SpMV wrapper baseline in particular has an allocator-dependent
  spread (3.2x-5.3x at 1M).
- FP8 here is a CUDA-core tiled kernel, not tensor-core arithmetic and not a
  comparison against H100 FP8 numbers. `use_tensor_core` and `num_streams`
  remain unused options, as before.
- SDPA's fast path covers head_dim <= 256; the >256 fallback still uses
  atomics. The private pool intentionally retains up to 32 MiB per device,
  and graph capture of `cudaMallocFromPoolAsync` was not explicitly tested.
- `scan`, `FFT` and `matmul` were measured: scan is capped at
  `MAX_SCAN_SIZE = 1024` and is dominated by the launch+sync floor; FFT calls
  cuFFT and matmul calls cuBLAS, so there is no in-tree kernel to replace.
  `matmul_batch` was fixed to set and restore `options.stream` (no speed claim
  here). Graph BFS/PageRank were not part of this round.
- The custom `cuda::algo::spmv` CSR/CSC kernels are unchanged, as described
  above.

## Reproduce

Build the baseline from the benchmark commit and the current tree, then run
the gate:

```sh
git archive ad9c003 | tar -x -C /tmp/nova-baseline-ad9c003
cmake -S /tmp/nova-baseline-ad9c003 -B /tmp/nova-baseline-ad9c003/build-release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DNOVA_ENABLE_NCCL=ON -DNOVA_ENABLE_MPI=OFF
cmake --build /tmp/nova-baseline-ad9c003/build-release --target nova_benchmarks --parallel
cmake --build build-release --target nova_benchmarks --parallel
CUDA_VISIBLE_DEVICES=0 scripts/benchmark/ab_hot_paths_gate.sh \
    /tmp/nova-baseline-ad9c003/build-release/bin/nova_benchmarks \
    build-release/bin/nova_benchmarks
```

Or run one case directly:

```sh
CUDA_VISIBLE_DEVICES=0 ./build-release/bin/nova_benchmarks \
    --benchmark_filter='BM_SdpaForward/512/8/64$' \
    --benchmark_min_time=0.1s --benchmark_repetitions=3 \
    --benchmark_report_aggregates_only=true
```
