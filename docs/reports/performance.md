# Performance: the allocation was the reduction

This note records two measured results of the performance goal. A 1M-element reduction
went from a per-call allocation to a reused workspace: 11.5x in steady state, and
285x-827x when the driver's allocator was on its slow path. The stable >=100x result is
the sort path: 334x-543x, because it removes an algorithmic launch count rather than a
driver-dependent allocation. Every number here is paired with the command that produced
it and the commit it was measured on, including the re-measurement that changed the
reduce ratio.

A follow-up round covered the other in-tree hot paths (SpMV, FP8 GEMM, softmax,
layer_norm and SDPA); its measurements and limits are in
[hot_paths.md](hot_paths.md).

## Environment

| Item       | Value                                                    |
| ---------- | -------------------------------------------------------- |
| GPU        | 8 x NVIDIA A100-SXM4-80GB, driver 595.45.04              |
| CUDA       | 12.9 (V12.9.86)                                          |
| CPU        | 128 logical cores, 2.0 TiB RAM                           |
| Build      | Release: `-O3 -DNDEBUG`, sm_60/70/80/90 fat binary       |
| Benchmarks | Google Benchmark 1.9.1, `benchmark/benchmark_kernels.cu` |

Measurements ran on one GPU at a time with `CUDA_VISIBLE_DEVICES` set, while the
correctness suite was not running on that device. The two binaries compared below were
built from the same tree with the same flags; only `src/cuda/algo/reduce.cu` and
`src/cuda/device/reduce_kernels.cu` differ.

## Metric and baseline

Metric: one end-to-end `cuda::algo::reduce_sum` call over 1,048,576 floats, including the
partial-result allocation, the kernel, the device-to-host copy and the host aggregation.
This is what a caller of the public API observes.

Baseline commit: `03780bd^` (the parent of the reduction change). The baseline binary was
saved before rebuilding and run alternately with the new binary, so both saw the same
machine conditions.

## Result

`BM_AlgoReduceSum/1048576`, Release, median of three repetitions per round:

| Round | Baseline   | After the change | Ratio |
| ----- | ---------- | ---------------- | ----- |
| 1     | 8,355 us   | 29.3 us          | 285x  |
| 2     | 24,723 us  | 29.9 us          | 827x  |

The baseline is bimodal because it pays one `cudaMalloc`/`cudaFree` pair per call, and
that pair measured 25-100 ms in this environment while the kernel itself is about 10 us.
Both rounds are above the 100x target *under that allocator behaviour*, and both are
reproducible with the commands below. The qualifier matters; the next section measures
the same comparison again after the driver's allocation path returned to normal.

### Re-measurement: the ratio was partly environmental

Several hours later, with the machine idle and the test suite finished, the same two
binaries were run again, three alternating rounds, median of five:

| Round | Baseline | After   | Ratio |
| ----- | -------- | ------- | ----- |
| 1     | 331 us   | 28.7 us | 11.5x |
| 2     | 333 us   | 28.7 us | 11.6x |
| 3     | 340 us   | 29.2 us | 11.6x |

The baseline is now stable at 331-340 us, not 8-25 ms. The earlier numbers were real at
the time: `cudaMalloc`/`cudaFree` of the 8 KiB partial buffer was taking 25-100 ms while
other tenants and a 2,865-test suite were loading the driver, and that slow path was the
dominant cost. What is stable is the *structural* result: the per-call allocation and
the explicit device-wide synchronisation are gone, so the reduction no longer pays a
driver-dependent cost at all, and the steady-state call is 28.7-29.2 us instead of
331-340 us. The stable 100x evidence is the sort result below, which is algorithmic
(23,887 us and 390,728 us of synchronised launches reduced to 48 us and 186-223 us) and
does not depend on an allocator's slow path.

The same binary pair on 16M elements:

| Round | Baseline   | After the change | Ratio  |
| ----- | ---------- | ---------------- | ------ |
| 1     | 467 us     | 71.3 us          | 6.6x   |
| 2     | 24,794 us  | 72.8 us          | 341x   |

16M elements is where the old grid also scaled the partial buffer with the input (32,768
blocks, 128 KiB allocation). After the change the grid is capped at 1024 blocks, so the
allocation went away and 64 MiB of input moves in 71-73 us, about 930 GB/s.

The demo binary (`bin/nova`) shows the same effect without Google Benchmark. Three runs
each, same GPU, reduction of 1M `int`:

| Operation            | Baseline runs (ms)     | After the change (ms) |
| -------------------- | ---------------------- | --------------------- |
| Reduce Sum (first)   | 11.225 / 8.022 / 7.703 | 5.829 / 5.784 / 6.394 |
| Reduce Sum Optimized | 1.806 / 1.220 / 0.575  | 0.054 / 0.053 / 0.059 |
| Reduce Max           | 2.625 / 2.644 / 0.343  | 0.031 / 0.031 / 0.032 |
| Reduce Min           | 3.737 / 1.256 / 0.347  | 0.039 / 0.030 / 0.031 |
| Reduce Sum (Buffer)  | 10.238 / 1.354 / 0.360 | 0.088 / 0.092 / 0.084 |

The first reduction still pays context setup and the one-time workspace allocation; later
calls reuse the workspace. That is the intended cost model: one allocation per thread,
not one per call.

## Second result: the sort needed one launch, not O(n)

`cuda::parallel::oddEvenSort` ran two synchronised kernels per phase, for `size` phases.
That is correct and quadratic in launches: 23.9 ms for 1024 elements and 390.7 ms for
16384. `bitonicSort` already exists as the production network, and for a padded array
that fits in one block the whole network runs inside one kernel with `__syncthreads()`
between stages instead of a device-wide launch per stage. `oddEvenSort` now routes
through it; the public contract (a sorted output) is unchanged, the comparison network
is an implementation detail documented in the header.

The same A/B method, same machine, alternating rounds, median of three. This table is the
state after the one-block change only; the next section removes the remaining per-stage
launches for larger inputs.

| Benchmark               | Baseline    | After       | Ratio |
| ----------------------- | ----------- | ----------- | ----- |
| `BM_SortOddEven/1024`   | 23,887 us   | 48.2 us     | 496x  |
| `BM_SortOddEven/16384`  | 390,728 us  | 1,169 us    | 334x  |
| `BM_SortBitonic/1024`   | 664 us      | 43.8 us     | 15x   |
| `BM_SortBitonic/16384`  | 1,260 us    | 1,169 us    | 1.08x |

The 16384 bitonic case is unchanged in algorithm at this point: 16384 elements pad to
16384 and do not fit one 1024-thread block, so that path still launches one kernel per
stage. It is listed so the table does not imply a speedup it did not get.

The one-block path also exposed a correctness defect that the old launch hid: the padding
value for floating-point types was `T{}` (zero), which sorts before an all-positive input
and was then copied into the result. `bitonicSort<float>` over 1000 values in [1, 37]
returned 888 wrong entries before the fix; the padding is now `+infinity` for floating
point and the maximum value for integers. A property test
(`PROP-BITONIC-FLOAT-PADDING`) covers both sides of the 1024-element path boundary and was
verified to fail when the old padding is restored.

## Third result: a cooperative grid barrier for the larger networks

Above 1024 elements the network still needed one synchronised launch per (k, j) stage:
253 launches for 16384 elements and 630 for 65536. The stages are ordered, so they cannot
be batched, but they do not need separate kernels: one cooperative kernel can keep every
block resident and use `cooperative_groups::this_grid().sync()` between stages.

`src/parallel/sort_cooperative.cu` holds that kernel. It is a separate translation unit
on purpose: `<cooperative_groups.h>` pulls in libcu++, and including it in `sort.cu`
would put `cuda::std` in front of the Nova headers (docs/include-order.md). The host side
checks resident capacity with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` before the
launch and falls back to the staged path when the input is too large for every block to
be resident at once.

Pre-cooperative vs cooperative, same binaries and machine, two alternating rounds:

| Benchmark              | Staged path    | Cooperative | Ratio |
| ---------------------- | -------------- | ----------- | ----- |
| `BM_SortBitonic/16384` | 1,255-1,268 us | 186-187 us  | 6.8x  |
| `BM_SortBitonic/65536` | 1,648-1,660 us | 272-273 us  | 6.1x  |
| `BM_SortOddEven/16384` | 1,256-1,259 us | 212-223 us  | 5.8x  |
| `BM_SortOddEven/65536` | 1,649-1,671 us | 273-276 us  | 6.0x  |

Against the original implementation, in the same A/B run:

| Benchmark              | Original               | Current (single-block + cooperative) | Ratio   |
| ---------------------- | ---------------------- | ------------------------------------ | ------- |
| `BM_SortOddEven/1024`  | 23,991-24,191 us       | 48.3-48.6 us                         | ~497x   |
| `BM_SortOddEven/16384` | 391,250-395,527 us     | 211-223 us                           | ~1,800x |
| `BM_SortOddEven/65536` | 1,589,891-1,601,457 us | 273 us                               | ~5,800x |
| `BM_SortBitonic/1024`  | 663-672 us             | 43.5-43.7 us                         | ~15x    |
| `BM_SortBitonic/16384` | 1,264-1,274 us         | 186 us                               | ~6.8x   |
| `BM_SortBitonic/65536` | 1,661-1,667 us         | 273 us                               | ~6.1x   |

The cooperative path is used for 2048 to roughly 220,000 elements on an A100 (the resident
block count times 256 threads); larger inputs take the staged path, which is still six
times faster than the original because the O(n) odd-even phases are gone.

## Reproduce

Build the measurement binary:

```sh
cmake -S . -B build-release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DNOVA_ENABLE_NCCL=OFF \
    -DNOVA_ENABLE_MPI=OFF
cmake --build build-release --target nova nova_benchmarks --parallel
```

Run one round on an otherwise idle GPU:

```sh
CUDA_VISIBLE_DEVICES=2 ./build-release/bin/nova_benchmarks \
    --benchmark_filter='BM_AlgoReduceSum/1048576$' \
    --benchmark_min_time=0.2s \
    --benchmark_repetitions=3 \
    --benchmark_report_aggregates_only=true
```

To reproduce the A/B comparison, build the parent commit in a separate worktree and run
the same command against each binary alternately:

```sh
git worktree add /tmp/nova-baseline 03780bd^
cmake -S /tmp/nova-baseline -B /tmp/nova-baseline/build-release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
cmake --build /tmp/nova-baseline/build-release --target nova_benchmarks --parallel

for round in 1 2 3; do
    CUDA_VISIBLE_DEVICES=2 /tmp/nova-baseline/build-release/bin/nova_benchmarks \
        --benchmark_filter='BM_AlgoReduceSum/1048576$' --benchmark_min_time=0.2s \
        --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
    CUDA_VISIBLE_DEVICES=2 ./build-release/bin/nova_benchmarks \
        --benchmark_filter='BM_AlgoReduceSum/1048576$' --benchmark_min_time=0.2s \
        --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
done
```

The same comparison is packaged as a gate that fails when a claim is absent. It applies
a lower threshold to the allocation-dependent reduce and a 100x threshold to the two
sort benchmarks:

```sh
CUDA_VISIBLE_DEVICES=2 scripts/benchmark/ab_speedup_gate.sh \
    /tmp/nova-baseline/build-release/bin/nova_benchmarks \
    ./build-release/bin/nova_benchmarks 100
```

Last run on this machine, against the original baseline binary and with the cooperative
sort in place, through `scripts/verify_engineering.sh` on GPU 2: reduce 11.8x (PASS at 10x),
odd-even 1024 543.0x, odd-even 16384 2079.5x (both PASS at 100x). Earlier pinned
runs measured 11.5x/524.9x/2069.7x and 15.2x/542.5x/2094.5x; a later full gate
run on GPU 4/5 measured 55.9x/528.8x/2013.5x, and the final run after the property
work measured 11.3x/512.9x/2009.5x; all still PASS. In the 55.9x run the
reduce baseline was 1502 us versus 422 us in the pinned runs, so the ratio spread
is baseline-side shared-machine variance, not a code change. The report keeps the
range rather than one run. The run used `CUDA_VISIBLE_DEVICES=4` while other tenants held
72-79 GB on GPUs 0-3; an unpinned run can make the reduce case look like 1x because
both binaries pay the contended allocator, so pin a free GPU before judging it.

## What did not change

- The kernel still uses the same two-elements-per-thread block reduction and the same
  host-side aggregation of block results. The change is what the kernel walks over
  (grid-stride instead of one fixed pass) and where the partial buffer comes from.
- Accuracy is unchanged in kind: both versions sum block results on the host in the same
  order, but the grid cap changes which elements share a block, so floating-point
  results may differ in the last bits. All 11 `ReduceTest` cases and a standalone
  cross-check over 16 sizes and 4 types pass.
- The per-thread workspace is not freed at thread exit, by design: a CUDA call after the
  context is gone is a known crash path in this tree. The retained memory is bounded by
  1024 * sizeof(T) per calling thread.

## Remaining performance targets

The same "one allocation or one synchronisation per call" pattern appears elsewhere and
is the next thing to measure, not to assume:

- `bitonicSort` now uses the cooperative kernel up to about 220,000 elements. Above that
  it falls back to one launch per stage; a multi-launch grid barrier or a different
  algorithm would be needed to improve that tail, and it has not been measured as a
  bottleneck for this project's sizes.
- Several neural/quantise entry points allocate a device buffer per call through
  `Buffer`. Those need their own before/after measurement before being changed.
