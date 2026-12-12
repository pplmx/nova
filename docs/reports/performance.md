# Performance: the allocation was the reduction

This note records the first measured result of the performance goal: a 1M-element
reduction became 285x-827x faster. Every number here is paired with the command that
produced it and the commit it was measured on.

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
Both rounds are above the 100x target, and both are reproducible with the commands below.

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

- `cuda::parallel::oddEvenSort` launches one kernel and one synchronisation per phase,
  so its cost is linear in the element count: 25 ms for 1024 elements, 402 ms for 16384
  on the same machine. This is the largest measured pathology left.
- `bitonicSort` launches one synchronised kernel per comparison stage (about 100 for
  16384 elements): 2.15 ms.
- Several neural/quantise entry points allocate a device buffer per call through
  `Buffer`. Those need their own before/after measurement before being changed.
