# Profiling Guide

## Benchmarks

Benchmarks are built with the default test/benchmark option.

```sh
cmake -G Ninja -B build
cmake --build build

./build/bin/nova_benchmarks
./build/bin/nova_benchmarks --benchmark_filter='BM_.*Memory.*'
./build/bin/nova_benchmarks --benchmark_format=csv > results.csv
```

The Python harness writes timestamped JSON results into `--output-dir`:

```sh
python scripts/benchmark/run_benchmarks.py --build-dir build --output-dir results
python scripts/benchmark/generate_dashboard.py --results results --output reports
```

`--gpu N` sets `CUDA_VISIBLE_DEVICES` for the benchmark child process.

## NVTX and External Profilers

CMake defines `NOVA_NVTX_ENABLED=1` for `nova_benchmarks` when `nvtx3/nvtx3.hpp`
is found; otherwise benchmarks build without NVTX annotations.

```sh
ncu --set full ./build/bin/nova_benchmarks --benchmark_filter='.*Reduce.*'
```

## Performance Metrics

Measure throughput as bytes/operations over elapsed device time and compare against
the device roofline and bandwidth peaks from `cuda::performance`. Use CUDA events or
the `Profiler` API for kernel timing, and keep streams and allocator reuse in mind
when comparing runs.

## Checklist

- Pin `CUDA_VISIBLE_DEVICES` and verify the GPU is idle before measuring.
- Warm up kernels and repeat measurements; compare against a recorded baseline.
- Check coalescing, block size, occupancy, and memory bandwidth utilization.
- Use `ncu` or the `Profiler` for kernel-level bottlenecks.

## Next Steps

- [Architecture](../ARCHITECTURE.md)
- [Performance Tooling](../PERFORMANCE_TOOLING.md)
