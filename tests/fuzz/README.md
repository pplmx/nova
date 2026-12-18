# Fuzz Testing

libFuzzer targets and seed corpora live in this directory. Building them requires
a Clang toolchain (with a matching CUDA host compiler); configure fails loudly
without Clang because libFuzzer is compile-time instrumentation.

```sh
cmake -G Ninja -B build -DNOVA_BUILD_FUZZ_TESTS=ON \
    -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang++
cmake --build build --target fuzz_all
```

Run one target with `cmake --build build --target fuzz_memory_pool` (or
`fuzz_algorithms`, `fuzz_matmul`); each runs for 60 seconds over its corpus.
The executables are `build/bin/memory_pool_fuzz`, `build/bin/algorithm_fuzz`, and
`build/bin/matmul_fuzz`.

Targets (when `NOVA_BUILD_FUZZ_TESTS=ON`):

- `memory_pool_fuzz`: exercises `MemoryPool` allocation, release, defragmentation, and metrics.
- `algorithm_fuzz`: exercises reduce, scan, and `radix_sort_keys` with result checks (input capped at 1024).
- `matmul_fuzz`: self-contained reference matmul only; it does not call Nova APIs.
- `crashes/` is gitignored for local crash artifacts.

CI does not run the fuzzers; it only checks that committed corpus seeds are not
deleted by a pull request.
