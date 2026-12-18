# Fuzz Testing

libFuzzer targets and seed corpora live in this directory.

```sh
cmake -B build -DNOVA_BUILD_FUZZ_TESTS=ON
cmake --build build
```

Targets (when `NOVA_BUILD_FUZZ_TESTS=ON`):

- `memory_pool_fuzz`: exercises `MemoryPool` allocation, release, defragmentation, and metrics.
- `algorithm_fuzz`: exercises reduce, scan, and `radix_sort_keys` with result checks (input capped at 1024).
- `matmul_fuzz`: self-contained reference matmul only; it does not call Nova APIs.
- `crashes/` is gitignored for local crash artifacts.

CI does not run the fuzzers; it only checks that committed corpus seeds are not
deleted by a pull request.
