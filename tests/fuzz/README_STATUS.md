# Fuzz targets: build state and scope

All three targets build under `-DNOVA_BUILD_FUZZ_TESTS=ON` with a Clang toolchain,
driven by libFuzzer, and are registered in `tests/CMakeFuzz.txt`.

| File                              | What it exercises                                                                                                                                         |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/fuzz/algorithm_fuzz.cpp`   | Calls the library (`cuda::algo::reduce_sum`, scan, `radix_sort_keys`) and validates each result. Input is capped at 1024 elements (`MAX_SCAN_SIZE`).      |
| `tests/fuzz/matmul_fuzz.cpp`      | Self-contained triple-loop matmul; it does not call a Nova API, so it is not a useful driver for the library.                                             |
| `tests/fuzz/memory_pool_fuzz.cpp` | Calls `MemoryPool` (`allocate` / `deallocate` / `defragment` / `get_metrics`) over fuzzed operation sequences and checks accounting and reuse after each. |

`matmul_fuzz.cpp` carries a note at the top explaining that scope. The property
tests (`algorithmic_tests.cpp`, `mathematical_tests.cpp`, `numerical_tests.cpp`)
are registered separately in `tests/CMakeProperty.txt`.
