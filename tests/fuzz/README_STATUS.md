# Source files not built by CMake

A scan for `.cpp`/`.cu` files under `src/` and `tests/` that no `CMakeLists.txt` mentions
found nine. A source file that is never compiled cannot rot visibly: nothing fails when its
APIs change. This round checked each one and fixed what was broken. Two of the files were
later removed outright; see "Dead" below.

## Fixed

| File                              | Was                                                                                            | Now                                                                                |
| --------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `tests/fuzz/algorithm_fuzz.cpp`   | `cuda/algo/reduce.hpp`, `cuda/algo/scan.hpp`, `cuda/algo/sort.hpp` — none of those paths exist | corrected to `cuda/algo/reduce.h`, `cuda/algo/scan.h`, `cuda/algo/parallel_sort.h` |
| `tests/fuzz/memory_pool_fuzz.cpp` | `cuda/memory/memory_pool.hpp` — the header is `.h`                                             | corrected                                                                          |

Both now compile.

## Fuzz targets: build state

All three build and run under `-DNOVA_BUILD_FUZZ_TESTS=ON` with a Clang toolchain, driven
by libFuzzer. That was not true before round 5: the option silently skipped the targets on
any compiler without Clang, the runtime check searched for a file name no distribution
ships, and the targets never linked the sanitizer runtime. The details are in the commit
that fixed them.

"Builds and runs" is not the same as "tests the library". See below for what each one
actually does.

The three property tests are registered now: each has its own `main` and is built as its own
executable with its own ctest entry (`property_algorithmic`, `property_mathematical`,
`property_numerical`).

## Fuzz targets: what each one tests

Two of the three are worth a driver.

| File                              | State                                                                                                                                                         |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/fuzz/algorithm_fuzz.cpp`   | Calls the library (`cuda::algo::reduce_sum`, scan, sort) and checks each result.                                                                              |
| `tests/fuzz/matmul_fuzz.cpp`      | Calls nothing from nova — it multiplies with its own triple loop and checks that loop's output. Fuzzing it fuzzes this file.                                  |
| `tests/fuzz/memory_pool_fuzz.cpp` | Calls `MemoryPool` (`allocate` / `deallocate` / `defragment` / `get_metrics`) over a fuzzed sequence of operations, and checks its invariants after each one. |

`matmul_fuzz.cpp` carries a note at the top saying the same thing.

`algorithm_fuzz.cpp` caps its input at 1024 elements, which is exactly `MAX_SCAN_SIZE`:
raising it would only make the scan branch reject, and bitonicSort's own 1024-element limit
was raised in round 5 by changing its launch shape. The cap is a property of the harness, not
of the three operations (reduce and bitonic sort both accept more).

## Dead

Two files were dead and are now deleted:

| File                                      | Why                                                                   |
| ----------------------------------------- | --------------------------------------------------------------------- |
| `tests/test_my_lib.cpp`                   | includes `my_lib.h`, which is not in the tree; a gtest tutorial       |
| `tests/benchmark/inference_benchmark.cpp` | no CMake target ever built it; it compiled by hand but nothing ran it |

`tests/benchmark/inference_benchmark.cpp` had been repaired in an earlier round so that a
manual build worked. Repairing it did not give it a target, which was the actual defect:
an unbuilt file cannot fail. Both removals are listed in `docs/reports/dead_code.md`.

`tests/test_matrix.cpp` used to be listed here; two of its four cases called
`addMatricesOnGPU`, removed from the tree. It has since been deleted, so it is no longer
a state to record. The old sentence here said "all four files carry a note at the top",
counting this table's two entries together with two of the fixed sources; that count
stopped matching the tree some time ago.

Of the sources listed under "Fixed" above, the fuzz targets and the three property tests
are registered in CMake (`tests/CMakeFuzz.txt` and `tests/CMakeProperty.txt`). The
additional `property-${prop_test}-tests` loop that used to duplicate the three suites was
removed; the generic properties now have one target and one ctest entry each.
