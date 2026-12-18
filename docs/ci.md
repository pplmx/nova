# Continuous Integration

## Workflows

- `ci.yml` configures and builds on Ubuntu 26.04 (Ninja/g++) and Windows 2022
  (Visual Studio 17 2022 + MSBuild) with CUDA 13.3, CMake 4+, and
  `NOVA_WARNINGS_AS_ERRORS=ON`.
- `testing-quality.yml` runs the documentation and quality gates:
    - `make fmt-check` (clang-format 18)
    - tutorial example compilation
    - README fact and include checks
    - header self-containment checks
    - doc example, link, member, and CMake-name checks
    - CMake option read checks
    - fuzz corpus baseline check
- `benchmark.yml` validates the benchmark harness files, Python syntax, and CMake
  target wiring on a CPU-only runner; it does not run GPU benchmarks.
- `docker.yml` builds the container image; `release.yml` handles tagged releases.

## What Does Not Run in CI

CI does not run the full GPU test suite. Run focused tests locally and run the
full suite only when needed.

## Local Checks

```sh
cmake -G Ninja -B build-ninja -DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
cmake --build build-ninja --parallel

make fmt-check
python3 scripts/check_headers_self_contained.py
python3 scripts/check_doc_examples.py --strict
python3 scripts/check_doc_links.py
python3 scripts/check_doc_members.py
python3 scripts/check_doc_cmake.py
python3 scripts/check_cmake_options.py
python3 scripts/check_tutorial_snippets.py --include /usr/local/cuda/include
python3 scripts/check_readme_includes.py
python3 scripts/check_readme_facts.py build-ninja

ctest --test-dir build-ninja -j16 --output-on-failure
```

## Sanitizers and Coverage

```sh
make sanitize          # ASan + UBSan, NCCL off
make tsan              # ThreadSanitizer, NCCL off
cmake -G Ninja -B build-coverage -DNOVA_COVERAGE=ON
bash scripts/coverage/generate_coverage.sh build-coverage
bash scripts/coverage/coverage_summary.sh build-coverage
```

Sanitizer builds run tests with the options in `Makefile`; both pass the sanitizer
through `-Xcompiler` to CUDA host code, while device kernels are not instrumented.
TSan uses `-j2` to keep device-reset tests isolated. Coverage uses the
gcov-compatible pipeline; both `generate_coverage.sh` and `coverage_summary.sh`
enforce `NOVA_COVERAGE_MIN` and fail when no line coverage data was captured.

## Compiler Warnings

`NOVA_ENABLE_WARNINGS=ON` enables `-Wall -Wextra` for host and CUDA host code, and
`NOVA_WARNINGS_AS_ERRORS=ON` makes remaining warnings fatal. The only deliberate
suppression is unused parameters in non-NCCL and non-MPI stubs. Device-side NVCC
diagnostics are fixed at the source.

## Release and Windows Notes

- Keep `CHANGELOG.md` updated by hand under `Unreleased`; release automation does not
  rewrite it.
- Windows builds use `microsoft/setup-msbuild@v3` with the Visual Studio 17 2022
  generator and configure with `NOVA_BUILD_TESTS_AND_BENCHMARKS=OFF`.
- GPU-dependent tests are registered but skip when no CUDA device is available.
