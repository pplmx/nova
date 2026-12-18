# Nova Coverage Infrastructure

This directory contains scripts and configuration for generating code coverage reports.

## Quick Start

```bash
# Build with coverage
cmake -B build-coverage -DNOVA_COVERAGE=ON
cmake --build build-coverage

# Run tests
ctest --test-dir build-coverage

# Generate coverage report
./scripts/coverage/generate_coverage.sh build-coverage
# Output: build-coverage/coverage/index.html/index.html
```

## Scripts

| Script                 | Purpose                       |
| ---------------------- | ----------------------------- |
| `generate_coverage.sh` | Generate full coverage report |
| `coverage_gaps.sh`     | Show untested functions       |
| `coverage_summary.sh`  | Per-module breakdown          |

## CMake Options

| Option              | Description                             |
| ------------------- | --------------------------------------- |
| `NOVA_COVERAGE`     | Enable coverage instrumentation         |
| `NOVA_COVERAGE_MIN` | Minimum required coverage (default: 80) |

## Coverage Report Structure

```text
build/coverage/
├── index.html/         # Main HTML report (index.html/index.html)
├── lcov/               # Raw lcov data files
│   ├── app.info
│   └── total.info
├── module/             # Per-module reports
│   ├── memory.info
│   ├── algo.info
│   └── neural.info
└── gaps/               # Coverage gaps
    └── untested_functions.txt
```

## Dependencies

- lcov (Linux: `apt install lcov`)
- genhtml (part of lcov)
- Clang or GCC with coverage support

## Threshold

`generate_coverage.sh` and `coverage_summary.sh` exit non-zero when line coverage is
missing or below the minimum. The minimum comes from an exported `NOVA_COVERAGE_MIN`,
then `NOVA_COVERAGE_MIN` in the build's CMakeCache.txt, then a default of 80.

```bash
cmake -B build-coverage -DNOVA_COVERAGE=ON -DNOVA_COVERAGE_MIN=90
# ... build and run tests ...
./scripts/coverage/generate_coverage.sh build-coverage
bash ./scripts/coverage/coverage_summary.sh build-coverage   # fails below 90%
```

## CI

Coverage does not run in CI: it needs a GPU to execute the suite, and the project
has no self-hosted runner. See [docs/ci.md](../../docs/ci.md) for the local
command sequence.
