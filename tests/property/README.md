# Property-Based Testing

Property tests verify mathematical invariants, algorithmic correctness, numerical
stability, and regression properties from `fix_manifest.tsv`.

| Executable              | Purpose                                      |
| ----------------------- | -------------------------------------------- |
| `property_mathematical` | Mathematical invariants and identities       |
| `property_algorithmic`  | Sort, reduce, scan, and algorithm contracts  |
| `property_numerical`    | Precision and numerical edge cases           |
| `property_fixes`        | Regression checks mapped from the manifest   |

Build with CMake and run through ctest or directly:

```sh
ctest --test-dir build -R property --output-on-failure
./build/bin/property_mathematical 12345
NOVA_PROPERTY_FILTER=PROP-NAME ./build/bin/property_fixes
```

Each test accepts a seed argument (or generates one on failure) and prints the seed so
a failing case can be reproduced. `property_fixes` validates manifest-to-registry
consistency; `scripts/property_state.py build-dir` reports current counts and detects
a stale property binary.
