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
cmake -B build -DSEED=12345
cmake --build build --target run_property_tests
```

Each test accepts an optional seed argument, generates a time-based seed when it is
omitted, and prints the seed so a failing case can be reproduced. `run_property_tests`
uses the `SEED` cache variable (default `12345`); `property_all` runs the three
standalone suites.

`property_fixes` validates manifest-to-registry consistency: every non-empty
`executable_test` in `fix_manifest.tsv` must name a registered property.
`scripts/property_state.py build-dir` reports current counts and detects a stale
property binary. Properties found by formal models or audits whose fixed commit is not
a git commit (or that share a fix commit with another property) are registered in
`property_fixes` without their own manifest row because the manifest maps one
property per fix commit; `NOVA_PROPERTY_REQUIRE_FULL=1` reports unmapped
product-behaviour rows.
