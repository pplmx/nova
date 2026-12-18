# IDE Setup

## VS Code

Install **clangd**, **CMake Tools**, and **C/C++**. Configure with Ninja; CMake
creates a `compile_commands.json` symlink at the repository root on configure.

```sh
cmake -G Ninja -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel
```

## clangd (Other Editors)

Install clangd, use the repository's `.clangd/config.yaml`, and point clangd at
`compile_commands.json` at the repo root. The config parses CUDA files as CUDA and
filters nvcc-only flags.

## CLion

Open the repo as a CMake project, select Ninja, and add
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` in the CMake options.

## Troubleshooting

- Re-run CMake if `compile_commands.json` is missing.
- Ensure the CUDA include path in `.clangd/config.yaml` matches your CUDA toolkit.
