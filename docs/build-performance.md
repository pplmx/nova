# Build Performance Guide

## Presets

`CMakePresets.json` provides `dev`, `release`, and `ci` presets:

```sh
cmake --preset dev
cmake --build --preset dev
ctest --preset dev
```

| Preset    | Build type | Notes                                     |
| --------- | ---------- | ----------------------------------------- |
| `dev`     | Debug      | NCCL/MPI off, ccache on, unity off        |
| `release` | Release    | Optimized release build                   |
| `ci`      | Release    | NCCL/MPI off, unity build on              |

Override cache variables with `-D<name>=<value>` as needed.

## Compiler Cache

`NOVA_USE_CCACHE=ON` (default) uses `sccache` when installed, otherwise `ccache`;
`sccache` caches `nvcc` compilation stages better. Disable with
`-DNOVA_USE_CCACHE=OFF`. Check `CMakeCache.txt` or configure output to confirm the
selected launcher.

## Linker

`NOVA_USE_MOLD=ON` and `NOVA_USE_LLD=ON` enable a faster linker when installed;
either can be disabled independently. The default linker is used when neither is
found.

## Unity Builds

`NOVA_ENABLE_UNITY_BUILD` sets `UNITY_BUILD_BATCH_SIZE` for large machines, but
unity builds require `CMAKE_UNITY_BUILD=ON` (set by the `ci` preset). Keep Nova
headers before libcu++/Thrust includes; see [include-order.md](include-order.md).

## Ninja and Parallelism

```sh
cmake -G Ninja -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
```

Use `ccache`/`sccache` for repeated builds, and limit `ctest -j` to avoid exhausting
GPU memory.

## Troubleshooting

- **No cache found**: install `sccache` or `ccache`, or set `NOVA_USE_CCACHE=OFF`.
- **Unity build errors**: rebuild with `-DCMAKE_UNITY_BUILD=OFF` to isolate the
  translation unit, and check include ordering.
- **Slow CUDA builds**: keep `sccache` enabled; avoid changing `NOVA_ENABLE_NCCL`
  between runs unless needed.
