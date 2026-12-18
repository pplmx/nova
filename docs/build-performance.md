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
| `release` | Release    | Optimized release build, unity off        |
| `ci`      | Release    | NCCL/MPI off, unity off                   |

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

Unity builds are currently unsupported: several translation units define
identical anonymous-namespace helpers, so merging them breaks the build. Keep
`CMAKE_UNITY_BUILD=OFF`. `NOVA_ENABLE_UNITY_BUILD` (default `OFF`) only tunes
`UNITY_BUILD_BATCH_SIZE` when `CMAKE_UNITY_BUILD=ON`. Keep Nova headers before
libcu++/Thrust includes; an early `<cuda/std/...>` include creates `cuda::std`
and can shadow unqualified `std::` inside `namespace cuda`; see
[include-order.md](include-order.md).

## Ninja and Parallelism

```sh
cmake -G Ninja -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
```

Use `ccache`/`sccache` for repeated builds, and limit `ctest -j` to avoid exhausting
GPU memory.

## Troubleshooting

- **No cache found**: install `sccache` or `ccache`, or set `NOVA_USE_CCACHE=OFF`.
- **Unity build errors**: rebuild with `-DCMAKE_UNITY_BUILD=OFF` and
  `-DNOVA_ENABLE_UNITY_BUILD=OFF`; unity builds are not currently supported.
- **Slow CUDA builds**: keep `sccache` enabled; avoid changing `NOVA_ENABLE_NCCL`
  between runs unless needed.
