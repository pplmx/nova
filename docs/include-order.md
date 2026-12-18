# Include Order: Nova Headers Before libcu++ / Thrust

Include Nova headers before `<cuda/std/...>` or Thrust headers in the same translation
unit.

## Why

Nova declares types in `namespace cuda::...` and uses unqualified `std::`. libcu++
defines `cuda::std`; if it is included first, unqualified `std::` inside `cuda::`
resolves to `cuda::std`, which causes lookup errors.

```cpp-expected-failure
#include <cuda/std/cstdint>
#include <cuda/nccl/nccl_context.h>
```

## Workaround

```cpp
#include <cuda/memory/buffer.h>
#include <cuda/nccl/nccl_context.h>

#include <thrust/device_vector.h>
#include <cuda/std/cstdint>
```

Alternatively, qualify Nova's standard-library uses as `::std::`; this requires a
mechanical header sweep if changed project-wide.

## Unity Builds

Unity builds merge translation units and can expose the same shadowing. Keep the
include order above or disable unity builds with `-DCMAKE_UNITY_BUILD=OFF` (and
`-DNOVA_ENABLE_UNITY_BUILD=OFF`); unity builds are currently unsupported. See
[build-performance.md](build-performance.md).
