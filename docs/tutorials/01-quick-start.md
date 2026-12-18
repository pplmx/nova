# Quick Start Guide

A 5-minute guide to writing your first CUDA program with Nova.

## Prerequisites

- CUDA Toolkit 12.0+
- CMake 4.0+
- C++ compiler (GCC 11+ or Clang 15+)
- NVIDIA GPU with CUDA support

## Installation

```bash
# Clone the repository
git clone https://github.com/pplmx/nova.git
cd nova

# Configure with CMake
cmake -G Ninja -B build -DNOVA_ENABLE_NCCL=OFF

# Build
cmake --build build --parallel

# Run tests
ctest --test-dir build
```

## Your First Program

Create `hello_nova.cpp`:

```cpp
#include <cuda/error/cuda_error.hpp>
#include <cuda/memory/buffer.h>
#include <cuda/algo/reduce.h>
#include <stdio.h>
#include <vector>

int main() {
    const size_t size = 1024;

    // Build the data on the host; Buffer owns device memory only.
    std::vector<float> host_input(size, 1.0f);

    // Create a buffer on the GPU and upload. copy_from() takes the host pointer and a count.
    cuda::memory::Buffer<float> input(size);
    input.copy_from(host_input.data(), size);

    // reduce_sum() takes the device pointer and the element count and returns the scalar directly:
    // it synchronises internally, so no separate download is needed for the result.
    const float sum = cuda::algo::reduce_sum(input.data(), size);
    printf("Sum: %f\n", sum);

    return 0;
}
```

Build with:

```bash
g++ -std=c++23 -I include -I /usr/local/cuda/include \
    hello_nova.cpp -L build/lib -lcuda_impl -lcudart -o hello_nova
```

## Key Concepts

### Buffers

`cuda::memory::Buffer<T>` manages GPU memory:

```cpp
// Allocate device memory for `count` elements.
cuda::memory::Buffer<float> buffer(count);

// The device pointer, and the element count.
float* device = buffer.data();
size_t elements = buffer.size();

// Host <-> device transfers. There is no host-side copy inside Buffer: the pointer
// argument is a host pointer, and the count is in ELEMENTS, not bytes.
buffer.copy_from(host_ptr, count);   // host -> device
buffer.copy_to(host_ptr, count);     // device -> host

// fill() writes one value to every element; release() gives up ownership of the
// device pointer without freeing it.
buffer.fill(0.0f);
float* owned = buffer.release();

// Buffer is move-only: the copy constructor and copy assignment are deleted, and
// the destructor calls cudaFree.
cuda::memory::Buffer<float> moved = std::move(buffer);
```

That is the whole interface -- `data`, `size`, `copy_from`, `copy_to`, `fill`,
`resize`, `release`. This block used to show `host_data()`, `device_data()`,
`sync_to_device()` and `sync_to_host()`, none of which exist: `Buffer` owns
device memory only, so there is no host-side copy to sync from, and code copied
from that version did not compile.

### Error Handling

Use `NOVA_CHECK` for automatic error checking:

```cpp
NOVA_CHECK(cudaMalloc(&ptr, size));
NOVA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice));
```

### Algorithms

Available algorithms live under `include/cuda/algo/` and expose the `cuda::algo`
namespace:

- `cuda::algo::reduce_sum` / `reduce_max` -- `include/cuda/algo/reduce.h`
- `cuda::algo::exclusiveScan` / `inclusiveScan` / `exclusiveScanOptimized` --
  `include/cuda/algo/scan.h`
- `cuda::algo::bitonicSort` / `oddEvenSort` --
  `include/cuda/algo/parallel_sort.h`
- `cuda::algo::radix_sort_pair` / `select_top_k` / `binary_search` --
  `include/cuda/algo/sort_ops.h`
- `cuda::algo::computeHistogram` / `equalizeHistogram` --
  `include/cuda/algo/histogram.h`
- `cuda::algo::convolve2D` -- `include/cuda/algo/conv2d.h`

## Next Steps

- [Multi-GPU Tutorial](02-multi-gpu.md) - Scale to multiple GPUs
- [Checkpoint Tutorial](03-checkpoint.md) - Save and restore state
- [Architecture](../ARCHITECTURE.md) - Layer and module reference

## Troubleshooting

### "No CUDA-capable device is detected"

Ensure:

1. NVIDIA GPU is installed: `nvidia-smi`
2. CUDA drivers are installed: `nvcc --version`
3. You're running on the GPU machine (not via SSH without GPU passthrough)

### "undefined reference to `nova::*`"

Add the Nova library to your link command:

```bash
-L /path/to/nova/build/lib -lcuda_impl
```

### Build errors with CMake

Clean and rebuild:

```bash
rm -rf build
cmake -G Ninja -B build
cmake --build build
```
