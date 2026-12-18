# Multi-GPU Tutorial

## Setup

`cuda::mesh::DeviceMesh` describes the visible devices. Bind the calling thread to a
device with `cudaSetDevice` before CUDA calls.

```cpp
#include <cuda/device/error.h>
#include <cuda/mesh/device_mesh.h>
#include <stdio.h>

int main() {
    auto& mesh = cuda::mesh::DeviceMesh::instance();
    mesh.initialize();
    printf("Mesh has %d device(s)\n", mesh.device_count());
    for (const auto& peer : mesh.get_mesh_devices()) {
        printf("  device %d\n", peer.device_id);
    }
    CUDA_CHECK(cudaSetDevice(0));
    return 0;
}
```

## Collectives

`DistributedReduce::all_reduce(send, recv, count, op)` performs an in-place or
out-of-place collective. Every participating rank enters the call from its own thread
pinned with `cudaSetDevice`; a build with `-DNOVA_ENABLE_NCCL=ON` and an initialized
`NcclContext` is required for multi-GPU communicators.

```cpp
#include <cuda/distributed/reduce.h>
#include <cuda/distributed/matmul.h>

cuda::distributed::DistributedReduce::all_reduce(
    local_data.data(), local_data.data(), size, cuda::distributed::ReductionOp::Sum);

cuda::distributed::DistributedMatmulOptions opts;
cuda::distributed::DistributedMatmul::matmul(
    local_A, local_B, local_C, m, n, k, opts);
```

## Peer Access

`DeviceMesh::can_access_peer(src, dst)` queries capability; `PeerCopy` performs peer
copies and caches enabled pairs.

```cpp
#include <cuda/mesh/device_mesh.h>
#include <cuda/mesh/peer_copy.h>

auto& mesh = cuda::mesh::DeviceMesh::instance();
cuda::mesh::PeerCopy copier;
if (mesh.can_access_peer(src_device, dst_device) && copier.peer_access_available(src_device, dst_device)) {
    copier.enable_peer_access(src_device, dst_device);
    copier.copy(dst, src, bytes, dst_device, src_device);
}
```

## Troubleshooting

- Verify topology with `nvidia-smi topo -m`; some instances disable P2P.
- Ensure all visible devices are idle and `CUDA_VISIBLE_DEVICES` names the group.
- For non-NCCL builds, use single-GPU execution or the P2P fallback paths.

## Next Steps

- [Checkpoint Tutorial](03-checkpoint.md)
- [Architecture](../ARCHITECTURE.md)
