/**
 * @file peer_copy.cu
 * @brief PeerCopy implementation
 */

#include "cuda/mesh/peer_copy.h"
#include <algorithm>
#include "cuda/mesh/device_mesh.h"
#include "cuda/device/error.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace cuda::mesh {

// Helper macro for CUDA error checking
#define PEER_COPY_CHECK(call)                                             \
    do {                                                                  \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess) {                                         \
            throw ::cuda::device::CudaException(err, __FILE__, __LINE__); \
        }                                                                 \
    } while (0)

    // ============================================================================
    // PeerCopy Implementation
    // ============================================================================

    void PeerCopy::copy_async(void* dst, const void* src, size_t bytes, int dst_device, int src_device, cudaStream_t stream) {
        // Single-GPU fast path: no peer access needed, but the copy must run in
        // the destination device's context.
        if (dst_device == src_device) {
            ScopedDevice guard(dst_device);
            PEER_COPY_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
            return;
        }

        // Multi-GPU path: validate peer access
        auto& mesh = DeviceMesh::instance();
        mesh.initialize();
        if (!mesh.can_access_peer(src_device, dst_device)) {
            throw cuda::device::CudaException(cudaErrorPeerAccessNotEnabled, __FILE__, __LINE__);
        }

        // Ensure peer access is enabled before copy
        enable_peer_access(src_device, dst_device);

        // Perform the async peer copy from the destination device's context.
        ScopedDevice guard(dst_device);
        PEER_COPY_CHECK(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream));
    }

    void PeerCopy::copy(void* dst, const void* src, size_t bytes, int dst_device, int src_device) {
        // Single-GPU fast path
        if (dst_device == src_device) {
            ScopedDevice guard(dst_device);
            PEER_COPY_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
            return;
        }

        // Multi-GPU path
        auto& mesh = DeviceMesh::instance();
        mesh.initialize();
        if (!mesh.can_access_peer(src_device, dst_device)) {
            throw cuda::device::CudaException(cudaErrorPeerAccessNotEnabled, __FILE__, __LINE__);
        }

        // Ensure peer access is enabled
        enable_peer_access(src_device, dst_device);
        ScopedDevice guard(dst_device);

        // Perform synchronous peer copy using a temporary stream released on every path.
        cudaStream_t temp_stream = nullptr;
        PEER_COPY_CHECK(cudaStreamCreate(&temp_stream));
        struct StreamGuard {
            cudaStream_t& stream;
            bool released = false;
            ~StreamGuard() noexcept {
                if (!released && stream != nullptr) {
                    (void)cudaStreamDestroy(stream);
                }
            }
        } stream_guard {temp_stream};

        PEER_COPY_CHECK(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, temp_stream));

        PEER_COPY_CHECK(cudaStreamSynchronize(temp_stream));
        const cudaError_t destroy_error = cudaStreamDestroy(temp_stream);
        stream_guard.released = true;
        PEER_COPY_CHECK(destroy_error);
    }

    bool PeerCopy::peer_access_available(int src_device, int dst_device) const {
        auto& mesh = DeviceMesh::instance();
        mesh.initialize();
        return mesh.can_access_peer(src_device, dst_device);
    }

    void PeerCopy::enable_peer_access(int src_device, int dst_device) {
        // Self-access doesn't need enabling
        if (src_device == dst_device) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        // Check if already enabled - use min/max to ensure consistent ordering
        int min_dev = std::min(src_device, dst_device);
        int max_dev = std::max(src_device, dst_device);
        std::pair<int, int> pair = {min_dev, max_dev};
        if (enabled_peer_pairs_.count(pair) > 0) {
            return;  // Already enabled
        }

        // Validate peer access capability
        auto& mesh = DeviceMesh::instance();
        mesh.initialize();
        if (!mesh.can_access_peer(src_device, dst_device)) {
            throw cuda::device::CudaException(cudaErrorPeerAccessNotEnabled, __FILE__, __LINE__);
        }

        // Enable access in both directions so either side may execute the transfer.
        const auto enable_one_direction = [](int from_device, int to_device) {
            ScopedDevice guard(from_device);
            cudaError_t err = cudaDeviceEnablePeerAccess(to_device, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
                return;
            }
            if (err != cudaSuccess) {
                throw ::cuda::device::CudaException(err, __FILE__, __LINE__);
            }
        };
        enable_one_direction(src_device, dst_device);
        enable_one_direction(dst_device, src_device);

        // Track the pair so repeated calls skip enabling again.
        enabled_peer_pairs_.insert(pair);
    }

}  // namespace cuda::mesh
