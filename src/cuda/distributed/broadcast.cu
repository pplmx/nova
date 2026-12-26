/**
 * @file broadcast.cu
 * @brief Multi-GPU broadcast implementation
 *
 * Single-GPU broadcast is a no-op. Multi-GPU is a per-rank NCCL broadcast:
 * the root rank's data is copied in-place to every rank's own buffer; `root`
 * names the group rank broadcasting.
 */

#include "cuda/distributed/broadcast.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/device/error.h"
#include "cuda/nccl/nccl_broadcast.h"
#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_error.h"

#include <cuda_runtime.h>

namespace cuda::distributed {

    namespace {

        int current_device() {
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            return device;
        }

        void require_nccl_initialized(const char* fn) {
            auto& ctx = cuda::nccl::NcclContext::instance();
            if (!ctx.has_nccl()) {
                throw cuda::nccl::NcclException(
                    "multi-GPU broadcast requires an initialized NCCL context (call "
                    "NcclContext::instance().initialize() from one thread per rank); "
                    "the single-GPU fallback applies only when device_count <= 1",
                    ncclInternalError,
                    fn,
                    __FILE__,
                    __LINE__);
            }
        }

    }  // anonymous namespace

    void DistributedBroadcast::broadcast(void* data, size_t count, int root, cudaDataType dtype) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

        int n = mesh.device_count();
        (void)checked_transfer_bytes(count, dtype, "DistributedBroadcast::broadcast");
        if (count > 0 && data == nullptr) {
            throw std::invalid_argument("DistributedBroadcast::broadcast: data must not be null for count > 0");
        }

        // Single-GPU broadcast: nothing to receive.
        if (n <= 1) {
            return;
        }

        // Per-rank in-place NCCL broadcast (blocking). `root` is the group rank,
        // not the device index; custom NcclContextConfig callers must pass
        // NcclContext::rank_of_device().
        int device = current_device();
        require_nccl_initialized("DistributedBroadcast::broadcast");
        auto& ctx = cuda::nccl::NcclContext::instance();

        cuda::nccl::NcclBroadcast op(ctx);
        cuda::nccl::NcclResult result = op.broadcast(data, data, count, cuda::nccl::NcclBroadcast::to_nccl_dtype(dtype), root, ctx.get_stream(device));
        if (!result.ok()) {
            throw cuda::nccl::NcclException(result.error_message.c_str(), result.code, "DistributedBroadcast::broadcast (NCCL)", __FILE__, __LINE__);
        }
    }

    void DistributedBroadcast::broadcast_async(void* data, size_t count, int root, cudaStream_t stream, cudaDataType dtype) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

        int n = mesh.device_count();
        (void)checked_transfer_bytes(count, dtype, "DistributedBroadcast::broadcast_async");
        if (count > 0 && data == nullptr) {
            throw std::invalid_argument("DistributedBroadcast::broadcast_async: data must not be null for count > 0");
        }

        // Single-GPU broadcast: nothing to receive.
        if (n <= 1) {
            return;
        }

        // Per-rank NCCL broadcast on the caller's stream.
        require_nccl_initialized("DistributedBroadcast::broadcast_async");
        auto& ctx = cuda::nccl::NcclContext::instance();

        cuda::nccl::NcclBroadcast op(ctx);
        cuda::nccl::NcclResult result = op.broadcast_async(data, data, count, cuda::nccl::NcclBroadcast::to_nccl_dtype(dtype), root, stream);
        if (!result.ok()) {
            throw cuda::nccl::NcclException(result.error_message.c_str(), result.code, "DistributedBroadcast::broadcast_async (NCCL)", __FILE__, __LINE__);
        }
    }

}  // namespace cuda::distributed
