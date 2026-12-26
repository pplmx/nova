/**
 * @file reduce.cu
 * @brief Multi-GPU all-reduce implementation
 *
 * Single-GPU fallback is a plain copy. Multi-GPU is a per-rank NCCL
 * all-reduce: each rank contributes its local data on its own communicator
 * (resolved from the calling thread's current device).
 */

#include "cuda/distributed/reduce.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/device/error.h"
#include "cuda/nccl/nccl_all_reduce.h"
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

        // Fail fast (throw) when a multi-GPU group has no initialized NCCL context.
        void require_nccl_initialized() {
            auto& ctx = cuda::nccl::NcclContext::instance();
            if (!ctx.has_nccl()) {
                throw cuda::nccl::NcclException(
                    "multi-GPU all-reduce requires an initialized NCCL context (call "
                    "NcclContext::instance().initialize() from one thread per rank); "
                    "the single-GPU fallback applies only when device_count <= 1",
                    ncclInternalError,
                    "DistributedReduce",
                    __FILE__,
                    __LINE__);
            }
        }

    }  // anonymous namespace

    bool DistributedReduce::needs_multi_gpu() {
        return cuda::mesh::DeviceMesh::instance().device_count() > 1;
    }

    void DistributedReduce::all_reduce(const void* send_data, void* recv_data, size_t count, ReductionOp op, cudaDataType dtype) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

        int n = mesh.device_count();

        // Single-GPU fallback: all-reduce of one contribution is the identity.
        if (n <= 1) {
            const size_t bytes = checked_transfer_bytes(count, dtype, "DistributedReduce::all_reduce");
            if (count > 0 && (send_data == nullptr || recv_data == nullptr)) {
                throw std::invalid_argument("DistributedReduce::all_reduce: send_data and recv_data must not be null for count > 0");
            }
            if (send_data != recv_data && bytes > 0) {
                CUDA_CHECK(cudaMemcpy(recv_data, send_data, bytes, cudaMemcpyDeviceToDevice));
            }
            return;
        }

        // Per-rank blocking NCCL all-reduce; one thread per device pinned with
        // cudaSetDevice. Runs on ctx.get_stream(device): send_data must be
        // readable from that stream, with no implicit edge from other streams.
        int device = current_device();
        require_nccl_initialized();
        auto& ctx = cuda::nccl::NcclContext::instance();

        cuda::nccl::NcclAllReduce reduce(ctx);
        cuda::nccl::NcclResult result =
            reduce.all_reduce(send_data, recv_data, count, cuda::nccl::NcclAllReduce::to_nccl_dtype(dtype), cuda::nccl::NcclAllReduce::to_nccl_op(op), ctx.get_stream(device));
        if (!result.ok()) {
            throw cuda::nccl::NcclException(result.error_message.c_str(), result.code, "DistributedReduce::all_reduce (NCCL)", __FILE__, __LINE__);
        }
    }

    void DistributedReduce::all_reduce_async(const void* send_data, void* recv_data, size_t count, ReductionOp op, cudaStream_t stream, cudaDataType dtype) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

        int n = mesh.device_count();

        // Single-GPU fallback (async, on the caller's stream).
        if (n <= 1) {
            const size_t bytes = checked_transfer_bytes(count, dtype, "DistributedReduce::all_reduce_async");
            if (count > 0 && (send_data == nullptr || recv_data == nullptr)) {
                throw std::invalid_argument("DistributedReduce::all_reduce_async: send_data and recv_data must not be null for count > 0");
            }
            if (send_data != recv_data && bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(recv_data, send_data, bytes, cudaMemcpyDeviceToDevice, stream));
            }
            return;
        }

        // Per-rank NCCL all-reduce on the caller's stream.
        require_nccl_initialized();
        auto& ctx = cuda::nccl::NcclContext::instance();

        cuda::nccl::NcclAllReduce reduce(ctx);
        cuda::nccl::NcclResult result =
            reduce.all_reduce_async(send_data, recv_data, count, cuda::nccl::NcclAllReduce::to_nccl_dtype(dtype), cuda::nccl::NcclAllReduce::to_nccl_op(op), stream);
        if (!result.ok()) {
            throw cuda::nccl::NcclException(result.error_message.c_str(), result.code, "DistributedReduce::all_reduce_async (NCCL)", __FILE__, __LINE__);
        }
    }

}  // namespace cuda::distributed
