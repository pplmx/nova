/** @file matmul.cu @brief Row-split distributed matmul with NCCL all-gather. */

#include "cuda/distributed/matmul.h"
#include "cuda/distributed/barrier.h"
#include "cuda/distributed/common.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/mesh/peer_copy.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/nccl/nccl_all_gather.h"
#include "cuda/nccl/nccl_context.h"
#include "cuda/neural/matmul.h"
#include "cuda/device/error.h"
#include "cuda/testing/test_isolation.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

namespace cuda::distributed {

    namespace {

        /**
         * Thread-safe per-device cuBLAS handle cache. Handles are released before
         * cudaDeviceReset via the reset registry; the cache itself is intentionally
         * leaked so no cudaDestroy call runs from a static destructor.
         */
        struct CublasHandleCache {
            std::vector<cublasHandle_t> handles;
            std::vector<int> devices;
            std::mutex mutex;

            /// Destroy every cached handle on the context it belongs to. Must run while
            /// those contexts are alive, which is why the reset registry calls it.
            void release() {
                std::lock_guard<std::mutex> lock(mutex);
                for (size_t i = 0; i < handles.size(); ++i) {
                    if (handles[i] == nullptr) {
                        continue;
                    }
                    (void)cudaSetDevice(devices[i]);
                    (void)cublasDestroy(handles[i]);
                }
                handles.clear();
                devices.clear();
                (void)cudaGetLastError();
            }
        };

        /// Process-wide and intentionally never destroyed; see CublasHandleCache.
        CublasHandleCache& cublas_cache() {
            static CublasHandleCache* cache = new CublasHandleCache();
            return *cache;
        }

        cublasHandle_t get_cublas_handle_for_device(int device) {
            CublasHandleCache& cache = cublas_cache();

            {
                std::lock_guard<std::mutex> lock(cache.mutex);
                for (size_t i = 0; i < cache.devices.size(); ++i) {
                    if (cache.devices[i] == device) {
                        return cache.handles[i];
                    }
                }
            }

            cuda::mesh::ScopedDevice guard(device);
            cublasHandle_t handle;
            CUBLAS_CHECK(cublasCreate(&handle));

            {
                std::lock_guard<std::mutex> lock(cache.mutex);
                for (size_t i = 0; i < cache.devices.size(); ++i) {
                    if (cache.devices[i] == device) {
                        // Another thread created it while we were out of the lock.
                        cublasDestroy(handle);
                        return cache.handles[i];
                    }
                }
                cache.handles.push_back(handle);
                cache.devices.push_back(device);
                return handle;
            }
        }

        /// Releases cached handles when the test harness resets the CUDA context.
        struct CublasCacheRegistration {
            CublasCacheRegistration() {
                cuda::testing::register_singleton_resetter("CublasHandleCache", [] { cublas_cache().release(); });
            }
        } g_cublas_cache_registration;

    }  // anonymous namespace

    bool DistributedMatmul::needs_multi_gpu() {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        return mesh.device_count() > 1;
    }

    void DistributedMatmul::matmul(const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options) {
        matmul_async(A, B, C, m, n, k, 0, options);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void DistributedMatmul::matmul_async(const float* A, const float* B, float* C, int m, int n, int k, cudaStream_t stream, DistributedMatmulOptions options) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

#if NOVA_NCCL_ENABLED
        if (mesh.device_count() > 1) {
            const cuda::nccl::NcclResult result = matmul_multi_gpu(A, B, C, m, n, k, options, stream);
            if (!result.ok()) {
                throw cuda::nccl::NcclException(result.error_message.c_str(), result.code, "DistributedMatmul::matmul_async", __FILE__, __LINE__);
            }
            return;
        }
#endif

        // Local GEMM when there is one device or NCCL is not compiled in;
        // the caller's stream is honored.
        matmul_single_gpu(A, B, C, m, n, k, options, stream);
    }

    void DistributedMatmul::matmul_single_gpu(const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options, cudaStream_t stream) {
        cuda::neural::MatmulOptions neural_opts;
        neural_opts.stream = stream;
        neural_opts.alpha = options.alpha;
        neural_opts.beta = options.beta;
        neural_opts.trans_a = options.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        neural_opts.trans_b = options.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;

        cuda::neural::matmul(A, B, C, m, n, k, neural_opts);
    }

    cuda::nccl::NcclResult DistributedMatmul::matmul_multi_gpu(
        const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options, cudaStream_t stream) {
        auto& ctx = cuda::nccl::NcclContext::instance();
        if (!ctx.has_nccl()) {
            return cuda::nccl::NcclResult {
                .code = ncclInternalError,
                .error_message = "NCCL context not initialized for multi-GPU matmul (call NcclContext::instance().initialize() from a thread-per-rank context)"};
        }

        int device = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) {
            return cuda::nccl::NcclResult {.code = ncclSystemError, .error_message = cudaGetErrorString(err)};
        }

        const int n_dev = ctx.device_count();

        // Single-rank fallback: plain local matmul (transposes honored, no row slicing).
        if (n_dev <= 1) {
            try {
                matmul_single_gpu(A, B, C, m, n, k, options, stream);
            } catch (const std::exception& e) {
                return cuda::nccl::NcclResult {.code = ncclInternalError, .error_message = e.what()};
            }
            return cuda::nccl::NcclResult {};
        }

        // Row-split requires no transposes and at least one row per rank. Validate rank-independent
        // inputs before entering the collective so all ranks reject identically.
        if (options.trans_a || options.trans_b) {
            return cuda::nccl::NcclResult {.code = ncclInvalidArgument, .error_message = "transposed operands are not supported by the distributed row-split path"};
        }
        const int rows_per_gpu = (m + n_dev - 1) / n_dev;
        if (m < n_dev || (n_dev - 1) * rows_per_gpu >= m) {
            return cuda::nccl::NcclResult {.code = ncclInvalidArgument,
                                           .error_message = "m (" + std::to_string(m) + ") leaves device count (" + std::to_string(n_dev) + ") a rank with no rows to compute: "
                                                            + "rows_per_gpu = ceil(m/n_dev) = " + std::to_string(rows_per_gpu) + " does not give every rank at least one row"};
        }

        // Rank r owns rows [r*rows_per_gpu, min((r+1)*rows_per_gpu, m)) on this device.
        // Use the group rank (not raw device id), rejecting devices outside the group.
        int rank = 0;
        try {
            rank = ctx.rank_of_device(device);
        } catch (const std::exception& e) {
            return cuda::nccl::NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        const int start_row = rank * rows_per_gpu;
        const int local_m = std::min(rows_per_gpu, m - start_row);
        const size_t local_count = static_cast<size_t>(rows_per_gpu) * n;
        const size_t total_count = static_cast<size_t>(n_dev) * local_count;

        try {
            cuda::memory::Buffer<float> local(local_count);
            cuda::memory::Buffer<float> gathered(total_count);

            // Same stream for the seed, GEMM, all-gather and final copy so ordering is
            // explicit and the caller's stream is honored.
            cudaStream_t op_stream = stream != nullptr ? stream : ctx.get_stream(device);

            // Seed the local dense block with this rank's rows of the caller's C
            // so beta accumulation matches single-GPU semantics. The padding tail
            // past local_m*n is uninitialized and ignored after all-gather.
            cudaError_t seed_err =
                cudaMemcpyAsync(local.data(), C + static_cast<size_t>(start_row) * n, static_cast<size_t>(local_m) * n * sizeof(float), cudaMemcpyDeviceToDevice, op_stream);
            if (seed_err != cudaSuccess) {
                return cuda::nccl::NcclResult {.code = ncclSystemError, .error_message = cudaGetErrorString(seed_err)};
            }

            // The cuBLAS handle cache is keyed on the CUDA device index and binds
            // each handle to that device's context, so the current device — not the
            // NCCL rank — is the lookup key. rank != device for non-default groups.
            cuda::neural::MatmulOptions neural_opts;
            neural_opts.handle = get_cublas_handle_for_device(device);
            neural_opts.alpha = options.alpha;
            neural_opts.beta = options.beta;
            neural_opts.trans_a = CUBLAS_OP_N;
            neural_opts.trans_b = CUBLAS_OP_N;
            neural_opts.stream = op_stream;
            cuda::neural::matmul(A + static_cast<size_t>(start_row) * k, B, local.data(), local_m, n, k, neural_opts);

            cuda::nccl::NcclAllGather gather(ctx);
            cuda::nccl::NcclResult result = gather.all_gather(local.data(), gathered.data(), static_cast<size_t>(rows_per_gpu) * n, ncclFloat32, op_stream);
            if (!result.ok()) {
                return result;
            }

            cudaError_t cp_err = cudaMemcpyAsync(C, gathered.data(), static_cast<size_t>(m) * n * sizeof(float), cudaMemcpyDeviceToDevice, op_stream);
            if (cp_err != cudaSuccess) {
                return cuda::nccl::NcclResult {.code = ncclSystemError, .error_message = cudaGetErrorString(cp_err)};
            }
            cp_err = cudaStreamSynchronize(op_stream);
            if (cp_err != cudaSuccess) {
                return cuda::nccl::NcclResult {.code = ncclSystemError, .error_message = cudaGetErrorString(cp_err)};
            }
            return cuda::nccl::NcclResult {};
        } catch (const std::exception& e) {
            return cuda::nccl::NcclResult {.code = ncclInternalError, .error_message = e.what()};
        }
    }

}  // namespace cuda::distributed
