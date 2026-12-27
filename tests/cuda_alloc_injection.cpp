#include "cuda_alloc_injection.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

#include <atomic>
#include <new>
#include <cstdlib>
#include <vector>

// Linker-provided __real symbols for wrapped CUDA entry points.
extern "C" cudaError_t __real_cudaMalloc(void** ptr, size_t size);
extern "C" cudaError_t __real_cudaEventCreate(cudaEvent_t* event);
extern "C" cudaError_t __real_cudaEventDestroy(cudaEvent_t event);
extern "C" cudaError_t __real_cudaFree(void* ptr);
extern "C" cudaError_t __real_cudaStreamCreate(cudaStream_t* stream);
extern "C" cudaError_t __real_cudaStreamDestroy(cudaStream_t stream);
extern "C" cudaError_t __real_cudaMallocAsync(void** ptr, size_t size, cudaStream_t stream);
extern "C" cudaError_t __real_cudaFreeAsync(void* ptr, cudaStream_t stream);
extern "C" cudaError_t __real_cudaMemsetAsync(void* ptr, int value, size_t count, cudaStream_t stream);
extern "C" cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __real_cudaMemGetInfo(size_t* free_mem, size_t* total_mem);
extern "C" cudaError_t __real_cudaMemset(void* ptr, int value, size_t count);
extern "C" cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
extern "C" cudaError_t __real_cudaSetDevice(int device);
extern "C" cudaError_t __real_cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, const void* func, int block_size, size_t dynamic_smem);
extern "C" cudaError_t __real_cudaGetDeviceCount(int* count);
extern "C" cudaError_t __real_cudaGetDevice(int* device);
// Weak: only property_fixes wraps cudaGraphDestroy, so nova-tests must link without a definition.
extern "C" cudaError_t __real_cudaGraphDestroy(cudaGraph_t graph) __attribute__((weak));
// cuda_runtime_api.h maps cudaGetDeviceProperties to cudaGetDeviceProperties_v2; only
// property_fixes wraps it, so the reference is weak.
extern "C" cudaError_t __real_cudaGetDeviceProperties_v2(cudaDeviceProp* prop, int device) __attribute__((weak));
// Only property_fixes wraps memcpy; the reference is weak for binaries that do not.
extern "C" void* __real_memcpy(void* dst, const void* src, size_t size) __attribute__((weak));
// Only property_fixes wraps cudaStreamCreateWithPriority, which PriorityStreamPool uses.
extern "C" cudaError_t __real_cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int priority) __attribute__((weak));
// cublas_v2.h maps cublasCreate/cublasDestroy to the _v2 symbols; only property_fixes wraps
// them, so the references are weak.
extern "C" cublasStatus_t __real_cublasCreate_v2(cublasHandle_t* handle) __attribute__((weak));
extern "C" cublasStatus_t __real_cublasDestroy_v2(cublasHandle_t handle) __attribute__((weak));
// Only property_fixes wraps cusparseSpMV (to probe y before a beta == 0 call); weak reference.
extern "C" cusparseStatus_t __real_cusparseSpMV(cusparseHandle_t handle,
                                                cusparseOperation_t op_a,
                                                const void* alpha,
                                                cusparseConstSpMatDescr_t mat_a,
                                                cusparseConstDnVecDescr_t vec_x,
                                                const void* beta,
                                                cusparseDnVecDescr_t vec_y,
                                                cudaDataType compute_type,
                                                cusparseSpMVAlg_t alg,
                                                void* external_buffer) __attribute__((weak));
// NCCL group seam is wrapped only by property_fixes; weak references keep nova-tests linking.
// Ordering is observable only by depth: a collective after group end still succeeds.
#if NOVA_NCCL_ENABLED
extern "C" ncclResult_t __real_ncclGroupStart() __attribute__((weak));
extern "C" ncclResult_t __real_ncclGroupEnd() __attribute__((weak));
extern "C" ncclResult_t __real_ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream)
    __attribute__((weak));
#endif

namespace {

    /// -1 means "forward everything"; otherwise the index at which to start failing.
    thread_local int g_fail_from = -1;
    thread_local int g_attempts = 0;

    /// Event failure arm, separate from allocations so each fails independently.
    thread_local int g_event_fail_from = -1;
    thread_local int g_event_attempts = 0;

    /// Events created minus destroyed, per thread.
    thread_local int g_live_events = 0;

    /// Stream counters and failure arm, separate from events and allocations.
    thread_local int g_stream_fail_from = -1;
    thread_local int g_stream_attempts = 0;
    thread_local int g_live_streams = 0;

    /// cudaStreamCreateWithPriority arm, separate from plain stream creation.
    thread_local int g_priority_stream_fail_from = -1;
    thread_local int g_priority_stream_attempts = 0;

    /// Stream-ordered allocations: different API and failure surface, counted separately.
    thread_local int g_async_fail_from = -1;
    thread_local int g_async_attempts = 0;
    thread_local int g_live_async = 0;

    /// cudaFree: destructors are noexcept, so a failing free must be ignored rather than terminate.
    thread_local int g_free_fail_from = -1;
    thread_local int g_free_attempts = 0;

    /// cudaMemsetAsync failure point for unwinding after scratch is allocated and filled.
    thread_local int g_memset_fail_from = -1;
    thread_local int g_memset_attempts = 0;

    /// cudaMemcpyAsync failure point for unwinding copies of scratch.
    thread_local int g_memcpy_fail_from = -1;
    thread_local int g_memcpy_attempts = 0;

    /// cudaMemcpyAsync attempts and expected-stream observations, per thread.
    thread_local int g_async_memcpy_attempts = 0;
    thread_local int g_async_memcpy_stream_mismatches = 0;
    thread_local cudaStream_t g_expected_async_memcpy_stream = nullptr;
    thread_local bool g_expect_async_memcpy_stream = false;

    /// Allocations from the wrapper that have not been released.
    thread_local int g_live_allocations = 0;

    /// cudaGetDeviceProperties calls, per thread; sampling-thread queries must not decide the property.
    thread_local int g_device_properties_attempts = 0;

    /// Process-global arms for calls that can run on library-owned threads (e.g.
    /// DeviceHealthMonitor); properties disarm via RAII and each arm covers one entry point.
    std::atomic<int> g_synchronize_fail_from {-1};
    std::atomic<int> g_synchronize_attempts {0};
    std::atomic<int> g_event_destroy_fail_from {-1};
    std::atomic<int> g_event_destroy_attempts {0};
    std::atomic<int> g_stream_destroy_fail_from {-1};
    std::atomic<int> g_stream_destroy_attempts {0};
    std::atomic<int> g_mem_get_info_fail_from {-1};
    std::atomic<int> g_mem_get_info_attempts {0};
    std::atomic<int> g_sync_memset_fail_from {-1};
    std::atomic<int> g_sync_memset_attempts {0};
    std::atomic<int> g_sync_memcpy_fail_from {-1};
    std::atomic<int> g_sync_memcpy_attempts {0};
    std::atomic<int> g_set_device_fail_from {-1};
    std::atomic<int> g_set_device_attempts {0};
    std::atomic<int> g_occupancy_active_blocks_fail_from {-1};
    std::atomic<int> g_occupancy_active_blocks_attempts {0};
    std::atomic<int> g_get_device_count_fail_from {-1};
    std::atomic<int> g_get_device_count_attempts {0};
    std::atomic<int> g_get_device_fail_from {-1};
    std::atomic<int> g_get_device_attempts {0};
    std::atomic<int> g_graph_destroy_attempts {0};
    std::atomic<int> g_null_memcpy_attempts {0};
    std::atomic<int> g_cublas_create_attempts {0};
    std::atomic<int> g_cublas_destroy_attempts {0};

    /// Poison device allocations with 0xFF while set so unwritten memory is detectable.
    thread_local bool g_poison_allocations = false;

    /// cusparseSpMV output probe, per thread.
    thread_local bool g_spmv_output_check_armed = false;
    thread_local int g_spmv_output_checks = 0;
    thread_local int g_spmv_output_violations = 0;
    thread_local int64_t g_spmv_output_elements = 0;

#if NOVA_NCCL_ENABLED
    /// NCCL group depth is per thread (one per rank); the outside-group count is process-global
    /// because the probe reads one sum after ranks join.
    thread_local int g_nccl_group_depth = 0;
    std::atomic<int> g_nccl_collectives_outside_group {0};
#endif

    /// Bytes per element for the value types the SpMV probe can inspect; 0 means "not inspectable".
    size_t spmv_element_bytes(cudaDataType type) {
        switch (type) {
            case CUDA_R_16F:
            case CUDA_R_16BF:
                return 2;
            case CUDA_R_32F:
            case CUDA_R_32I:
                return 4;
            case CUDA_R_64F:
                return 8;
            default:
                return 0;
        }
    }

    /// True when beta == 0 promises cuSPARSE will overwrite (not read) y.
    bool spmv_beta_is_zero(cudaDataType compute_type, const void* beta) {
        if (beta == nullptr) {
            return false;
        }
        switch (compute_type) {
            case CUDA_R_32F:
                return *static_cast<const float*>(beta) == 0.0f;
            case CUDA_R_64F:
                return *static_cast<const double*>(beta) == 0.0;
            default:
                return false;
        }
    }

    /// Reads y before forwarding and counts nonzero elements; failure to inspect also counts
    /// as a violation because the invariant could not be established.
    void observe_spmv_output(cudaDataType compute_type, const void* beta, cusparseDnVecDescr_t vec_y) {
        if (!spmv_beta_is_zero(compute_type, beta)) {
            return;
        }
        int64_t elements = 0;
        void* values = nullptr;
        cudaDataType value_type = CUDA_R_32F;
        if (cusparseDnVecGet(vec_y, &elements, &values, &value_type) != CUSPARSE_STATUS_SUCCESS) {
            // Not counted as observed: the property requires at least one observation.
            return;
        }
        ++g_spmv_output_checks;
        g_spmv_output_elements = elements;
        const size_t element_bytes = spmv_element_bytes(value_type);
        if (element_bytes == 0) {
            ++g_spmv_output_violations;
            return;
        }
        if (elements <= 0) {
            return;
        }
        if (values == nullptr) {
            ++g_spmv_output_violations;
            return;
        }
        std::vector<unsigned char> bytes(static_cast<size_t>(elements) * element_bytes);
        if (__real_cudaMemcpy(bytes.data(), values, bytes.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            ++g_spmv_output_violations;
            return;
        }
        for (const unsigned char byte : bytes) {
            if (byte != 0) {
                ++g_spmv_output_violations;
                return;
            }
        }
    }

}  // namespace

extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, size_t size) {
    const int attempt = g_attempts++;
    if (g_fail_from >= 0 && attempt >= g_fail_from) {
        if (ptr != nullptr) {
            *ptr = nullptr;
        }
        return cudaErrorMemoryAllocation;
    }
    const cudaError_t status = __real_cudaMalloc(ptr, size);
    if (status == cudaSuccess) {
        ++g_live_allocations;
        if (g_poison_allocations && ptr != nullptr && *ptr != nullptr && size > 0) {
            // The fill is an observation aid; a failed fill leaves the allocation usable.
            if (__real_cudaMemset(*ptr, 0xFF, size) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    const int attempt = g_free_attempts++;
    if (g_free_fail_from >= 0 && attempt >= g_free_fail_from) {
        // Report the error a torn-down context produces without touching the context.
        return cudaErrorInvalidValue;
    }
    const cudaError_t status = __real_cudaFree(ptr);
    if (status == cudaSuccess && ptr != nullptr) {
        --g_live_allocations;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaEventCreate(cudaEvent_t* event) {
    // Event failures use their own arm, independent of cudaMalloc call order.
    const int attempt = g_event_attempts++;
    if (g_event_fail_from >= 0 && attempt >= g_event_fail_from) {
        if (event != nullptr) {
            *event = nullptr;
        }
        return cudaErrorInitializationError;
    }
    const cudaError_t status = __real_cudaEventCreate(event);
    if (status == cudaSuccess) {
        ++g_live_events;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t event) {
    const int attempt = g_event_destroy_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_event_destroy_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // Leave the event alive so live_event_count() can show a discarded failed destroy.
        return cudaErrorInvalidResourceHandle;
    }
    const cudaError_t status = __real_cudaEventDestroy(event);
    if (status == cudaSuccess) {
        --g_live_events;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaStreamCreate(cudaStream_t* stream) {
    const int attempt = g_stream_attempts++;
    if (g_stream_fail_from >= 0 && attempt >= g_stream_fail_from) {
        if (stream != nullptr) {
            *stream = nullptr;
        }
        return cudaErrorInitializationError;
    }
    const cudaError_t status = __real_cudaStreamCreate(stream);
    if (status == cudaSuccess) {
        ++g_live_streams;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t stream) {
    const int attempt = g_stream_destroy_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_stream_destroy_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        return cudaErrorInvalidResourceHandle;
    }
    const cudaError_t status = __real_cudaStreamDestroy(stream);
    if (status == cudaSuccess) {
        --g_live_streams;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int priority) {
    const int attempt = g_priority_stream_attempts++;
    if (g_priority_stream_fail_from >= 0 && attempt >= g_priority_stream_fail_from) {
        // Leave the handle null on refused creation; success writes a non-null handle.
        if (stream != nullptr) {
            *stream = nullptr;
        }
        return cudaErrorInvalidValue;
    }
    return __real_cudaStreamCreateWithPriority(stream, flags, priority);
}

extern "C" cudaError_t __wrap_cudaMallocAsync(void** ptr, size_t size, cudaStream_t stream) {
    const int attempt = g_async_attempts++;
    if (g_async_fail_from >= 0 && attempt >= g_async_fail_from) {
        if (ptr != nullptr) {
            *ptr = nullptr;
        }
        return cudaErrorMemoryAllocation;
    }
    const cudaError_t status = __real_cudaMallocAsync(ptr, size, stream);
    if (status == cudaSuccess) {
        ++g_live_async;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaMemsetAsync(void* ptr, int value, size_t count, cudaStream_t stream) {
    const int attempt = g_memset_attempts++;
    if (g_memset_fail_from >= 0 && attempt >= g_memset_fail_from) {
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemsetAsync(ptr, value, count, stream);
}

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
    ++g_async_memcpy_attempts;
    if (g_expect_async_memcpy_stream && stream != g_expected_async_memcpy_stream) {
        ++g_async_memcpy_stream_mismatches;
    }
    const int attempt = g_memcpy_attempts++;
    if (g_memcpy_fail_from >= 0 && attempt >= g_memcpy_fail_from) {
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemcpyAsync(dst, src, count, kind, stream);
}

extern "C" cudaError_t __wrap_cudaFreeAsync(void* ptr, cudaStream_t stream) {
    const cudaError_t status = __real_cudaFreeAsync(ptr, stream);
    if (status == cudaSuccess) {
        --g_live_async;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const int attempt = g_synchronize_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_synchronize_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        return cudaErrorInvalidResourceHandle;
    }
    return __real_cudaStreamSynchronize(stream);
}

extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free_mem, size_t* total_mem) {
    const int attempt = g_mem_get_info_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_mem_get_info_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // Write recognizable values so a caller ignoring the status reports them as a measurement.
        if (free_mem != nullptr) {
            *free_mem = cuda_test::injected_free_bytes;
        }
        if (total_mem != nullptr) {
            *total_mem = cuda_test::injected_total_bytes;
        }
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemGetInfo(free_mem, total_mem);
}

extern "C" cudaError_t __wrap_cudaMemset(void* ptr, int value, size_t count) {
    const int attempt = g_sync_memset_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_sync_memset_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemset(ptr, value, count);
}

extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    const int attempt = g_sync_memcpy_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_sync_memcpy_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemcpy(dst, src, count, kind);
}

extern "C" cudaError_t __wrap_cudaSetDevice(int device) {
    const int attempt = g_set_device_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_set_device_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // No device change; caller must notice status. Do not set a sticky error: guarded sites
        // check the return value, and a sticky error would poison later properties.
        return cudaErrorInvalidDevice;
    }
    return __real_cudaSetDevice(device);
}

extern "C" cudaError_t __wrap_cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, const void* func, int block_size, size_t dynamic_smem) {
    const int attempt = g_occupancy_active_blocks_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_occupancy_active_blocks_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // *num_blocks intentionally left untouched.
        return cudaErrorInvalidValue;
    }
    return __real_cudaOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, func, block_size, dynamic_smem);
}

extern "C" cudaError_t __wrap_cudaGetDeviceCount(int* count) {
    const int attempt = g_get_device_count_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_get_device_count_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // Write 0: a value a failing query may leave, and it makes the old
        // local_rank_ % device_count SIGFPE deterministic. Do not touch the sticky error.
        if (count != nullptr) {
            *count = 0;
        }
        return cudaErrorInvalidValue;
    }
    return __real_cudaGetDeviceCount(count);
}

extern "C" cudaError_t __wrap_cudaGetDevice(int* device) {
    const int attempt = g_get_device_attempts.fetch_add(1, std::memory_order_relaxed);
    const int fail_from = g_get_device_fail_from.load(std::memory_order_relaxed);
    if (fail_from >= 0 && attempt >= fail_from) {
        // Write a valid device id so an unchecked caller's cudaSetDevice switches deterministically.
        if (device != nullptr) {
            *device = cuda_test::injected_device_id;
        }
        return cudaErrorInvalidValue;
    }
    return __real_cudaGetDevice(device);
}

extern "C" cudaError_t __wrap_cudaGraphDestroy(cudaGraph_t graph) {
    g_graph_destroy_attempts.fetch_add(1, std::memory_order_relaxed);
    return __real_cudaGraphDestroy(graph);
}

extern "C" cudaError_t __wrap_cudaGetDeviceProperties_v2(cudaDeviceProp* prop, int device) {
    ++g_device_properties_attempts;
    return __real_cudaGetDeviceProperties_v2(prop, device);
}

extern "C" cusparseStatus_t __wrap_cusparseSpMV(cusparseHandle_t handle,
                                                cusparseOperation_t op_a,
                                                const void* alpha,
                                                cusparseConstSpMatDescr_t mat_a,
                                                cusparseConstDnVecDescr_t vec_x,
                                                const void* beta,
                                                cusparseDnVecDescr_t vec_y,
                                                cudaDataType compute_type,
                                                cusparseSpMVAlg_t alg,
                                                void* external_buffer) {
    if (g_spmv_output_check_armed) {
        observe_spmv_output(compute_type, beta, vec_y);
    }
    return __real_cusparseSpMV(handle, op_a, alpha, mat_a, vec_x, beta, vec_y, compute_type, alg, external_buffer);
}

extern "C" cublasStatus_t __wrap_cublasCreate_v2(cublasHandle_t* handle) {
    g_cublas_create_attempts.fetch_add(1, std::memory_order_relaxed);
    return __real_cublasCreate_v2(handle);
}

extern "C" cublasStatus_t __wrap_cublasDestroy_v2(cublasHandle_t handle) {
    g_cublas_destroy_attempts.fetch_add(1, std::memory_order_relaxed);
    return __real_cublasDestroy_v2(handle);
}

extern "C" void* __wrap_memcpy(void* dst, const void* src, size_t size) {
    if (size == 0 && (dst == nullptr || src == nullptr)) {
        // Count and answer without calling libc: null memcpy with zero count is still UB.
        g_null_memcpy_attempts.fetch_add(1, std::memory_order_relaxed);
        return dst;
    }
    return __real_memcpy(dst, src, size);
}

#if NOVA_NCCL_ENABLED
// NcclGroupHandle must issue collectives between ncclGroupStart/End; both orders return success
// with the same values, so the depth at the collective call is the only observable difference.
extern "C" ncclResult_t __wrap_ncclGroupStart() {
    ++g_nccl_group_depth;
    return __real_ncclGroupStart();
}

extern "C" ncclResult_t __wrap_ncclGroupEnd() {
    if (g_nccl_group_depth > 0) {
        --g_nccl_group_depth;
    }
    return __real_ncclGroupEnd();
}

extern "C" ncclResult_t __wrap_ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
    if (g_nccl_group_depth <= 0) {
        g_nccl_collectives_outside_group.fetch_add(1, std::memory_order_relaxed);
    }
    return __real_ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
}
#endif

namespace cuda_test {

    void fail_stream_after(int n) {
        g_stream_fail_from = n < 0 ? 0 : n;
        g_stream_attempts = 0;
    }

    void stop_failing_streams() {
        g_stream_fail_from = -1;
    }

    int live_stream_count() {
        return g_live_streams;
    }

    void reset_stream_count() {
        g_stream_attempts = 0;
        g_live_streams = 0;
    }

    void fail_priority_stream_create_after(int n) {
        g_priority_stream_fail_from = n < 0 ? 0 : n;
        g_priority_stream_attempts = 0;
    }

    void stop_failing_priority_stream_creates() {
        g_priority_stream_fail_from = -1;
    }

    int priority_stream_create_attempts() {
        return g_priority_stream_attempts;
    }

    void fail_memcpy_after(int n) {
        g_memcpy_fail_from = n < 0 ? 0 : n;
        g_memcpy_attempts = 0;
    }

    void stop_failing_memcpys() {
        g_memcpy_fail_from = -1;
    }

    int async_memcpy_attempts() {
        return g_async_memcpy_attempts;
    }

    int async_memcpy_stream_mismatches() {
        return g_async_memcpy_stream_mismatches;
    }

    void set_expected_async_memcpy_stream(cudaStream_t stream) {
        g_expected_async_memcpy_stream = stream;
        g_expect_async_memcpy_stream = true;
    }

    void reset_async_memcpy_counters() {
        g_async_memcpy_attempts = 0;
        g_async_memcpy_stream_mismatches = 0;
        g_expected_async_memcpy_stream = nullptr;
        g_expect_async_memcpy_stream = false;
    }

    void fail_memset_after(int n) {
        g_memset_fail_from = n < 0 ? 0 : n;
        g_memset_attempts = 0;
    }

    void stop_failing_memsets() {
        g_memset_fail_from = -1;
    }

    void fail_free_after(int n) {
        g_free_fail_from = n < 0 ? 0 : n;
        g_free_attempts = 0;
    }

    void stop_failing_frees() {
        g_free_fail_from = -1;
    }

    void fail_async_allocation_after(int n) {
        g_async_fail_from = n < 0 ? 0 : n;
        g_async_attempts = 0;
    }

    void stop_failing_async_allocations() {
        g_async_fail_from = -1;
    }

    int live_async_allocation_count() {
        return g_live_async;
    }

    void reset_async_allocation_count() {
        g_async_attempts = 0;
        g_live_async = 0;
    }

    void fail_allocation_after(int n) {
        g_fail_from = n < 0 ? 0 : n;
        g_attempts = 0;
    }

    void stop_failing_allocations() {
        g_fail_from = -1;
        g_attempts = 0;
    }

    int allocation_attempts() {
        return g_attempts;
    }

    void fail_event_after(int n) {
        g_event_fail_from = n < 0 ? 0 : n;
        g_event_attempts = 0;
    }

    void stop_failing_events() {
        g_event_fail_from = -1;
        g_event_attempts = 0;
    }

    int event_attempts() {
        return g_event_attempts;
    }

    int live_event_count() {
        return g_live_events;
    }

    void reset_event_count() {
        g_live_events = 0;
    }

    int live_allocation_count() {
        return g_live_allocations;
    }

    void reset_allocation_count() {
        g_live_allocations = 0;
    }

}  // namespace cuda_test

// Host allocation injection: operator new forwards to malloc unless a case has armed it.

namespace {

    thread_local int g_host_fail_from = -1;
    thread_local int g_host_attempts = 0;
    thread_local int g_live_host = 0;

}  // namespace

namespace {

    /// Every replaced operator new form must reach the same allocator, matching its delete
    /// family; otherwise ASan reports alloc-dealloc-mismatch (operator new vs free).
    void* host_allocate(std::size_t size, bool count_attempt) noexcept {
        if (count_attempt) {
            const int attempt = g_host_attempts++;
            if (g_host_fail_from >= 0 && attempt >= g_host_fail_from) {
                return nullptr;
            }
        }
        if (void* p = std::malloc(size)) {
            ++g_live_host;
            return p;
        }
        return nullptr;
    }

    void host_release(void* p) noexcept {
        if (p != nullptr) {
            --g_live_host;
            std::free(p);
        }
    }

}  // namespace

void* operator new(std::size_t size) {
    if (void* p = host_allocate(size, true)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

/// Nothrow form returns null instead of throwing and does not participate in
/// fail_host_allocation_after() (keeps test-framework allocations from shifting the index).
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return host_allocate(size, false);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return host_allocate(size, false);
}

void operator delete(void* p) noexcept {
    host_release(p);
}

void operator delete(void* p, std::size_t) noexcept {
    host_release(p);
}

void operator delete[](void* p) noexcept {
    host_release(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    host_release(p);
}

void operator delete(void* p, const std::nothrow_t&) noexcept {
    host_release(p);
}

void operator delete[](void* p, const std::nothrow_t&) noexcept {
    host_release(p);
}

namespace cuda_test {

    void fail_host_allocation_after(int n) {
        g_host_fail_from = n < 0 ? 0 : n;
        g_host_attempts = 0;
    }

    void stop_failing_host_allocations() {
        g_host_fail_from = -1;
        g_host_attempts = 0;
    }

    int host_allocation_attempts() {
        return g_host_attempts;
    }

    int live_host_allocation_count() {
        return g_live_host;
    }

    void reset_live_host_allocation_count() {
        g_live_host = 0;
    }

}  // namespace cuda_test

// Process-global arms for non-allocation CUDA entry points; see the header.

namespace cuda_test {

    void fail_stream_destroy_after(int n) {
        g_stream_destroy_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_stream_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_stream_destroys() {
        g_stream_destroy_fail_from.store(-1, std::memory_order_relaxed);
        g_stream_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    int stream_destroy_attempts() {
        return g_stream_destroy_attempts.load(std::memory_order_relaxed);
    }

    void fail_synchronization_after(int n) {
        g_synchronize_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_synchronize_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_synchronizations() {
        g_synchronize_fail_from.store(-1, std::memory_order_relaxed);
        g_synchronize_attempts.store(0, std::memory_order_relaxed);
    }

    int synchronize_attempts() {
        return g_synchronize_attempts.load(std::memory_order_relaxed);
    }

    void fail_event_destroy_after(int n) {
        g_event_destroy_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_event_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_event_destroys() {
        g_event_destroy_fail_from.store(-1, std::memory_order_relaxed);
        g_event_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    int event_destroy_attempts() {
        return g_event_destroy_attempts.load(std::memory_order_relaxed);
    }

    void fail_mem_get_info_after(int n) {
        g_mem_get_info_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_mem_get_info_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_mem_get_info() {
        g_mem_get_info_fail_from.store(-1, std::memory_order_relaxed);
        g_mem_get_info_attempts.store(0, std::memory_order_relaxed);
    }

    int mem_get_info_attempts() {
        return g_mem_get_info_attempts.load(std::memory_order_relaxed);
    }

    void fail_sync_memset_after(int n) {
        g_sync_memset_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_sync_memset_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_sync_memsets() {
        g_sync_memset_fail_from.store(-1, std::memory_order_relaxed);
        g_sync_memset_attempts.store(0, std::memory_order_relaxed);
    }

    int sync_memset_attempts() {
        return g_sync_memset_attempts.load(std::memory_order_relaxed);
    }

    void fail_sync_memcpy_after(int n) {
        g_sync_memcpy_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_sync_memcpy_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_sync_memcpys() {
        g_sync_memcpy_fail_from.store(-1, std::memory_order_relaxed);
        g_sync_memcpy_attempts.store(0, std::memory_order_relaxed);
    }

    int sync_memcpy_attempts() {
        return g_sync_memcpy_attempts.load(std::memory_order_relaxed);
    }

    void fail_set_device_after(int n) {
        g_set_device_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_set_device_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_set_device() {
        g_set_device_fail_from.store(-1, std::memory_order_relaxed);
        g_set_device_attempts.store(0, std::memory_order_relaxed);
    }

    int set_device_attempts() {
        return g_set_device_attempts.load(std::memory_order_relaxed);
    }

    void fail_occupancy_active_blocks_after(int n) {
        g_occupancy_active_blocks_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_occupancy_active_blocks_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_occupancy_active_blocks() {
        g_occupancy_active_blocks_fail_from.store(-1, std::memory_order_relaxed);
        g_occupancy_active_blocks_attempts.store(0, std::memory_order_relaxed);
    }

    int occupancy_active_blocks_attempts() {
        return g_occupancy_active_blocks_attempts.load(std::memory_order_relaxed);
    }

    void fail_get_device_count_after(int n) {
        g_get_device_count_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_get_device_count_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_get_device_count() {
        g_get_device_count_fail_from.store(-1, std::memory_order_relaxed);
        g_get_device_count_attempts.store(0, std::memory_order_relaxed);
    }

    int get_device_count_attempts() {
        return g_get_device_count_attempts.load(std::memory_order_relaxed);
    }

    void fail_get_device_after(int n) {
        g_get_device_fail_from.store(n < 0 ? 0 : n, std::memory_order_relaxed);
        g_get_device_attempts.store(0, std::memory_order_relaxed);
    }

    void stop_failing_get_device() {
        g_get_device_fail_from.store(-1, std::memory_order_relaxed);
        g_get_device_attempts.store(0, std::memory_order_relaxed);
    }

    int get_device_attempts() {
        return g_get_device_attempts.load(std::memory_order_relaxed);
    }

    int graph_destroy_attempts() {
        return g_graph_destroy_attempts.load(std::memory_order_relaxed);
    }

    void reset_graph_destroy_attempts() {
        g_graph_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    int device_properties_attempts() {
        return g_device_properties_attempts;
    }

    void reset_device_properties_attempts() {
        g_device_properties_attempts = 0;
    }

    int null_memcpy_attempts() {
        return g_null_memcpy_attempts.load(std::memory_order_relaxed);
    }

    void reset_null_memcpy_attempts() {
        g_null_memcpy_attempts.store(0, std::memory_order_relaxed);
    }

    int cublas_create_attempts() {
        return g_cublas_create_attempts.load(std::memory_order_relaxed);
    }

    int cublas_destroy_attempts() {
        return g_cublas_destroy_attempts.load(std::memory_order_relaxed);
    }

    void reset_cublas_attempts() {
        g_cublas_create_attempts.store(0, std::memory_order_relaxed);
        g_cublas_destroy_attempts.store(0, std::memory_order_relaxed);
    }

    int nccl_group_depth() {
#if NOVA_NCCL_ENABLED
        return g_nccl_group_depth;
#else
        return 0;
#endif
    }

    int nccl_collectives_outside_group() {
#if NOVA_NCCL_ENABLED
        return g_nccl_collectives_outside_group.load(std::memory_order_relaxed);
#else
        return 0;
#endif
    }

    void reset_nccl_group_counters() {
#if NOVA_NCCL_ENABLED
        g_nccl_group_depth = 0;
        g_nccl_collectives_outside_group.store(0, std::memory_order_relaxed);
#endif
    }

    void set_poison_allocations(bool armed) {
        g_poison_allocations = armed;
    }

    void set_spmv_output_check(bool armed) {
        g_spmv_output_check_armed = armed;
    }

    void reset_spmv_output_check() {
        g_spmv_output_check_armed = false;
        g_spmv_output_checks = 0;
        g_spmv_output_violations = 0;
        g_spmv_output_elements = 0;
    }

    int spmv_output_checks() {
        return g_spmv_output_checks;
    }

    int spmv_output_violations() {
        return g_spmv_output_violations;
    }

    int64_t spmv_output_elements() {
        return g_spmv_output_elements;
    }

}  // namespace cuda_test
