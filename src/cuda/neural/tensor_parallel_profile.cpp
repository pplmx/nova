/**
 * @file tensor_parallel_profile.cpp
 * @brief Memory profiling implementation
 */

#include "cuda/neural/tensor_parallel_profile.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::neural {

    namespace {

        void require_positive(const char* function, const char* name, int value) {
            if (value <= 0) {
                throw std::invalid_argument(std::string("TensorParallelProfiler::") + function + ": " + name + " must be positive, got " + std::to_string(value));
            }
        }

        size_t checked_mul(const char* function, const char* what, size_t a, size_t b) {
            if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
                throw std::invalid_argument(std::string("TensorParallelProfiler::") + function + ": " + what + " overflows size_t");
            }
            return a * b;
        }

        size_t checked_add(const char* function, const char* what, size_t a, size_t b) {
            if (a > std::numeric_limits<size_t>::max() - b) {
                throw std::invalid_argument(std::string("TensorParallelProfiler::") + function + ": " + what + " overflows size_t");
            }
            return a + b;
        }

    }  // namespace

    TensorParallelProfile TensorParallelProfiler::profile(int batch, int seq, int hidden_dim, int tp_degree) {
        require_positive("profile", "batch", batch);
        require_positive("profile", "seq", seq);
        require_positive("profile", "hidden_dim", hidden_dim);
        require_positive("profile", "tp_degree", tp_degree);
        constexpr size_t BYTES_PER_FLOAT = sizeof(float);
        const size_t h = static_cast<size_t>(hidden_dim);
        const size_t tp = static_cast<size_t>(tp_degree);
        const size_t h2 = checked_mul("profile", "hidden_dim * hidden_dim", h, h);

        const size_t qkv_elements = checked_mul("profile", "qkv elements", h2, 3);
        const size_t qkv_weight = checked_mul("profile", "qkv weight bytes", qkv_elements, BYTES_PER_FLOAT) / tp;

        const size_t mlp_elements = checked_mul("profile", "mlp elements", h2, 8);
        const size_t mlp_weight = checked_mul("profile", "mlp weight bytes", mlp_elements, BYTES_PER_FLOAT) / tp;

        const size_t batch_seq = checked_mul("profile", "batch * seq", static_cast<size_t>(batch), static_cast<size_t>(seq));
        const size_t activation_elements = checked_mul("profile", "batch * seq * hidden_dim", batch_seq, h);
        const size_t activation = checked_mul("profile", "activation bytes", activation_elements, BYTES_PER_FLOAT);

        const size_t gradient = checked_mul("profile", "gradient bytes", activation, 2);

        const size_t weight_shard = checked_add("profile", "weight shard bytes", qkv_weight, mlp_weight);
        const size_t total = checked_add("profile", "total bytes", checked_add("profile", "working set bytes", weight_shard, activation), gradient);

        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
            (void)cudaGetLastError();
            // Pure sizing computation: fall back to assuming the requested
            // degree is satisfiable instead of failing without a live device.
            device_count = tp_degree;
        }
        int max_tp = std::min(tp_degree, device_count);

        return TensorParallelProfile {
            .weight_shard_bytes = weight_shard, .activation_bytes = activation, .gradient_bytes = gradient, .total_bytes = total, .max_tp_degree = max_tp};
    }

    int TensorParallelProfiler::recommend_tp_degree(int batch, int seq, int hidden_dim) {
        require_positive("recommend_tp_degree", "batch", batch);
        require_positive("recommend_tp_degree", "seq", seq);
        require_positive("recommend_tp_degree", "hidden_dim", hidden_dim);
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
            (void)cudaGetLastError();
            // Device count unavailable: conservatively assume a single device.
            return 1;
        }

        if (device_count <= 1) {
            return 1;
        }

        int current_device = 0;
        if (cudaGetDevice(&current_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 1;
        }
        size_t total_memory = available_memory(current_device);
        constexpr size_t SAFETY_MARGIN = 2;
        size_t usable_memory = total_memory / SAFETY_MARGIN;

        for (int tp = device_count; tp >= 1; --tp) {
            auto prof = profile(batch, seq, hidden_dim, tp);
            if (prof.total_bytes <= usable_memory) {
                return tp;
            }
        }

        return 1;
    }

    size_t TensorParallelProfiler::available_memory(int device) {
        int previous_device = -1;
        if (cudaGetDevice(&previous_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        struct DeviceGuard {
            int device;
            ~DeviceGuard() { (void)cudaSetDevice(device); }
        } guard {previous_device};

        if (cudaSetDevice(device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        return free_mem;
    }

    size_t TensorParallelProfiler::peak_memory_usage() {
        size_t free_mem = 0;
        size_t total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }

        // CUDA exposes no high-water mark; report current usage (total - free).
        return (total_mem > free_mem) ? (total_mem - free_mem) : 0;
    }

    int TensorParallelProfiler::max_tp_for_budget(int hidden_dim, size_t memory_budget_bytes) {
        require_positive("max_tp_for_budget", "hidden_dim", hidden_dim);
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
            (void)cudaGetLastError();
            // Device count unavailable: conservatively assume a single device.
            return 1;
        }

        for (int tp = device_count; tp >= 1; --tp) {
            const size_t required = estimate_memory_per_gpu(hidden_dim, tp);
            if (required != 0 && required <= memory_budget_bytes) {
                return tp;
            }
        }

        return 1;
    }

}  // namespace cuda::neural
