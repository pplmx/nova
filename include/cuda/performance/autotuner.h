#pragma once

#include <limits>

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <optional>
#include <functional>
#include <fstream>
#include <mutex>
#include <utility>

#include "cuda/device/error.h"

namespace cuda::performance {

    struct AutotuneConfig {
        int device_id = 0;
        std::string kernel_name;
        std::vector<int> block_sizes {64, 128, 256, 512, 1024};
        std::vector<int> grid_sizes {1, 2, 4, 8, 16, 32, 64, 128, 256};
        int warmup_iterations = 10;
        int measure_iterations = 100;
        float max_time_ms = 1000.0f;
        std::string config_path = "autotune_config.json";
    };

    struct AutotuneResult {
        int optimal_block_size = 256;
        int optimal_grid_size = 64;
        float best_time_ms = 0.0f;
        float speedup_vs_default = 1.0f;
    };

    class Autotuner {
    public:
        explicit Autotuner(const AutotuneConfig& config);
        ~Autotuner();

        template <typename Func>
        AutotuneResult tune(Func kernel_func) {
            std::lock_guard<std::mutex> lock(mutex_);
            return tune_internal(kernel_func);
        }

        void set_block_sizes(const std::vector<int>& sizes);
        void set_grid_sizes(const std::vector<int>& sizes);
        void set_warmup_iterations(int iterations);
        void set_measure_iterations(int iterations);

        std::optional<AutotuneResult> load_cached_result(const std::string& kernel_name);
        void save_result(const std::string& kernel_name, const AutotuneResult& result);
        void save_all_results();

        static std::string get_default_config_path();

    private:
        template <typename Func>
        AutotuneResult tune_internal(Func kernel_func) {
            AutotuneResult best_result;

            // Require a non-empty search space and positive measurement count so the
            // loop always runs and does not return the max-float sentinel or NaN.
            if (config_.block_sizes.empty() || config_.grid_sizes.empty()) {
                throw std::invalid_argument(
                    "Autotuner: the search space needs at least one block size and one "
                    "grid size");
            }
            if (config_.measure_iterations <= 0) {
                throw std::invalid_argument("Autotuner: measure_iterations must be positive, got " + std::to_string(config_.measure_iterations));
            }

            best_result.best_time_ms = std::numeric_limits<float>::max();

            const auto tuning_start = std::chrono::steady_clock::now();
            const float budget_ms = config_.max_time_ms;
            const bool has_budget = budget_ms > 0.0f && std::isfinite(budget_ms);
            const auto elapsed_ms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tuning_start).count(); };
            bool measured_any = false;
            bool budget_exhausted = false;

            for (int block_size : config_.block_sizes) {
                if (budget_exhausted) {
                    break;
                }
                for (int grid_size : config_.grid_sizes) {
                    if (has_budget && measured_any && elapsed_ms() >= static_cast<double>(budget_ms)) {
                        budget_exhausted = true;
                        break;
                    }

                    for (int i = 0; i < config_.warmup_iterations; ++i) {
                        kernel_func(block_size, grid_size);
                    }

                    cudaEvent_t start = nullptr;
                    cudaEvent_t stop = nullptr;
                    struct EventGuard {
                        cudaEvent_t& start;
                        cudaEvent_t& stop;
                        ~EventGuard() noexcept {
                            if (start != nullptr) {
                                (void)cudaEventDestroy(start);
                            }
                            if (stop != nullptr) {
                                (void)cudaEventDestroy(stop);
                            }
                        }
                    } guard {start, stop};

                    CUDA_CHECK(cudaEventCreate(&start));
                    CUDA_CHECK(cudaEventCreate(&stop));

                    float total_time = 0.0f;
                    int measured = 0;
                    for (int i = 0; i < config_.measure_iterations; ++i) {
                        if (has_budget && measured > 0 && elapsed_ms() >= static_cast<double>(budget_ms)) {
                            break;
                        }
                        CUDA_CHECK(cudaEventRecord(start, nullptr));
                        kernel_func(block_size, grid_size);
                        CUDA_CHECK(cudaEventRecord(stop, nullptr));
                        CUDA_CHECK(cudaEventSynchronize(stop));

                        float elapsed = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
                        total_time += elapsed;
                        ++measured;
                    }

                    if (measured > 0) {
                        const float avg_time = total_time / static_cast<float>(measured);
                        if (avg_time < best_result.best_time_ms) {
                            best_result.best_time_ms = avg_time;
                            best_result.optimal_block_size = block_size;
                            best_result.optimal_grid_size = grid_size;
                        }
                        measured_any = true;
                    }

                    if (has_budget && elapsed_ms() >= static_cast<double>(budget_ms)) {
                        budget_exhausted = true;
                        break;
                    }
                }
            }

            return best_result;
        }

        std::string get_cache_key(const std::string& kernel_name);
        void load_cache();
        void persist_cache();

        AutotuneConfig config_;
        std::unordered_map<std::string, AutotuneResult> cached_results_;
        std::mutex mutex_;
        bool cache_loaded_ = false;
    };

    template <typename T>
    struct TunedParameters {
        T block_size;
        T grid_size;
        T shared_mem_bytes;
    };

    class AutotuneRegistry {
    public:
        static AutotuneRegistry& instance();

        void register_result(const std::string& kernel_name, int device_id, const AutotuneResult& result);
        std::optional<AutotuneResult> get_result(const std::string& kernel_name, int device_id);

        void save_to_file(const std::string& filepath);
        void load_from_file(const std::string& filepath);

        void clear();

    private:
        std::string make_key(const std::string& kernel_name, int device_id);

        std::unordered_map<std::string, AutotuneResult> results_;
        std::mutex mutex_;
    };

    template <typename Func>
    AutotuneResult autotune(const std::string& kernel_name, int device_id, Func&& func) {
        AutotuneConfig config;
        config.kernel_name = kernel_name;
        config.device_id = device_id;
        Autotuner tuner(config);
        return tuner.tune(std::forward<Func>(func));
    }

#define AUTOTUNE(kernel_name, device_id, func) cuda::performance::autotune((kernel_name), (device_id), (func))

}  // namespace cuda::performance
