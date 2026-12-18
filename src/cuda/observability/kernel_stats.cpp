#include "cuda/observability/kernel_stats.h"

#include "cuda/device/error.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cuda::observability {

    void KernelStatsCollector::record_kernel(const char* name, cudaEvent_t start, cudaEvent_t end, size_t blocks, size_t threads_per_block) {
        float elapsed_us = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_us, start, end));
        elapsed_us *= 1000.0;

        bool found = false;
        for (auto& stat : stats_) {
            if (stat.kernel_name == name) {
                found = true;
                stat.invocations++;
                stat.total_time_us += elapsed_us;
                // A launcher-created entry starts at 0 (see record_launch). The first
                // timed invocation must seed the minimum rather than be clamped by it.
                if (stat.invocations == 1) {
                    stat.min_time_us = elapsed_us;
                    stat.max_time_us = elapsed_us;
                } else {
                    stat.min_time_us = std::min(stat.min_time_us, static_cast<double>(elapsed_us));
                }
                stat.max_time_us = std::max(stat.max_time_us, static_cast<double>(elapsed_us));
                stat.avg_time_us = stat.total_time_us / stat.invocations;
                stat.blocks_launched += blocks;
                stat.threads_per_block = threads_per_block;
                break;
            }
        }

        if (!found) {
            KernelStats stat;
            stat.kernel_name = name;
            stat.invocations = 1;
            stat.total_time_us = elapsed_us;
            stat.min_time_us = elapsed_us;
            stat.max_time_us = elapsed_us;
            stat.avg_time_us = elapsed_us;
            stat.blocks_launched = blocks;
            stat.threads_per_block = threads_per_block;
            stats_.push_back(stat);
        }
    }

    void KernelStatsCollector::record_launch(const char* name, size_t blocks, size_t threads_per_block) {
        bool found = false;
        for (auto& stat : stats_) {
            if (stat.kernel_name == name) {
                found = true;
                stat.blocks_launched += blocks;
                stat.threads_per_block = threads_per_block;
                break;
            }
        }

        if (!found) {
            KernelStats stat;
            stat.kernel_name = name;
            stat.invocations = 0;
            stat.blocks_launched = blocks;
            stat.threads_per_block = threads_per_block;
            // min_time_us defaults to DBL_MAX so the first recorded timing replaces
            // it. An entry created here has never been timed, so reporting DBL_MAX
            // leaked that sentinel to callers while max_time_us and avg_time_us in the
            // same struct reported 0. Nothing has been measured, so nothing is minimal.
            stat.min_time_us = 0.0;
            stats_.push_back(stat);
        }
    }

    KernelStats KernelStatsCollector::get_stats(const char* name) const {
        for (const auto& stat : stats_) {
            if (stat.kernel_name == name) {
                return stat;
            }
        }
        // Same sentinel, same reasoning as record_launch() above: the default struct carries
        // min_time_us = DBL_MAX so the first timing replaces it, and returning that default verbatim
        // handed the caller a record with a minimum of 1.797e308 beside max_time_us == 0 and
        // invocations == 0. Nothing was measured for this name, so nothing is minimal.
        KernelStats unknown;
        unknown.min_time_us = 0.0;
        return unknown;
    }

    ScopedKernelTiming::ScopedKernelTiming(const char* name, KernelStatsCollector& collector, size_t blocks, size_t threads_per_block)
        : name_(name),
          collector_(collector),
          blocks_(blocks),
          threads_per_block_(threads_per_block) {
        // The destructor does not run when a constructor throws, so an event taken before the
        // failure has no owner: failing the second create left the first alive (measured, one
        // event). The members start null, so releasing only what was actually created is safe.
        try {
            CUDA_CHECK(cudaEventCreate(&start_));
            CUDA_CHECK(cudaEventCreate(&end_));
            CUDA_CHECK(cudaEventRecord(start_, collector.stream()));
        } catch (...) {
            if (start_ != nullptr) {
                cudaEventDestroy(start_);
                start_ = nullptr;
            }
            if (end_ != nullptr) {
                cudaEventDestroy(end_);
                end_ = nullptr;
            }
            throw;
        }
    }

    ScopedKernelTiming::~ScopedKernelTiming() noexcept {
        // Not using CUDA_CHECK here: throwing in a destructor is undefined
        // behavior (C++11 destructors default to noexcept). Event cleanup
        // failures are non-critical during teardown.
        cudaEventRecord(end_, collector_.stream());
        cudaStreamSynchronize(collector_.stream());
        // record_kernel() is the exception: it throws from its own CUDA_CHECK on
        // cudaEventElapsedTime, so the clean-up above being throw-free was not enough on its own.
        try {
            collector_.record_kernel(name_, start_, end_, blocks_, threads_per_block_);
        } catch (...) {
            // Same reasoning as above: one lost timing sample must not terminate the process.
        }
        cudaEventDestroy(start_);
        cudaEventDestroy(end_);
    }

    OccupancyMetrics measure_occupancy(const void* kernel_func, size_t dynamic_smem_bytes, int device) {
        OccupancyMetrics metrics {};

        if (!kernel_func) {
            return metrics;
        }

        int old_device;
        CUDA_CHECK(cudaGetDevice(&old_device));
        if (device >= 0) {
            CUDA_CHECK(cudaSetDevice(device));
        }

        // The device every query below describes: the one asked for, or the caller's current one
        // when `device` is negative. That negative form is supported on purpose -- the switch above
        // is conditional on `device >= 0` -- but the property lookup below used the raw parameter,
        // so with device == -1 cudaGetDeviceProperties failed, the whole theoretical-occupancy
        // branch was skipped, and the result mixed a measured active_blocks_per_sm with a
        // theoretical_occupancy of exactly 0. Measured with a real kernel: active = 8,
        // theoretical = 0.0000, which is not a value a running kernel can have.
        const int query_device = (device >= 0) ? device : old_device;

        int active_blocks_per_sm = 0;
        size_t dynamic_smem = dynamic_smem_bytes;

        cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm, kernel_func, 256, dynamic_smem);

        if (err == cudaSuccess) {
            metrics.active_blocks_per_sm = static_cast<size_t>(active_blocks_per_sm);
        }

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, query_device) == cudaSuccess) {
            int block_size = 256;
            err = cudaOccupancyMaxPotentialBlockSize(&block_size, &active_blocks_per_sm, kernel_func, dynamic_smem, block_size);

            if (err == cudaSuccess) {
                metrics.max_blocks_per_sm = static_cast<size_t>(active_blocks_per_sm);
                int threads_per_block = block_size;
                int max_blocks;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel_func, threads_per_block, dynamic_smem));

                int max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
                int threads_per_block_for_occupancy = threads_per_block * max_blocks;
                metrics.theoretical_occupancy = static_cast<double>(threads_per_block_for_occupancy) / max_threads_per_sm;
            }
        }

        CUDA_CHECK(cudaSetDevice(old_device));
        return metrics;
    }

}  // namespace cuda::observability
