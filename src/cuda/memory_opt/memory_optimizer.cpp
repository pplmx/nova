#include <stdexcept>
#include <string>
#include <utility>
#include "cuda/memory_opt/memory_optimizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>

#if NOVA_USE_ZSTD
#include <zstd.h>
#elif NOVA_USE_LZ4
#include <lz4.h>
#include <lz4hc.h>
#endif

namespace cuda::memory_opt {

    namespace {

        /// Marks a writer as pending while it acquires the exclusive lock. It is
        /// declared before the lock so the lock is released before the marker clears.
        struct PendingWriter {
            std::atomic<int>& count;
            explicit PendingWriter(std::atomic<int>& pending)
                : count(pending) {
                count.fetch_add(1, std::memory_order_acq_rel);
            }
            ~PendingWriter() { count.fetch_sub(1, std::memory_order_acq_rel); }
        };

    }  // namespace

    CheckpointCompressor::CheckpointCompressor()
        : config_(),
          compression_ratio_(1.0f),
          total_original_bytes_(0),
          total_compressed_bytes_(0) {}

    CheckpointCompressor& CheckpointCompressor::instance() {
        static CheckpointCompressor compressor;
        return compressor;
    }

    void CheckpointCompressor::set_config(const CompressionConfig& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }

    CompressionConfig CheckpointCompressor::get_config() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_;
    }

    size_t CheckpointCompressor::compress(const void* input, size_t input_size, void* output, size_t output_capacity) {
        // Snapshot the configuration so a concurrent set_config() cannot race these reads.
        CompressionConfig config;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            config = config_;
        }

        // Report bytes written, or 0 when output cannot hold the result; update counters only
        // after a successful write.
        const auto record = [this, input_size](size_t written) {
            std::lock_guard<std::mutex> lock(mutex_);
            total_original_bytes_ += input_size;
            total_compressed_bytes_ += written;
            compression_ratio_ = total_compressed_bytes_ > 0 ? static_cast<float>(total_original_bytes_) / total_compressed_bytes_ : 1.0f;
        };

        if (!config.enable_compression || input_size < config.min_size_for_compression) {
            if (input_size > output_capacity) {
                return 0;
            }
            memcpy(output, input, input_size);
            record(input_size);
            return input_size;
        }

        size_t compressed_size = 0;

#if NOVA_USE_ZSTD
        compressed_size = ZSTD_compress(output, output_capacity, input, input_size, config.compression_level);
        if (ZSTD_isError(compressed_size)) {
            // Codec did not fit; fall back to a copy if it fits, otherwise refuse.
            if (input_size > output_capacity) {
                return 0;
            }
            memcpy(output, input, input_size);
            compressed_size = input_size;
        }
#elif NOVA_USE_LZ4
        const int lz4_size = LZ4_compress_default(static_cast<const char*>(input), static_cast<char*>(output), static_cast<int>(input_size), static_cast<int>(output_capacity));
        if (lz4_size == 0) {
            if (input_size > output_capacity) {
                return 0;
            }
            memcpy(output, input, input_size);
            compressed_size = input_size;
        } else {
            compressed_size = static_cast<size_t>(lz4_size);
        }
#else
        // No codec compiled in: copy verbatim, or return 0 if it does not fit.
        if (input_size > output_capacity) {
            return 0;
        }
        memcpy(output, input, input_size);
        compressed_size = input_size;
#endif

        record(compressed_size);
        return compressed_size;
    }

    size_t CheckpointCompressor::decompress(const void* input, size_t input_size, void* output, size_t output_capacity) {
#if NOVA_USE_ZSTD
        size_t decompressed_size = ZSTD_decompress(output, output_capacity, input, input_size);
        if (ZSTD_isError(decompressed_size)) {
            memcpy(output, input, std::min(input_size, output_capacity));
            return std::min(input_size, output_capacity);
        }
        return decompressed_size;
#elif NOVA_USE_LZ4
        int decompressed_size = LZ4_decompress_safe(static_cast<const char*>(input), static_cast<char*>(output), static_cast<int>(input_size), static_cast<int>(output_capacity));
        if (decompressed_size < 0) {
            memcpy(output, input, std::min(input_size, output_capacity));
            return std::min(input_size, output_capacity);
        }
        return decompressed_size;
#else
        memcpy(output, input, std::min(input_size, output_capacity));
        return std::min(input_size, output_capacity);
#endif
    }

    float CheckpointCompressor::get_average_compression_ratio() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return compression_ratio_;
    }

    size_t CheckpointCompressor::get_total_original_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_original_bytes_;
    }

    GradientAccumulator::GradientAccumulator(int max_accumulation_steps)
        : max_accumulation_steps_(max_accumulation_steps),
          accumulated_gradients_(0) {
        // Require at least 1 step; 0 would make is_ready_to_apply() true immediately.
        if (max_accumulation_steps < 1) {
            throw ::std::invalid_argument("GradientAccumulator: max_accumulation_steps must be at least 1, got " + ::std::to_string(max_accumulation_steps));
        }
    }

    GradientAccumulator::~GradientAccumulator() {}

    void GradientAccumulator::add_gradient(int step, const float* gradient, size_t size) {
        // Every microbatch's gradient is summed; `step` is recorded for readiness checks only.
        current_step_ = step;

        // Replace the buffer when the gradient width changes.
        if (accumulated_gradients_.size() != size) {
            accumulated_gradients_.assign(size, 0.0f);
        }

        for (size_t i = 0; i < size; ++i) {
            accumulated_gradients_[i] += gradient[i];
        }

        // Mark gradients present even for the first call at step 0.
        has_gradients_ = true;
    }

    void GradientAccumulator::get_accumulated_gradient(float* output) {
        if (!has_gradients_) {
            return;
        }
        memcpy(output, accumulated_gradients_.data(), accumulated_gradients_.size() * sizeof(float));
    }

    void GradientAccumulator::reset() {
        current_step_ = 0;
        has_gradients_ = false;
        accumulated_gradients_.clear();
    }

    bool GradientAccumulator::is_ready_to_apply() const {
        return has_gradients_ && current_step_ >= max_accumulation_steps_ - 1;
    }

    MemoryDefragmenter::MemoryDefragmenter(int device_id)
        : device_id_(device_id) {}

    void MemoryDefragmenter::register_allocation(void* ptr, size_t size) {
        PendingWriter pending {waiting_writers_};
        std::unique_lock<std::shared_mutex> lock(mutex_);
        MemoryBlock block;
        block.ptr = ptr;
        block.size = size;
        block.in_use = true;
        block.device_id = device_id_;
        blocks_.push_back(block);
    }

    void MemoryDefragmenter::unregister_allocation(void* ptr) {
        PendingWriter pending {waiting_writers_};
        std::unique_lock<std::shared_mutex> lock(mutex_);
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->ptr == ptr) {
                blocks_.erase(it);
                break;
            }
        }
    }

    void MemoryDefragmenter::defragment() {
        // Copy block list and callback under mutex_ and invoke the callback unlocked to avoid
        // deadlock; write results back under the lock, skipping blocks unregistered meanwhile.
        std::vector<MemoryBlock> snapshot;
        ReallocateCallback callback;
        {
            PendingWriter pending {waiting_writers_};
            std::unique_lock<std::shared_mutex> lock(mutex_);
            snapshot = blocks_;
            callback = reallocate_callback_;
        }

        if (!callback) {
            return;
        }

        std::sort(snapshot.begin(), snapshot.end(), [](const MemoryBlock& a, const MemoryBlock& b) { return reinterpret_cast<size_t>(a.ptr) < reinterpret_cast<size_t>(b.ptr); });

        std::vector<std::pair<void*, MemoryBlock>> results;
        results.reserve(snapshot.size());
        for (const auto& block : snapshot) {
            if (!block.in_use) {
                continue;
            }

            void* new_ptr = block.ptr;
            size_t new_size = block.size;
            callback(block.ptr, block.size, new_ptr, new_size);

            MemoryBlock updated = block;
            updated.ptr = new_ptr;
            updated.size = new_size;
            results.emplace_back(block.ptr, updated);
        }

        PendingWriter pending {waiting_writers_};
        std::unique_lock<std::shared_mutex> lock(mutex_);
        // Resolve every target against the pre-update block list before changing any
        // pointer; otherwise one updated pointer can alias another block's original one.
        std::vector<size_t> target_indices;
        target_indices.reserve(results.size());
        for (const auto& [original_ptr, updated] : results) {
            (void)updated;
            size_t target = blocks_.size();
            for (size_t i = 0; i < blocks_.size(); ++i) {
                if (blocks_[i].ptr == original_ptr) {
                    target = i;
                    break;
                }
            }
            target_indices.push_back(target);
        }
        for (size_t i = 0; i < results.size(); ++i) {
            if (target_indices[i] < blocks_.size()) {
                blocks_[target_indices[i]] = results[i].second;
            }
        }
    }

    /// Gaps between registered blocks in address order; only space between blocks is fragmentation.
    std::vector<size_t> MemoryDefragmenter::free_gaps_locked() const {
        std::vector<std::pair<size_t, size_t>> ranges;
        ranges.reserve(blocks_.size());
        for (const auto& block : blocks_) {
            const auto start = reinterpret_cast<size_t>(block.ptr);
            ranges.emplace_back(start, start + block.size);
        }
        std::sort(ranges.begin(), ranges.end());

        std::vector<size_t> gaps;
        if (ranges.empty()) {
            return gaps;
        }
        size_t prev_end = ranges.front().second;
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first > prev_end) {
                gaps.push_back(ranges[i].first - prev_end);
            }
            prev_end = std::max(prev_end, ranges[i].second);
        }
        return gaps;
    }

    size_t MemoryDefragmenter::get_total_fragmentation() const {
        std::shared_lock<std::shared_mutex> lock(mutex_, std::defer_lock);
        while (waiting_writers_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        lock.lock();
        size_t total = 0;
        for (const size_t gap : free_gaps_locked()) {
            total += gap;
        }
        return total;
    }

    size_t MemoryDefragmenter::get_largest_free_block() const {
        std::shared_lock<std::shared_mutex> lock(mutex_, std::defer_lock);
        while (waiting_writers_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        lock.lock();
        size_t largest = 0;
        for (const size_t gap : free_gaps_locked()) {
            largest = std::max(largest, gap);
        }
        return largest;
    }

    int MemoryDefragmenter::get_fragment_count() const {
        std::shared_lock<std::shared_mutex> lock(mutex_, std::defer_lock);
        while (waiting_writers_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        lock.lock();
        return static_cast<int>(free_gaps_locked().size());
    }

    void MemoryDefragmenter::set_reallocate_callback(ReallocateCallback callback) {
        PendingWriter pending {waiting_writers_};
        std::unique_lock<std::shared_mutex> lock(mutex_);
        reallocate_callback_ = callback;
    }

    MemoryOptimizationManager& MemoryOptimizationManager::instance() {
        static MemoryOptimizationManager manager;
        return manager;
    }

    void MemoryOptimizationManager::enable_checkpoint_compression(bool enable) {
        std::lock_guard<std::mutex> lock(mutex_);
        compression_enabled_ = enable;
    }

    void MemoryOptimizationManager::set_gradient_accumulation_steps(int steps) {
        if (steps <= 0) {
            throw ::std::invalid_argument("MemoryOptimizationManager::set_gradient_accumulation_steps: steps must be positive, got " + ::std::to_string(steps));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        gradient_accumulation_steps_ = steps;
    }

    void MemoryOptimizationManager::enable_defragmentation(bool enable) {
        std::lock_guard<std::mutex> lock(mutex_);
        defragmentation_enabled_ = enable;
    }

    void MemoryOptimizationManager::record_checkpoint_size(size_t original, size_t compressed) {
        std::lock_guard<std::mutex> lock(mutex_);
        total_original_bytes_ += original;
        total_compressed_bytes_ += compressed;
    }

    void MemoryOptimizationManager::record_defragmentation() {
        std::lock_guard<std::mutex> lock(mutex_);
        num_defragmentations_++;
    }

    MemoryOptimizationStats MemoryOptimizationManager::get_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        MemoryOptimizationStats stats;
        stats.compressed_bytes = total_compressed_bytes_;
        stats.original_bytes = total_original_bytes_;
        // Guard the denominator so an empty compressed total does not produce inf.
        stats.compression_ratio = total_compressed_bytes_ > 0 ? static_cast<float>(total_original_bytes_) / static_cast<float>(total_compressed_bytes_) : 1.0f;
        stats.gradient_accumulation_buffers = gradient_accumulation_steps_;
        stats.total_fragmentation = 0;
        stats.num_allocations = 0;
        stats.num_defragmentations = num_defragmentations_;
        // Report the stored configuration flags.
        stats.compression_enabled = compression_enabled_;
        stats.defragmentation_enabled = defragmentation_enabled_;
        return stats;
    }

    void MemoryOptimizationManager::reset_stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        total_compressed_bytes_ = 0;
        total_original_bytes_ = 0;
        num_defragmentations_ = 0;
    }

    AdaptiveMemoryPoolTuner::AdaptiveMemoryPoolTuner()
        : config_(),
          adaptive_enabled_(true),
          current_usage_(0),
          peak_usage_(0),
          num_failures_(0),
          total_allocations_(0),
          total_deallocations_(0) {}

    AdaptiveMemoryPoolTuner& AdaptiveMemoryPoolTuner::instance() {
        static AdaptiveMemoryPoolTuner tuner;
        return tuner;
    }

    void AdaptiveMemoryPoolTuner::set_config(const PoolTuningConfig& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }

    PoolTuningConfig AdaptiveMemoryPoolTuner::get_config() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_;
    }

    void AdaptiveMemoryPoolTuner::record_allocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        total_allocations_++;
        if (bytes > std::numeric_limits<size_t>::max() - current_usage_) {
            current_usage_ = std::numeric_limits<size_t>::max();
        } else {
            current_usage_ += bytes;
        }
        peak_usage_ = std::max(peak_usage_, current_usage_);
        allocation_samples_.push_back(bytes);

        const size_t sample_limit = config_.samples_for_adaptation > 0 ? static_cast<size_t>(config_.samples_for_adaptation) : 1;
        while (allocation_samples_.size() > sample_limit) {
            allocation_samples_.erase(allocation_samples_.begin());
        }
    }

    void AdaptiveMemoryPoolTuner::record_deallocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        total_deallocations_++;
        current_usage_ = current_usage_ > bytes ? current_usage_ - bytes : 0;
    }

    void AdaptiveMemoryPoolTuner::record_allocation_failure() {
        std::lock_guard<std::mutex> lock(mutex_);
        num_failures_++;
    }

    size_t AdaptiveMemoryPoolTuner::suggest_pool_size() const {
        std::lock_guard<std::mutex> lock(mutex_);

        if (!adaptive_enabled_) {
            return config_.initial_pool_size;
        }

        size_t suggested = config_.initial_pool_size;

        if (!allocation_samples_.empty()) {
            long double sum = 0.0L;
            for (const size_t sample : allocation_samples_) {
                sum += static_cast<long double>(sample);
            }
            const long double average = sum / static_cast<long double>(allocation_samples_.size());
            const long double effective_samples = static_cast<long double>(std::max(1, config_.samples_for_adaptation));
            const long double target = average * effective_samples * 1.2L;
            if (!std::isfinite(target) || target >= static_cast<long double>(config_.max_pool_size)) {
                suggested = config_.max_pool_size;
            } else if (target <= 0.0L) {
                suggested = 0;
            } else {
                suggested = static_cast<size_t>(target);
            }
        }

        const size_t doubled_peak = peak_usage_ > std::numeric_limits<size_t>::max() / 2 ? std::numeric_limits<size_t>::max() : peak_usage_ * 2;
        suggested = std::max(suggested, doubled_peak);
        suggested = std::min(suggested, config_.max_pool_size);

        return suggested;
    }

    bool AdaptiveMemoryPoolTuner::should_grow() const {
        std::lock_guard<std::mutex> lock(mutex_);

        if (!adaptive_enabled_) {
            return false;
        }
        if (num_failures_ > 0) {
            return true;
        }

        // Guard the divisor; initial_pool_size is public and may be 0.
        if (config_.initial_pool_size == 0) {
            return false;
        }
        float utilization = static_cast<float>(current_usage_) / config_.initial_pool_size;
        return utilization > 0.8f;
    }

    bool AdaptiveMemoryPoolTuner::should_shrink() const {
        std::lock_guard<std::mutex> lock(mutex_);

        if (!adaptive_enabled_) {
            return false;
        }
        if (total_allocations_ < 10) {
            return false;
        }

        if (config_.initial_pool_size == 0) {
            return false;
        }
        float utilization = static_cast<float>(current_usage_) / config_.initial_pool_size;
        return utilization < config_.shrink_threshold;
    }

    void AdaptiveMemoryPoolTuner::enable_adaptive_tuning() {
        std::lock_guard<std::mutex> lock(mutex_);
        adaptive_enabled_ = true;
    }

    void AdaptiveMemoryPoolTuner::disable_adaptive_tuning() {
        std::lock_guard<std::mutex> lock(mutex_);
        adaptive_enabled_ = false;
    }

    bool AdaptiveMemoryPoolTuner::is_adaptive_enabled() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return adaptive_enabled_;
    }

    WorkloadProfile AdaptiveMemoryPoolTuner::detect_workload_profile() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return detect_workload_profile_locked();
    }

    // Caller must hold mutex_; separate so get_stats() can reuse it without recursive locking.
    WorkloadProfile AdaptiveMemoryPoolTuner::detect_workload_profile_locked() const {
        if (allocation_samples_.empty()) {
            return WorkloadProfile::Training;
        }

        float avg_size = static_cast<float>(std::accumulate(allocation_samples_.begin(), allocation_samples_.end(), 0ULL)) / allocation_samples_.size();

        if (avg_size > 100 * 1024 * 1024) {
            return WorkloadProfile::LargeBatch;
        } else if (avg_size < 10 * 1024 * 1024) {
            return WorkloadProfile::Inference;
        } else {
            return WorkloadProfile::SmallBatch;
        }
    }

    void AdaptiveMemoryPoolTuner::set_workload_profile(WorkloadProfile profile) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_.profile = profile;

        switch (profile) {
            case WorkloadProfile::SmallBatch:
                config_.initial_pool_size = 256 * 1024 * 1024;
                break;
            case WorkloadProfile::LargeBatch:
                config_.initial_pool_size = 1024 * 1024 * 1024;
                break;
            case WorkloadProfile::Inference:
                config_.initial_pool_size = 128 * 1024 * 1024;
                break;
            case WorkloadProfile::Training:
            default:
                config_.initial_pool_size = 512 * 1024 * 1024;
                break;
        }
    }

    AdaptiveMemoryPoolTuner::TuningStats AdaptiveMemoryPoolTuner::get_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);

        TuningStats stats;
        stats.total_allocations = total_allocations_;
        stats.total_deallocations = total_deallocations_;
        stats.peak_usage = peak_usage_;
        stats.current_usage = current_usage_;
        stats.num_failures = num_failures_;
        stats.detected_profile = detect_workload_profile_locked();
        stats.average_allocation_size = 0.0f;

        if (!allocation_samples_.empty()) {
            stats.average_allocation_size = static_cast<float>(std::accumulate(allocation_samples_.begin(), allocation_samples_.end(), 0ULL)) / allocation_samples_.size();
        }

        return stats;
    }

    void AdaptiveMemoryPoolTuner::reset_stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        allocation_samples_.clear();
        deallocation_samples_.clear();
        current_usage_ = 0;
        peak_usage_ = 0;
        num_failures_ = 0;
        total_allocations_ = 0;
        total_deallocations_ = 0;
    }

}  // namespace cuda::memory_opt
