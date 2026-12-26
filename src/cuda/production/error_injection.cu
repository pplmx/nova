#include "cuda/production/error_injection.h"
#include "cuda/device/error.h"

#include "cuda/memory/unique_ptr.h"
#include "cuda/stream/stream.h"
#include <string>
#include <thread>

namespace cuda::production {

    void ErrorInjector::inject_once(ErrorTarget target, cudaError_t error) {
        if (static_cast<size_t>(target) < 5) {
            std::lock_guard<std::mutex> lock(mutex_);
            configs_[static_cast<size_t>(target)].error = error;
            configs_[static_cast<size_t>(target)].always = false;
            configs_[static_cast<size_t>(target)].once = true;
            configs_[static_cast<size_t>(target)].fired.store(false, std::memory_order_relaxed);
            // One-shot mode uses the `once` flag, not probability 1.
            configs_[static_cast<size_t>(target)].probability = 0.0;
        }
    }

    void ErrorInjector::inject_always(ErrorTarget target, cudaError_t error) {
        if (static_cast<size_t>(target) < 5) {
            std::lock_guard<std::mutex> lock(mutex_);
            configs_[static_cast<size_t>(target)].error = error;
            configs_[static_cast<size_t>(target)].always = true;
            configs_[static_cast<size_t>(target)].once = false;
            configs_[static_cast<size_t>(target)].probability = 1.0;
        }
    }

    void ErrorInjector::inject_random(ErrorTarget target, cudaError_t error, double probability) {
        // Reject probabilities outside [0,1].
        if (!(probability >= 0.0 && probability <= 1.0)) {
            throw std::invalid_argument("ErrorInjector::inject_random: probability must be in [0,1], got " + std::to_string(probability));
        }
        if (static_cast<size_t>(target) < 5) {
            std::lock_guard<std::mutex> lock(mutex_);
            configs_[static_cast<size_t>(target)].error = error;
            configs_[static_cast<size_t>(target)].always = false;
            configs_[static_cast<size_t>(target)].once = false;
            configs_[static_cast<size_t>(target)].probability = probability;
        }
    }

    void ErrorInjector::disable() {
        enabled_.store(false, std::memory_order_relaxed);
    }

    void ErrorInjector::enable() {
        enabled_.store(true, std::memory_order_relaxed);
    }

    bool ErrorInjector::should_inject(ErrorTarget target) const {
        if (!enabled_.load(std::memory_order_relaxed)) {
            return false;
        }

        if (static_cast<size_t>(target) >= 5) {
            return false;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const auto& config = configs_[static_cast<size_t>(target)];

        bool inject = config.always;
        if (!inject && config.once) {
            inject = !config.fired.exchange(true, std::memory_order_relaxed);
        }
        if (!inject && config.probability > 0.0) {
            inject = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < config.probability;
        }
        if (inject) {
            // Record fired injections in the per-target counter.
            configs_[static_cast<size_t>(target)].count.fetch_add(1, std::memory_order_relaxed);
        }
        return inject;
    }

    cudaError_t ErrorInjector::get_error(ErrorTarget target) const {
        if (static_cast<size_t>(target) >= 5) {
            return cudaSuccess;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        return configs_[static_cast<size_t>(target)].error;
    }

    size_t ErrorInjector::injection_count(ErrorTarget target) const {
        if (static_cast<size_t>(target) >= 5) {
            return 0;
        }
        return configs_[static_cast<size_t>(target)].count.load(std::memory_order_relaxed);
    }

    size_t ErrorInjector::total_injection_count() const {
        size_t total = 0;
        for (int i = 0; i < 5; ++i) {
            total += configs_[i].count.load(std::memory_order_relaxed);
        }
        return total;
    }

    void ErrorInjector::increment_count(ErrorTarget target) {
        if (static_cast<size_t>(target) < 5) {
            configs_[static_cast<size_t>(target)].count.fetch_add(1);
        }
    }

    void ErrorInjector::reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& config : configs_) {
            config.error = cudaSuccess;
            config.always = false;
            config.once = false;
            config.fired.store(false, std::memory_order_relaxed);
            config.probability = 0.0;
            config.count.store(0, std::memory_order_relaxed);
        }
        enabled_.store(true, std::memory_order_relaxed);
    }

    ScopedErrorInjection::ScopedErrorInjection(ErrorInjector& injector, ErrorTarget target, cudaError_t error)
        : injector_(injector),
          target_(target) {
        // should_inject() already records the decision in the per-target counter.
        was_injected_ = injector.should_inject(target);
        if (was_injected_) {
            // Report the injected error at construction.
            throw ::cuda::device::CudaException(error, __FILE__, __LINE__);
        }
    }

    ScopedErrorInjection::~ScopedErrorInjection() {
        if (was_injected_) {
            // Destructor cannot throw; store the error for get_injected_error().
            injected_error_ = injector_.get_error(target_);
        }
    }

    cudaError_t ScopedErrorInjection::get_injected_error() const {
        return was_injected_ ? injected_error_ : cudaSuccess;
    }

    bool ScopedErrorInjection::was_injected() const {
        return was_injected_;
    }

    MemoryPressureTest::MemoryPressureTest(size_t limit_bytes)
        : limit_bytes_(limit_bytes) {}

    bool MemoryPressureTest::allocate(size_t bytes) const {
        // Check and reserve atomically so concurrent callers cannot over-commit.
        const size_t limit = limit_bytes_.load(std::memory_order_acquire);
        size_t current = used_bytes_.load(std::memory_order_relaxed);
        for (;;) {
            // A lowered limit can be below current usage; refuse rather than underflowing.
            if (current > limit || bytes > limit - current) {
                return false;
            }
            if (used_bytes_.compare_exchange_weak(current, current + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return true;
            }
            // compare_exchange_weak reloads `current` on failure; loop and retest.
        }
    }

    size_t MemoryPressureTest::remaining() const {
        const size_t limit = limit_bytes_.load(std::memory_order_acquire);
        const size_t current = used_bytes_.load(std::memory_order_relaxed);
        // Same guard as allocate() for a limit that was lowered under current usage.
        return (current >= limit) ? 0 : (limit - current);
    }

    bool MemoryPressureTest::is_under_pressure() const {
        const size_t limit = limit_bytes_.load(std::memory_order_acquire);
        const size_t current = used_bytes_.load(std::memory_order_relaxed);
        // Compute floor(limit * 9 / 10) without overflowing.
        const size_t threshold = (limit / 10) * 9 + ((limit % 10) * 9) / 10;
        return current >= threshold;
    }

    void MemoryPressureTest::set_limit(size_t bytes) {
        limit_bytes_.store(bytes, std::memory_order_release);
    }

    void MemoryPressureTest::release() {
        used_bytes_.store(0, std::memory_order_relaxed);
    }

    bool run_memory_pressure_test(const StressTestConfig& config) {
        MemoryPressureTest pressure(config.max_allocations * config.allocation_size);

        std::vector<void*> allocations;

        for (size_t i = 0; i < config.max_allocations; ++i) {
            if (pressure.is_under_pressure()) {
                break;
            }

            void* ptr = nullptr;
            cudaError_t err = cudaMalloc(&ptr, config.allocation_size);
            if (err == cudaSuccess && pressure.allocate(config.allocation_size)) {
                allocations.push_back(ptr);
            } else {
                if (ptr) {
                    CUDA_CHECK(cudaFree(ptr));
                }
            }
        }

        bool success = !allocations.empty();

        for (auto ptr : allocations) {
            CUDA_CHECK(cudaFree(ptr));
        }

        return success;
    }

    bool run_concurrent_stream_test(const StressTestConfig& config) {
        std::vector<cuda::stream::Stream> streams;
        streams.reserve(config.max_concurrent_streams);

        for (size_t i = 0; i < config.max_concurrent_streams; ++i) {
            streams.emplace_back();
        }

        // One RAII-owned buffer per stream releases on every exit path; unsigned char makes
        // the slot count equal to the byte count.
        std::vector<cuda::memory::unique_ptr<unsigned char>> d_data;
        d_data.reserve(streams.size());

        for (size_t i = 0; i < streams.size(); ++i) {
            d_data.emplace_back(config.allocation_size > 0 ? config.allocation_size : 1);
            CUDA_CHECK(cudaMemset(d_data.back().get(), 0, config.allocation_size));
        }

        for (auto& stream : streams) {
            stream.synchronize();
        }

        return true;
    }

}  // namespace cuda::production
