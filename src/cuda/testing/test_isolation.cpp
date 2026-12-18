#include "cuda/testing/test_isolation.h"
#include "cuda/performance/profiler.h"
#include "cuda/performance/autotuner.h"
#include "cuda/performance/nvblox_metrics.h"
#include "cuda/tools/timeline_visualizer.h"
#include "cuda/observability/timeline.h"
#include "cuda/error/timeout.hpp"
#include "cuda/error/degrade.hpp"
#include "cuda/async/stream_manager.h"
#include "cuda/device/error.h"
#include "cuda/testing/fp_determinism.h"
#include "cuda/testing/memory_safety.h"
#include "cuda/testing/layer_error_injection.h"
#include "cuda/memory_opt/memory_optimizer.h"

#include <cuda_runtime.h>
#include <cuda/distributed/common.h>
#include <map>
#include <vector>
#include <mutex>

namespace cuda::testing {

    namespace {

        /// Reached through accessors so function-local statics construct before use:
        /// registration objects in other translation units may run before this one.
        std::map<std::string, std::function<void()>>& singleton_registry() {
            static auto* registry = new std::map<std::string, std::function<void()>>();
            return *registry;
        }

        std::mutex& singleton_registry_mutex() {
            static auto* mutex = new std::mutex();
            return *mutex;
        }

    }  // namespace

    class CUDATestIsolationContext : public TestIsolationContext {
    public:
        void reset_cuda_context() override {
            // cudaDeviceReset is intentionally unchecked: it can fail if
            // the context is already invalid, but we want to proceed anyway
            cudaDeviceReset();
            CUDA_CHECK(cudaSetDevice(0));
        }

        void reset_singletons() override { reset_all_singletons(); }

        void synchronize() override { CUDA_CHECK(cudaDeviceSynchronize()); }

        bool is_isolated() const override { return true; }
    };

    std::unique_ptr<TestIsolationContext> TestIsolationContext::create() {
        return std::make_unique<CUDATestIsolationContext>();
    }

    void TestIsolationContext::reset_all() {
        cudaDeviceReset();
        CUDA_CHECK(cudaSetDevice(0));
    }

    void TestIsolationContext::execute_isolated(std::function<void()> fn) {
        auto context = create();
        // Reset singletons first: their resetters release CUDA handles before
        // cudaDeviceReset() destroys the context those handles belong to.
        context->reset_singletons();
        context->reset_cuda_context();

        fn();

        context->synchronize();
    }

    void register_singleton_resetter(const char* name, std::function<void()> resetter) {
        std::lock_guard<std::mutex> lock(singleton_registry_mutex());
        singleton_registry()[name] = std::move(resetter);
    }

    namespace {

        /// Registers singletons whose state must not survive between isolated tests.
        /// Further registrations belong next to each reset method's definition.
        struct SingletonRegistrations {
            SingletonRegistrations() {
                register_singleton_resetter("Profiler", [] { cuda::performance::Profiler::instance().reset(); });
                register_singleton_resetter("AutotuneRegistry", [] { cuda::performance::AutotuneRegistry::instance().clear(); });
                register_singleton_resetter("NVBloxMetricsCollector", [] { cuda::performance::NVBloxMetricsCollector::instance().reset(); });
                register_singleton_resetter("BandwidthAnalyzer", [] { cuda::tools::BandwidthAnalyzer::instance().clear(); });
                register_singleton_resetter("TimelineVisualizer", [] { cuda::tools::TimelineVisualizer::instance().clear(); });
                register_singleton_resetter("TimelineExporter", [] { cuda::observability::TimelineExporter::instance().clear(); });
                // Cached streams belong to the context; release before cudaDeviceReset().
                register_singleton_resetter("StreamManager", [] { cuda::async::global_stream_manager().release(); });
                register_singleton_resetter("timeout_manager", [] { nova::error::timeout_manager::instance().reset(); });
                register_singleton_resetter("degradation_manager", [] { nova::error::degradation_manager::instance().reset(); });
                // Owns per-device streams/events; release before cudaDeviceReset().
                register_singleton_resetter("MeshStreams", [] { cuda::distributed::MeshStreams::instance().reset(); });
                register_singleton_resetter("FPDeterminismControl", [] { cuda::testing::FPDeterminismControl::instance().reset(); });
                register_singleton_resetter("LayerAwareErrorInjector", [] { cuda::testing::LayerAwareErrorInjector::instance().reset_all(); });
                register_singleton_resetter("MemorySafetyValidator", [] {
                    auto& validator = cuda::testing::MemorySafetyValidator::instance();
                    validator.reset();
                    validator.enable();
                    validator.set_tool(cuda::testing::MemorySafetyTool::PoisonPattern);
                });
                register_singleton_resetter("MemoryOptimizationManager", [] {
                    auto& manager = cuda::memory_opt::MemoryOptimizationManager::instance();
                    manager.set_gradient_accumulation_steps(1);
                    manager.enable_checkpoint_compression(true);
                    manager.enable_defragmentation(true);
                    manager.reset_stats();
                });
                register_singleton_resetter("AdaptiveMemoryPoolTuner", [] {
                    auto& tuner = cuda::memory_opt::AdaptiveMemoryPoolTuner::instance();
                    tuner.set_config(cuda::memory_opt::PoolTuningConfig {});
                    tuner.enable_adaptive_tuning();
                    tuner.reset_stats();
                });
                register_singleton_resetter("CheckpointCompressor", [] { cuda::memory_opt::CheckpointCompressor::instance().set_config(cuda::memory_opt::CompressionConfig {}); });
            }
        } g_singleton_registrations;

    }  // namespace

    void reset_all_singletons() {
        // Copy callbacks and release the lock before running them, since resetters may
        // re-enter the registry and the mutex is non-recursive.
        std::vector<std::function<void()>> callbacks;
        {
            auto& registry = singleton_registry();
            std::lock_guard<std::mutex> lock(singleton_registry_mutex());
            callbacks.reserve(registry.size());
            for (auto& pair : registry) {
                if (pair.second) {
                    callbacks.push_back(pair.second);
                }
            }
        }

        for (auto& callback : callbacks) {
            callback();
        }
    }

    void unregister_singleton_resetter(const char* name) {
        std::lock_guard<std::mutex> lock(singleton_registry_mutex());
        singleton_registry().erase(name);
    }

    size_t registered_singleton_count() {
        std::lock_guard<std::mutex> lock(singleton_registry_mutex());
        return singleton_registry().size();
    }

    void reset_all_cuda_state() {
        // Intentionally unchecked: used during test teardown when the context
        // may already be invalid. Silent failure is acceptable here.
        cudaDeviceReset();
    }

    CUDAContextGuard::CUDAContextGuard()
        : device_(0) {
        CUDA_CHECK(cudaGetDevice(&device_));
    }

    CUDAContextGuard::~CUDAContextGuard() {
        // Destructor: cannot throw; restore the previous device during teardown.
        cudaSetDevice(device_);
    }

    void CUDAContextGuard::reset() {
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaError_t CUDAContextGuard::sync() const {
        // Returns the error code for the caller to handle.
        return cudaDeviceSynchronize();
    }

    namespace {
        /// The guard whose scope is currently open on this thread, or nullptr.
        ScopedTestIsolation*& active_guard() {
            thread_local ScopedTestIsolation* active = nullptr;
            return active;
        }
    }  // namespace

    ScopedTestIsolation::ScopedTestIsolation()
        : context_(TestIsolationContext::create()) {
        context_->reset_singletons();
        context_->reset_cuda_context();
        previous_ = active_guard();
        active_guard() = this;
    }

    ScopedTestIsolation::~ScopedTestIsolation() {
        // Destructors cannot throw; a synchronisation failure must not terminate the process.
        if (context_) {
            try {
                context_->synchronize();
            } catch (...) {}
        }
        if (active_guard() == this) {
            active_guard() = previous_;
        }
    }

    ScopedTestIsolation& ScopedTestIsolation::current() {
        ScopedTestIsolation* const active = active_guard();
        if (active == nullptr) {
            // Do not construct an instance as a side effect of querying the current guard.
            throw std::logic_error("ScopedTestIsolation::current() called with no ScopedTestIsolation in scope");
        }
        return *active;
    }

}  // namespace cuda::testing
