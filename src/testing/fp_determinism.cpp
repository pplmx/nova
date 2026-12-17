#include "cuda/testing/fp_determinism.h"
#include <algorithm>

#include <cuda_runtime.h>
#include <cmath>

namespace cuda::testing {

    /// Number of DeterminismLevel values. The tables below are indexed by the enum, and that
    /// indexing had no bound: determinism_level_name(static_cast<DeterminismLevel>(4)) read past the
    /// 3-entry table and returned a string from the neighbouring LEVEL_DESCRIPTIONS array, while
    /// index 3 returned a null pointer. Measured before the guard below.
    static constexpr size_t kLevelCount = static_cast<size_t>(DeterminismLevel::GpuToGpu) + 1;
    static_assert(kLevelCount == 3, "DeterminismLevel gained a value: extend LEVEL_NAMES and LEVEL_DESCRIPTIONS to match");

    static constexpr std::array<const char*, kLevelCount> LEVEL_NAMES = {
        "not_guaranteed",
        "run_to_run",
        "gpu_to_gpu",
    };

    static constexpr std::array<const char*, kLevelCount> LEVEL_DESCRIPTIONS = {
        "No determinism guarantees between runs",
        "Results are reproducible across runs on the same GPU",
        "Results are reproducible across different GPUs",
    };

    FPDeterminismControl& FPDeterminismControl::instance() {
        static FPDeterminismControl instance;
        return instance;
    }

    void FPDeterminismControl::set_level(DeterminismLevel level) {
        level_ = level;
    }

    const char* FPDeterminismControl::level_name() const {
        const auto idx = static_cast<size_t>(level_);
        return idx < kLevelCount ? LEVEL_NAMES[idx] : "unknown";
    }

    const char* FPDeterminismControl::level_description() const {
        const auto idx = static_cast<size_t>(level_);
        return idx < kLevelCount ? LEVEL_DESCRIPTIONS[idx] : "unknown determinism level";
    }

    // FTZ and DAZ are floating-point modes. They are selected per compilation unit with
    // -ftz=true / -prec-div=false, or per instruction in device code; there is no runtime
    // API that turns them on for a device. The previous implementation called
    // cudaDeviceSetCacheConfig and cudaDeviceSetSharedMemConfig — cache preference and
    // shared-memory bank width — neither of which affects denormal handling, and then set a
    // flag that only is_flush_to_zero_enabled() ever read. The result was a function that
    // reported success and changed nothing about floating-point behaviour: a test that calls
    // enable_flush_to_zero() and asks is_flush_to_zero_enabled() passes on an implementation
    // that does not exist.
    //
    // The state is still tracked so a caller can express intent and a future implementation
    // can honour it, but the documentation now says plainly what this does and does not do.
    void FPDeterminismControl::enable_flush_to_zero() {
        ftz_enabled_ = true;
    }

    void FPDeterminismControl::disable_flush_to_zero() {
        ftz_enabled_ = false;
    }

    void FPDeterminismControl::enable_denormals_are_zero() {
        daz_enabled_ = true;
    }

    void FPDeterminismControl::disable_denormals_are_zero() {
        daz_enabled_ = false;
    }

    void FPDeterminismControl::reset() {
        level_ = DeterminismLevel::NotGuaranteed;
        ftz_enabled_ = false;
        daz_enabled_ = false;
    }

    FPDeterminismControl::DeterminismResult FPDeterminismControl::verify_determinism(const void* data, size_t size, size_t iterations) {
        DeterminismResult result;
        result.iteration_count = iterations;
        result.max_difference = 0.0;
        result.mean_difference = 0.0;

        // Nothing to compare: no buffer, or fewer than two samples. Reporting
        // deterministic = true here claimed a verdict the function never reached —
        // measured on null data and on iterations == 1. Both flags stay false so a
        // caller can see that no comparison happened.
        if (iterations < 2 || data == nullptr || size == 0) {
            result.deterministic = false;
            result.verified = false;
            return result;
        }

        result.verified = true;

        const double* values = static_cast<const double*>(data);

        double max_diff = 0.0;
        double sum_diff = 0.0;

        for (size_t i = 1; i < iterations; ++i) {
            double diff = std::fabs(values[i] - values[0]);
            max_diff = std::max(max_diff, diff);
            sum_diff += diff;
        }

        result.max_difference = max_diff;
        result.mean_difference = sum_diff / static_cast<double>(iterations - 1);
        result.deterministic = (max_diff == 0.0);

        return result;
    }

    const char* determinism_level_name(DeterminismLevel level) {
        const auto idx = static_cast<size_t>(level);
        return idx < kLevelCount ? LEVEL_NAMES[idx] : "unknown";
    }

    const char* determinism_level_description(DeterminismLevel level) {
        const auto idx = static_cast<size_t>(level);
        return idx < kLevelCount ? LEVEL_DESCRIPTIONS[idx] : "unknown determinism level";
    }

    ScopedDeterminism::ScopedDeterminism(DeterminismLevel level)
        : previous_level_(FPDeterminismControl::instance().level()),
          previous_ftz_(FPDeterminismControl::instance().is_flush_to_zero_enabled()),
          previous_daz_(FPDeterminismControl::instance().is_denormals_are_zero_enabled()) {
        FPDeterminismControl::instance().set_level(level);
    }

    ScopedDeterminism::~ScopedDeterminism() {
        FPDeterminismControl::instance().set_level(previous_level_);

        if (previous_ftz_) {
            FPDeterminismControl::instance().enable_flush_to_zero();
        } else {
            FPDeterminismControl::instance().disable_flush_to_zero();
        }

        if (previous_daz_) {
            FPDeterminismControl::instance().enable_denormals_are_zero();
        } else {
            FPDeterminismControl::instance().disable_denormals_are_zero();
        }
    }

}  // namespace cuda::testing
