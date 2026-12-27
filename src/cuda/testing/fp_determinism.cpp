#include "cuda/testing/fp_determinism.h"
#include <algorithm>

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cuda::testing {

    /// Number of DeterminismLevel values; tables below are indexed by the enum and guarded.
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

    // FTZ/DAZ are compilation or instruction-level modes with no CUDA runtime switch.
    // This only records caller intent; see the header.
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

        // Nothing to compare: report both flags false so no unverified verdict is given.
        if (iterations < 2 || data == nullptr || size == 0) {
            result.deterministic = false;
            result.verified = false;
            return result;
        }

        if ((reinterpret_cast<uintptr_t>(data) % alignof(double)) != 0) {
            result.deterministic = false;
            result.verified = false;
            return result;
        }

        const size_t available = size / sizeof(double);
        const size_t samples = std::min(iterations, available);
        result.iteration_count = samples;
        if (samples < 2) {
            result.deterministic = false;
            result.verified = false;
            return result;
        }

        result.verified = true;

        const double* values = static_cast<const double*>(data);

        double max_diff = 0.0;
        double sum_diff = 0.0;
        bool bits_equal = true;

        for (size_t i = 1; i < samples; ++i) {
            if (std::memcmp(&values[i], &values[0], sizeof(double)) != 0) {
                bits_equal = false;
            }
            double diff = std::fabs(values[i] - values[0]);
            if (!std::isfinite(diff)) {
                // NaN or infinite difference cannot establish determinism; report it as
                // unbounded rather than letting std::max discard the NaN.
                max_diff = std::numeric_limits<double>::infinity();
                sum_diff = max_diff;
                break;
            }
            max_diff = std::max(max_diff, diff);
            sum_diff += diff;
        }

        result.max_difference = max_diff;
        result.mean_difference = sum_diff / static_cast<double>(samples - 1);
        result.deterministic = std::isfinite(max_diff) && (max_diff == 0.0) && bits_equal;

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
