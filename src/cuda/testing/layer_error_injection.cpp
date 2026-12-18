#include "cuda/testing/layer_error_injection.h"

#include <array>
#include <optional>

namespace cuda::testing {

    /// Derived from the enum, so a new LayerBoundary cannot leave these loops short.
    static constexpr size_t kLayerCount = static_cast<size_t>(LayerBoundary::Production) + 1;
    static_assert(kLayerCount == 6, "LayerBoundary gained a value: extend LAYER_NAMES to match");

    static constexpr std::array<const char*, kLayerCount> LAYER_NAMES = {
        "Memory",
        "Device",
        "Algorithm",
        "Stream",
        "Inference",
        "Production",
    };

    LayerAwareErrorInjector& LayerAwareErrorInjector::instance() {
        static LayerAwareErrorInjector instance;
        return instance;
    }

    void LayerAwareErrorInjector::inject_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount && layer_enabled_[idx]) {
            injectors_[idx].inject_always(target, error);
        }
    }

    bool LayerAwareErrorInjector::inject_once_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount && layer_enabled_[idx]) {
            injectors_[idx].inject_once(target, error);
            return true;
        }
        return false;
    }

    void LayerAwareErrorInjector::inject_random_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error, double probability) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount && layer_enabled_[idx]) {
            injectors_[idx].inject_random(target, error, probability);
        }
    }

    void LayerAwareErrorInjector::enable_layer(LayerBoundary layer) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount) {
            layer_enabled_[idx] = true;
        }
    }

    void LayerAwareErrorInjector::disable_layer(LayerBoundary layer) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount) {
            layer_enabled_[idx] = false;
        }
    }

    bool LayerAwareErrorInjector::should_inject_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const {
        size_t idx = static_cast<size_t>(layer);
        if (idx >= kLayerCount || !layer_enabled_[idx]) {
            return false;
        }
        return injectors_[idx].should_inject(target);
    }

    cudaError_t LayerAwareErrorInjector::get_error_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const {
        size_t idx = static_cast<size_t>(layer);
        if (idx >= kLayerCount) {
            return cudaSuccess;
        }
        return injectors_[idx].get_error(target);
    }

    size_t LayerAwareErrorInjector::injection_count_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const {
        size_t idx = static_cast<size_t>(layer);
        if (idx >= kLayerCount) {
            return 0;
        }
        return injectors_[idx].injection_count(target);
    }

    void LayerAwareErrorInjector::reset_layer(LayerBoundary layer) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount) {
            injectors_[idx].reset();
        }
    }

    void LayerAwareErrorInjector::reset_target_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount) {
            // Clear only this target's configuration, leaving other targets on the layer intact.
            injectors_[idx].inject_random(target, cudaSuccess, 0.0);
        }
    }

    void LayerAwareErrorInjector::reset_all() {
        for (size_t i = 0; i < kLayerCount; ++i) {
            injectors_[i].reset();
            layer_enabled_[i] = true;
        }
    }

    std::vector<LayerAwareErrorInjector::LayerStats> LayerAwareErrorInjector::get_stats() const {
        std::vector<LayerStats> stats;

        for (size_t i = 0; i < kLayerCount; ++i) {
            LayerStats stat;
            stat.layer_name = LAYER_NAMES[i];
            stat.layer_index = i;
            stat.total_injections = injectors_[i].total_injection_count();
            stats.push_back(stat);
        }

        return stats;
    }

    const char* layer_boundary_name(LayerBoundary layer) {
        size_t idx = static_cast<size_t>(layer);
        if (idx < kLayerCount) {
            return LAYER_NAMES[idx];
        }
        return "Unknown";
    }

    std::optional<LayerBoundary> parse_layer_boundary(const std::string& name) {
        for (size_t i = 0; i < kLayerCount; ++i) {
            if (name == LAYER_NAMES[i]) {
                return static_cast<LayerBoundary>(i);
            }
        }
        // Unrecognised name, including "Unknown" from layer_boundary_name().
        return std::nullopt;
    }

    ScopedLayerErrorInjection::ScopedLayerErrorInjection(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error)
        : layer_(layer),
          target_(target) {
        // Only arm the reset when the injection was actually installed; an ignored
        // injection must not clear an existing configuration for this target.
        armed_ = LayerAwareErrorInjector::instance().inject_once_at_layer(layer, target, error);
    }

    ScopedLayerErrorInjection::~ScopedLayerErrorInjection() {
        if (armed_) {
            LayerAwareErrorInjector::instance().reset_target_at_layer(layer_, target_);
        }
    }

}  // namespace cuda::testing
