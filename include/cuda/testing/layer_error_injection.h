#pragma once

#include <vector>

#include <cuda_runtime.h>
#include <functional>
#include <optional>
#include <string>

#include "cuda/production/error_injection.h"

namespace cuda::testing {

    enum class LayerBoundary {
        Memory,
        Device,
        Algorithm,
        Stream,
        Inference,
        Production,
    };

    class LayerAwareErrorInjector {
    public:
        LayerAwareErrorInjector() = default;

        static LayerAwareErrorInjector& instance();

        void inject_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error);

        void inject_once_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error);

        void inject_random_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error, double probability);

        void enable_layer(LayerBoundary layer);
        void disable_layer(LayerBoundary layer);

        bool should_inject_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const;

        cudaError_t get_error_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const;

        size_t injection_count_at_layer(LayerBoundary layer, cuda::production::ErrorTarget target) const;

        void reset_layer(LayerBoundary layer);
        void reset_all();

        struct LayerStats {
            std::string layer_name;
            size_t total_injections;
            size_t layer_index;
        };

        std::vector<LayerStats> get_stats() const;

    private:
        /// One injector per LayerBoundary value.
        ///
        /// Sized from the enum rather than written as a literal: the bounds checks in the .cpp used
        /// `< 6` in four places, decoupled from this array and from the enum. Adding a seventh
        /// LayerBoundary would have left those checks silently ignoring the new layer -- no crash,
        /// no error, just an injector that could never fire. static_assert below fails the build if
        /// the two ever disagree.
        static constexpr size_t kLayerCount = static_cast<size_t>(LayerBoundary::Production) + 1;
        cuda::production::ErrorInjector injectors_[kLayerCount];
        /// Every layer is enabled by default, matching the previous literal initialiser.
        bool layer_enabled_[kLayerCount] = {true, true, true, true, true, true};
        static_assert(kLayerCount == 6, "LayerBoundary gained a value: update the layer handling in layer_error_injection.cpp");
    };

    const char* layer_boundary_name(LayerBoundary layer);

    /// Look up a layer by name, or nullopt when the name is not one of them.
    ///
    /// This used to return LayerBoundary::Memory for anything it did not recognise, so a caller
    /// that mistyped a layer name -- or passed the "Unknown" that layer_boundary_name() itself
    /// returns for an out-of-range value -- silently got a valid, wrong layer. An injector aimed
    /// at "Inferrence" armed the Memory layer and did nothing where the test meant it to fire.
    /// Returns optional for the same reason parse_sysfs_int() in topology_map.cpp does: "the
    /// caller named something that does not exist" is an answer, not a layer.
    std::optional<LayerBoundary> parse_layer_boundary(const std::string& name);

    class ScopedLayerErrorInjection {
    public:
        ScopedLayerErrorInjection(LayerBoundary layer, cuda::production::ErrorTarget target, cudaError_t error);

        ~ScopedLayerErrorInjection();

        ScopedLayerErrorInjection(const ScopedLayerErrorInjection&) = delete;
        ScopedLayerErrorInjection& operator=(const ScopedLayerErrorInjection&) = delete;

    private:
        LayerBoundary layer_;
        cuda::production::ErrorTarget target_;
    };

}  // namespace cuda::testing
