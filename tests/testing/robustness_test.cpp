#include <gtest/gtest.h>

#include "cuda/testing/test_isolation.h"
#include "cuda/testing/layer_error_injection.h"
#include "cuda/testing/boundary_testing.h"
#include "cuda/testing/fp_determinism.h"

namespace cuda::testing::test {

    class TestIsolationTest : public ::testing::Test {};

    TEST_F(TestIsolationTest, CreateContext) {
        auto context = TestIsolationContext::create();
        EXPECT_TRUE(context != nullptr);
        EXPECT_TRUE(context->is_isolated());
    }

    TEST_F(TestIsolationTest, ExecuteIsolated) {
        int counter = 0;
        auto context = TestIsolationContext::create();
        context->execute_isolated([&counter]() { counter = 42; });
        EXPECT_EQ(counter, 42);
    }

    class LayerErrorInjectionTest : public ::testing::Test {};

    TEST_F(LayerErrorInjectionTest, InjectAtLayer) {
        auto& injector = LayerAwareErrorInjector::instance();
        injector.reset_all();

        injector.inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);

        EXPECT_TRUE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation));
    }

    TEST_F(LayerErrorInjectionTest, EnableDisableLayer) {
        auto& injector = LayerAwareErrorInjector::instance();

        injector.disable_layer(LayerBoundary::Algorithm);
        EXPECT_FALSE(injector.should_inject_at_layer(LayerBoundary::Algorithm, cuda::production::ErrorTarget::Launch));

        injector.enable_layer(LayerBoundary::Algorithm);
    }

    TEST_F(LayerErrorInjectionTest, LayerNames) {
        EXPECT_STREQ(layer_boundary_name(LayerBoundary::Memory), "Memory");
        EXPECT_STREQ(layer_boundary_name(LayerBoundary::Device), "Device");
        EXPECT_STREQ(layer_boundary_name(LayerBoundary::Algorithm), "Algorithm");
    }

    class BoundaryTest : public ::testing::Test {};

    TEST_F(BoundaryTest, IsWarpAligned) {
        EXPECT_TRUE(is_warp_aligned(32));
        EXPECT_TRUE(is_warp_aligned(64));
        EXPECT_TRUE(is_warp_aligned(256));
        EXPECT_FALSE(is_warp_aligned(33));
        EXPECT_FALSE(is_warp_aligned(65));
    }

    TEST_F(BoundaryTest, IsMemoryAligned) {
        void* aligned = reinterpret_cast<void*>(0x1000);
        void* misaligned = reinterpret_cast<void*>(0x1001);

        EXPECT_TRUE(is_memory_aligned(aligned));
        EXPECT_FALSE(is_memory_aligned(misaligned));
    }

    TEST_F(BoundaryTest, AlignmentValuesAreValidatedAsPowerOfTwo) {
        BoundaryConditionTest harness;

        EXPECT_TRUE(harness.test_alignment(32));
        EXPECT_TRUE(harness.test_alignment(256));
        EXPECT_TRUE(harness.test_alignment(4096));
        EXPECT_FALSE(harness.test_alignment(255));
        EXPECT_FALSE(harness.test_alignment(0));
    }

    TEST_F(LayerErrorInjectionTest, ResetAllRestoresDisabledLayers) {
        auto& injector = LayerAwareErrorInjector::instance();
        injector.reset_all();
        injector.disable_layer(LayerBoundary::Memory);
        injector.inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);
        EXPECT_FALSE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation));

        injector.reset_all();
        injector.inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);
        EXPECT_TRUE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation))
            << "reset_all must restore layers disabled by an earlier test";
        injector.reset_all();
    }

    TEST_F(LayerErrorInjectionTest, ScopedInjectionOnDisabledLayerLeavesTargetConfigIntact) {
        auto& injector = LayerAwareErrorInjector::instance();
        injector.reset_all();
        injector.inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);
        injector.disable_layer(LayerBoundary::Memory);

        {
            ScopedLayerErrorInjection scope(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorLaunchFailure);
            // The injection is ignored while the layer is disabled.
        }

        injector.enable_layer(LayerBoundary::Memory);
        EXPECT_TRUE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation))
            << "an ignored scoped injection must not clear the target's existing configuration";
        EXPECT_EQ(injector.get_error_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation), cudaErrorMemoryAllocation);
        injector.reset_all();
    }

    TEST_F(LayerErrorInjectionTest, ScopedInjectionResetsOnlyItsTarget) {
        auto& injector = LayerAwareErrorInjector::instance();
        injector.reset_all();
        injector.inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);

        {
            ScopedLayerErrorInjection scope(LayerBoundary::Memory, cuda::production::ErrorTarget::Launch, cudaErrorLaunchFailure);
            EXPECT_TRUE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Launch));
        }

        EXPECT_FALSE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Launch));
        EXPECT_TRUE(injector.should_inject_at_layer(LayerBoundary::Memory, cuda::production::ErrorTarget::Allocation))
            << "the scoped injector must not clear other targets on the same layer";
        injector.reset_all();
    }

    TEST_F(BoundaryTest, IsValidBlockSize) {
        EXPECT_TRUE(is_valid_block_size(dim3(256, 1, 1)));
        EXPECT_TRUE(is_valid_block_size(dim3(16, 16, 1)));
        EXPECT_FALSE(is_valid_block_size(dim3(1024, 2, 1)));
        EXPECT_FALSE(is_valid_block_size(dim3(0, 1, 1)));
    }

    class FPDeterminismTest : public ::testing::Test {
    protected:
        void SetUp() override { FPDeterminismControl::instance().reset(); }
    };

    TEST_F(FPDeterminismTest, SetLevel) {
        FPDeterminismControl::instance().set_level(DeterminismLevel::RunToRun);
        EXPECT_EQ(FPDeterminismControl::instance().level(), DeterminismLevel::RunToRun);
    }

    TEST_F(FPDeterminismTest, LevelNames) {
        FPDeterminismControl::instance().set_level(DeterminismLevel::GpuToGpu);
        EXPECT_STREQ(FPDeterminismControl::instance().level_name(), "gpu_to_gpu");
    }

    TEST_F(FPDeterminismTest, EnableDisableFTZ) {
        FPDeterminismControl::instance().enable_flush_to_zero();
        EXPECT_TRUE(FPDeterminismControl::instance().is_flush_to_zero_enabled());

        FPDeterminismControl::instance().disable_flush_to_zero();
        EXPECT_FALSE(FPDeterminismControl::instance().is_flush_to_zero_enabled());
    }

    TEST_F(FPDeterminismTest, ScopedDeterminism) {
        FPDeterminismControl::instance().set_level(DeterminismLevel::NotGuaranteed);

        {
            ScopedDeterminism scope(DeterminismLevel::GpuToGpu);
            EXPECT_EQ(FPDeterminismControl::instance().level(), DeterminismLevel::GpuToGpu);
        }

        EXPECT_EQ(FPDeterminismControl::instance().level(), DeterminismLevel::NotGuaranteed);
    }

    // Layer bounds derive from LayerBoundary and the injector array size; every valid layer is
    // addressable and out-of-range values are refused.
    TEST(LayerBoundaryRangeTest, EveryValidLayerWorksAndOutOfRangeIsRefused) {
        constexpr size_t kCount = static_cast<size_t>(LayerBoundary::Production) + 1;
        EXPECT_EQ(kCount, 6u) << "LayerBoundary gained a value: this case and the .cpp both need updating";

        for (size_t i = 0; i < kCount; ++i) {
            const auto layer = static_cast<LayerBoundary>(i);
            EXPECT_STRNE(layer_boundary_name(layer), "Unknown") << "layer " << i << " has no name";
            // Round trip through the parser.
            EXPECT_EQ(parse_layer_boundary(layer_boundary_name(layer)), std::optional<LayerBoundary>(layer));
        }

        // Past the enum: the name must say Unknown rather than indexing LAYER_NAMES out of bounds.
        const auto past_the_end = static_cast<LayerBoundary>(kCount);
        EXPECT_STREQ(layer_boundary_name(past_the_end), "Unknown");
    }

    // parse_layer_boundary() must reject unrecognized names (including "Unknown"), not default
    // to Memory.
    TEST(LayerBoundaryRangeTest, AnUnknownNameIsReportedRatherThanMappedToALayer) {
        // "Unknown" is what the sibling accessor returns for a value past the enum, so this is not
        // a hypothetical input: the module produces it.
        EXPECT_EQ(parse_layer_boundary("Unknown"), std::nullopt) << "layer_boundary_name() emits this for a value past the enum; it must not parse back as a layer";

        EXPECT_EQ(parse_layer_boundary("Inferrence"), std::nullopt) << "a misspelled layer name must not resolve to a layer";
        EXPECT_EQ(parse_layer_boundary(""), std::nullopt) << "an empty name must not resolve to a layer";
        EXPECT_EQ(parse_layer_boundary("memory"), std::nullopt) << "the table is case-sensitive; a lowercase name is not a match";

        // The valid names all still resolve, so this case is about the unrecognised ones only.
        constexpr size_t kCount = static_cast<size_t>(LayerBoundary::Production) + 1;
        for (size_t i = 0; i < kCount; ++i) {
            const auto layer = static_cast<LayerBoundary>(i);
            const auto parsed = parse_layer_boundary(layer_boundary_name(layer));
            ASSERT_TRUE(parsed.has_value()) << "layer " << i << " is in the table but did not parse";
            EXPECT_EQ(*parsed, layer);
        }
    }

}  // namespace cuda::testing::test
