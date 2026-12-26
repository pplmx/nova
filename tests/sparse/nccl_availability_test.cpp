/**
 * @file nccl_availability_test.cpp
 * @brief has_nccl() must answer whether a collective can actually run
 *
 * The assertions hold in both configurations: with NCCL the answer is true, without
 * it the answer must be false.
 */

#include <cuda/nccl/nccl_context.h>

#include <gtest/gtest.h>

#include <string>
#include <vector>

#ifndef NOVA_NCCL_ENABLED
#error "NOVA_NCCL_ENABLED must be defined by cuda_nccl's interface; see CMakeLists.txt"
#endif

namespace cuda::nccl::test {

    // An uninitialised context can never run a collective.
    TEST(NcclAvailabilityTest, AnUninitialisedContextIsNotReady) {
        NcclContext context;
        EXPECT_FALSE(context.has_nccl());
    }

    // Without NCCL compiled in, has_nccl() must be false.
    TEST(NcclAvailabilityTest, AContextIsNeverReadyWhenNcclIsNotCompiledIn) {
#if NOVA_NCCL_ENABLED
        GTEST_SKIP() << "this build links NCCL; the no-NCCL answer is covered by the sibling case";
#else
        NcclContext context;
        try {
            context.initialize();
        } catch (const std::exception& e) {
            GTEST_SKIP() << "no device to initialise on: " << e.what();
        }
        EXPECT_FALSE(context.has_nccl()) << "has_nccl() said a collective could run in a build that compiles NCCL out";
#endif
    }

    // The mirror case: with NCCL linked, an initialised context on a real multi-GPU host must
    // report ready, so the fix above cannot be satisfied by always answering false.
    TEST(NcclAvailabilityTest, AnInitialisedContextWithNcclIsReady) {
#if !NOVA_NCCL_ENABLED
        GTEST_SKIP() << "this build compiles NCCL out; that answer is covered by the sibling case";
#else
        auto& context = NcclContext::instance();
        try {
            context.initialize();
        } catch (const std::exception& e) {
            GTEST_SKIP() << "NCCL is not usable on this host: " << e.what();
        }
        EXPECT_TRUE(context.has_nccl()) << "an initialised context with communicators must report ready";
#endif
    }

    // The singleton and a fresh context must agree about readiness.
    TEST(NcclAvailabilityTest, RejectsDuplicateAndOutOfRangeDeviceIds) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }

        NcclContext context;
        NcclContextConfig config;
        config.device_ids = {0, 0};
        EXPECT_THROW(context.initialize(config), std::invalid_argument);
        EXPECT_FALSE(context.initialized());

        config.device_ids = {device_count};
        EXPECT_THROW(context.initialize(config), std::invalid_argument);
        EXPECT_FALSE(context.initialized());
    }

    TEST(NcclAvailabilityTest, TheAnswerDoesNotDependOnWhichInstanceIsAsked) {
#if NOVA_NCCL_ENABLED
        GTEST_SKIP() << "covered with NCCL compiled out, where the answer is unambiguously false";
#else
        NcclContext fresh;
        try {
            fresh.initialize();
        } catch (const std::exception&) {
            GTEST_SKIP() << "no device to initialise on";
        }
        auto& singleton = NcclContext::instance();
        try {
            singleton.initialize();
        } catch (const std::exception&) {
            GTEST_SKIP() << "no device to initialise on";
        }
        EXPECT_EQ(fresh.has_nccl(), singleton.has_nccl());
        EXPECT_FALSE(fresh.has_nccl());
#endif
    }

}  // namespace cuda::nccl::test
