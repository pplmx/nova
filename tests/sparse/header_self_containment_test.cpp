/**
 * @file header_self_containment_test.cpp
 * @brief Headers must compile on their own
 */

#include <cuda/async/stream_manager.h>
#include <cuda/benchmark/nvtx.h>
#include <cuda/distributed/sequence_parallel.h>
#include <cuda/image/gaussian_blur.h>
#include <cuda/image/types.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace header_self_containment_test {

    using namespace cuda::image;

    TEST(HeaderSelfContainmentTest, TheFiveHeadersCanBeIncludedTogether) {
        // Reaching this point is the check.
        SUCCEED();
    }

    TEST(HeaderSelfContainmentTest, ImageTypesStaysAHostHeader) {
        // cuda/image/types.h is included by host translation units and must not depend on
        // device-only headers. This host .cpp stops compiling if that changes.
        ImageBuffer<PixelFormat::UCHAR3> buffer(4, 4);
        EXPECT_EQ(buffer.dimensions().width, 4u);
        EXPECT_EQ(buffer.dimensions().height, 4u);
        EXPECT_EQ(buffer.dimensions().channels, 3u);
    }

    TEST(HeaderSelfContainmentTest, NvtxStubPathDeclaresItsIntegerType) {
        // The disabled build is the default, and its ScopedRange uses std::int64_t. Taking the
        // address of set_payload forces the declaration to be complete rather than merely
        // parsed.
        using SetPayload = void (cuda::benchmark::nvtx::ScopedRange<>::*)(std::int64_t);
        SetPayload fn = &cuda::benchmark::nvtx::ScopedRange<>::set_payload;
        EXPECT_NE(fn, nullptr);
    }

    TEST(HeaderSelfContainmentTest, GaussianBlurTakesAnEightBitBuffer) {
        // The signature uses uint8_t; taking its address forces the parameter types to be
        // complete rather than merely parsed. The exact arity is not the point here.
        auto fn = &cuda::image::gaussianBlur;
        (void)fn;
        EXPECT_TRUE((std::is_pointer_v<decltype(fn)>));
    }

}  // namespace header_self_containment_test
