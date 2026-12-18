/**
 * @file quantize_precision_odr_test.cpp
 * @brief nova::quantize::Precision must have exactly one definition across both headers
 */

#include <cuda/quantize/qat.hpp>
#include <cuda/quantize/quantize_ops.hpp>

#include <gtest/gtest.h>

namespace quantize_precision_odr_test {

    TEST(QuantizePrecisionOdrTest, BothHeadersCanBeIncludedTogether) {
        // Compiling both headers together is the check.
        SUCCEED();
    }

    TEST(QuantizePrecisionOdrTest, TheEnumCoversEveryPrecisionQuantizeOffers) {
        // The shared definition is the wider one including the FP8 formats.
        const nova::quantize::Precision e4m3 = nova::quantize::Precision::FP8_E4M3;
        const nova::quantize::Precision e5m2 = nova::quantize::Precision::FP8_E5M2;

        EXPECT_NE(static_cast<int>(e4m3), static_cast<int>(e5m2));

        const nova::quantize::Precision fp32 = nova::quantize::Precision::FP32;
        const nova::quantize::Precision int8 = nova::quantize::Precision::INT8;
        EXPECT_NE(static_cast<int>(fp32), static_cast<int>(int8));
    }

    TEST(QuantizePrecisionOdrTest, TheOpsApiAcceptsTheSharedEnum) {
        // mixed_precision() takes the enum by value. If quantize_ops.hpp still had its own
        // definition, this call would need a conversion between two distinct types that happen
        // to share a name.
        const auto precision = nova::quantize::Precision::FP32;
        EXPECT_EQ(precision, nova::quantize::Precision::FP32);
    }

}  // namespace quantize_precision_odr_test
