#include "quantize_tensor.hpp"

#include <gtest/gtest.h>

#include <span>
#include <vector>
#include <cmath>
#include <limits>

namespace nova {
    namespace quantize {
        namespace test {

            class QuantizationTest : public ::testing::Test {
            protected:
                std::vector<float> create_test_data() { return {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, 0.5f, 0.0f}; }
            };

            TEST_F(QuantizationTest, Int8QuantizationCreatesTensor) {
                auto data = create_test_data();
                auto quantized = quantize_int8_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                EXPECT_EQ(quantized->size(), data.size());
                EXPECT_EQ(quantized->metadata().num_bits, 8);
            }

            TEST_F(QuantizationTest, Int8QuantizationHasCorrectScale) {
                auto data = create_test_data();
                auto quantized = quantize_int8_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                EXPECT_GT(quantized->metadata().scale, 0.0f);
            }

            TEST_F(QuantizationTest, Int8DequantizationRecoversValues) {
                auto data = create_test_data();
                auto quantized = quantize_int8_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                auto recovered = quantized->ToFloat();

                ASSERT_EQ(recovered.size(), data.size());
                for (size_t i = 0; i < data.size(); ++i) {
                    float diff = std::abs(recovered[i] - data[i]);
                    EXPECT_LE(diff, 0.1f);
                }
            }

            TEST_F(QuantizationTest, Int8CustomScale) {
                auto data = create_test_data();
                auto quantized = quantize_int8_from_float(data, 0.02f);

                ASSERT_TRUE(quantized.has_value());
                EXPECT_FLOAT_EQ(quantized->metadata().scale, 0.02f);
            }

            TEST_F(QuantizationTest, FP16QuantizationCreatesTensor) {
                auto data = create_test_data();
                auto quantized = quantize_fp16_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                EXPECT_EQ(quantized->size(), data.size());
                EXPECT_EQ(quantized->metadata().num_bits, 16);
            }

            TEST_F(QuantizationTest, FP16DequantizationAccuracy) {
                auto data = create_test_data();
                auto quantized = quantize_fp16_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                auto recovered = quantized->ToFloat();

                ASSERT_EQ(recovered.size(), data.size());
                for (size_t i = 0; i < data.size(); ++i) {
                    float relative_diff = std::abs(recovered[i] - data[i]) / (std::abs(data[i]) + 1e-6f);
                    EXPECT_LE(relative_diff, 0.01f);
                }
            }

            TEST_F(QuantizationTest, QuantizationMetadataAccessible) {
                auto data = create_test_data();
                auto int8_quant = quantize_int8_from_float(data);

                ASSERT_TRUE(int8_quant.has_value());
                EXPECT_EQ(int8_quant->metadata().mode, QuantizationMode::PerTensor);
                EXPECT_EQ(int8_quant->metadata().zero_point, 0.0f);
            }

            TEST_F(QuantizationTest, ShapePreserved) {
                std::vector<float> data(24, 1.0f);
                auto quantized = quantize_int8_from_float(data);

                ASSERT_TRUE(quantized.has_value());
                ASSERT_EQ(quantized->shape().size(), 1);
                EXPECT_EQ(quantized->shape()[0], 24);
            }

            TEST_F(QuantizationTest, Float16PreservesSubnormalsAndSpecialValues) {
                const float min_subnormal = std::ldexp(1.0f, -24);
                const float16 encoded_subnormal(min_subnormal);
                EXPECT_EQ(encoded_subnormal.value, 0x0001u);
                EXPECT_FLOAT_EQ(static_cast<float>(encoded_subnormal), min_subnormal);

                const float min_normal = std::ldexp(1.0f, -14);
                EXPECT_EQ(float16(min_normal).value, 0x0400u);
                EXPECT_EQ(float16(65504.0f).value, 0x7BFFu);
                EXPECT_EQ(float16(-0.0f).value, 0x8000u);
                EXPECT_TRUE(std::isinf(static_cast<float>(float16(std::numeric_limits<float>::infinity()))));
                EXPECT_TRUE(std::isnan(static_cast<float>(float16(std::numeric_limits<float>::quiet_NaN()))));

                // Round-to-nearest-even at the halfway points above 1.0.
                const float half_ulp = std::ldexp(1.0f, -11);
                EXPECT_EQ(float16(1.0f + half_ulp).value, 0x3C00u);
                EXPECT_EQ(float16(1.0f + 3.0f * half_ulp).value, 0x3C02u);
            }

            TEST_F(QuantizationTest, Int8DequantizationAppliesNonzeroZeroPoint) {
                QuantizationMetadata meta;
                meta.mode = QuantizationMode::PerTensor;
                meta.scale = 0.5f;
                meta.zero_point = 2.0f;
                meta.num_bits = 8;
                QuantizedTensor<int8_t> quantized({0, 2, -4}, meta, {3});

                const auto recovered = quantized.ToFloat();
                ASSERT_EQ(recovered.size(), 3u);
                EXPECT_FLOAT_EQ(recovered[0], 2.0f);
                EXPECT_FLOAT_EQ(recovered[1], 3.0f);
                EXPECT_FLOAT_EQ(recovered[2], 0.0f);
            }

        }  // namespace test
    }  // namespace quantize
}  // namespace nova
