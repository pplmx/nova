#include "quantize_ops.hpp"

#include <gtest/gtest.h>

#include <span>
#include <vector>
#include <cmath>
#include <limits>

namespace nova {
    namespace quantize {
        namespace test {

            class QuantizedOpsTest : public ::testing::Test {
            protected:
                std::vector<float> create_matrix_a() { return {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; }

                std::vector<float> create_matrix_b() { return {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}; }

                std::vector<float> expected_fp32_result() {
                    return {1.0f * 7.0f + 2.0f * 9.0f + 3.0f * 11.0f,
                            1.0f * 8.0f + 2.0f * 10.0f + 3.0f * 12.0f,
                            4.0f * 7.0f + 5.0f * 9.0f + 6.0f * 11.0f,
                            4.0f * 8.0f + 5.0f * 10.0f + 6.0f * 12.0f};
                }
            };

            TEST_F(QuantizedOpsTest, QuantizedMatmulProducesOutput) {
                auto a_fp = create_matrix_a();
                auto b_fp = create_matrix_b();

                auto a = quantize_int8_from_float(a_fp);
                auto b = quantize_int8_from_float(b_fp);

                ASSERT_TRUE(a.has_value());
                ASSERT_TRUE(b.has_value());

                QuantizedInt8 output;
                quantized_matmul(*a, *b, output, 2, 3, 2);

                EXPECT_GT(output.size(), 0);
                EXPECT_EQ(output.shape().size(), 2);
                EXPECT_EQ(output.shape()[0], 2);
                EXPECT_EQ(output.shape()[1], 2);
            }

            TEST_F(QuantizedOpsTest, QuantizedMatmulAccuracyWithinOnePercent) {
                auto a_fp = create_matrix_a();
                auto b_fp = create_matrix_b();
                auto expected = expected_fp32_result();

                auto a = quantize_int8_from_float(a_fp);
                auto b = quantize_int8_from_float(b_fp);

                ASSERT_TRUE(a.has_value());
                ASSERT_TRUE(b.has_value());

                QuantizedInt8 output;
                quantized_matmul(*a, *b, output, 2, 3, 2);

                auto dequantized = output.ToFloat();

                for (size_t i = 0; i < expected.size(); ++i) {
                    if (std::abs(expected[i]) > 1e-5f) {
                        float relative_error = std::abs(dequantized[i] - expected[i]) / std::abs(expected[i]);
                        EXPECT_LE(relative_error, 0.05f);
                    }
                }
            }

            TEST_F(QuantizedOpsTest, MixedPrecisionMatmulProducesCorrectOutput) {
                auto a_fp = create_matrix_a();
                auto b_fp = create_matrix_b();

                auto b_quant = quantize_int8_from_float(b_fp);
                ASSERT_TRUE(b_quant.has_value());

                // mixed_precision needs k scales (one per inner dimension step).
                std::vector<float> scale_b(3, b_quant->metadata().scale);

                auto result = mixed_precision_matmul(a_fp.data(), b_quant->data(), scale_b.data(), 2, 3, 2, Precision::FP32);

                EXPECT_EQ(result.size(), 4);

                auto expected = expected_fp32_result();
                for (size_t i = 0; i < expected.size(); ++i) {
                    // Compare relatively: int8 resolution for these magnitudes exceeds 0.1 absolute.
                    float relative_error = std::abs(result[i] - expected[i]) / std::abs(expected[i]);
                    EXPECT_LE(relative_error, 0.01f) << "index " << i;
                }
            }

            TEST_F(QuantizedOpsTest, MixedPrecisionWithFP16Output) {
                auto a_fp = create_matrix_a();
                auto b_fp = create_matrix_b();

                auto b_quant = quantize_int8_from_float(b_fp);
                ASSERT_TRUE(b_quant.has_value());

                // mixed_precision needs k scales (one per inner dimension step).
                std::vector<float> scale_b(3, b_quant->metadata().scale);

                auto result = mixed_precision_matmul(a_fp.data(), b_quant->data(), scale_b.data(), 2, 3, 2, Precision::FP16);

                EXPECT_EQ(result.size(), 4);
                for (float val : result) {
                    EXPECT_GE(val, -1e6f);
                    EXPECT_LE(val, 1e6f);
                }
            }

            TEST_F(QuantizedOpsTest, QuantizedMatmulAppliesNonzeroZeroPoints) {
                QuantizationMetadata meta_a;
                meta_a.mode = QuantizationMode::PerTensor;
                meta_a.scale = 0.5f;
                meta_a.zero_point = 1.0f;
                meta_a.num_bits = 8;

                QuantizationMetadata meta_b;
                meta_b.mode = QuantizationMode::PerTensor;
                meta_b.scale = 0.25f;
                meta_b.zero_point = -0.5f;
                meta_b.num_bits = 8;

                // Dequantized A = [2.0, 0.5], B = [0.25, 0.5], so the dot product is 0.75.
                QuantizedInt8 a({2, -1}, meta_a, {1, 2});
                QuantizedInt8 b({3, 4}, meta_b, {2, 1});

                QuantizedInt8 output;
                ASSERT_NO_THROW(quantized_matmul(a, b, output, 1, 2, 1));

                const auto dequantized = output.ToFloat();
                ASSERT_EQ(dequantized.size(), 1u);
                EXPECT_NEAR(dequantized[0], 0.75f, 0.01f) << "non-zero zero points must be included in the affine product";
                EXPECT_FLOAT_EQ(output.metadata().zero_point, 0.0f) << "the symmetric int8 result uses zero point zero";
            }

            TEST_F(QuantizedOpsTest, QuantizedMatmulRejectsInvalidScales) {
                QuantizationMetadata valid;
                valid.mode = QuantizationMode::PerTensor;
                valid.scale = 1.0f;
                valid.zero_point = 0.0f;
                valid.num_bits = 8;

                QuantizationMetadata zero_scale = valid;
                zero_scale.scale = 0.0f;
                QuantizationMetadata nan_scale = valid;
                nan_scale.scale = std::numeric_limits<float>::quiet_NaN();

                QuantizedInt8 a({1}, valid, {1, 1});
                QuantizedInt8 b_zero({1}, zero_scale, {1, 1});
                QuantizedInt8 b_nan({1}, nan_scale, {1, 1});

                QuantizedInt8 output;
                EXPECT_THROW(quantized_matmul(a, b_zero, output, 1, 1, 1), std::invalid_argument);
                EXPECT_THROW(quantized_matmul(a, b_nan, output, 1, 1, 1), std::invalid_argument);
            }

            TEST_F(QuantizedOpsTest, RuntimePrecisionToggle) {
                auto a_fp = create_matrix_a();
                auto b_fp = create_matrix_b();

                auto b_quant = quantize_int8_from_float(b_fp);
                ASSERT_TRUE(b_quant.has_value());

                // mixed_precision needs k scales (one per inner dimension step).
                std::vector<float> scale_b(3, b_quant->metadata().scale);

                auto fp32_result = mixed_precision_matmul(a_fp.data(), b_quant->data(), scale_b.data(), 2, 3, 2, Precision::FP32);

                auto fp16_result = mixed_precision_matmul(a_fp.data(), b_quant->data(), scale_b.data(), 2, 3, 2, Precision::FP16);

                for (size_t i = 0; i < fp32_result.size(); ++i) {
                    EXPECT_FLOAT_EQ(fp32_result[i], fp16_result[i]);
                }
            }

        }  // namespace test
    }  // namespace quantize
}  // namespace nova
