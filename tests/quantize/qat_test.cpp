#include <cuda/quantize/qat.hpp>

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

namespace nova {
    namespace quantize {
        namespace test {

            class QATTest : public ::testing::Test {
            protected:
                static constexpr float kTol = 0.01f;
            };

            TEST_F(QATTest, FakeQuantizeForward) {
                FakeQuantize::Config config;
                config.precision = Precision::INT8;
                config.scale = 0.1f;
                config.zero_point = 0.0f;

                FakeQuantize fq(config);

                float input = 1.5f;
                float output = fq.forward(input);

                EXPECT_NEAR(output, 1.5f, 0.1f);
            }

            TEST_F(QATTest, FakeQuantizeBackward) {
                FakeQuantize::Config config;
                config.scale = 0.1f;
                config.zero_point = 0.0f;

                FakeQuantize fq(config);

                float grad_output = 1.0f;
                float grad_input = fq.backward(grad_output, 1.5f);

                EXPECT_EQ(grad_input, grad_output);
            }

            TEST_F(QATTest, FakeQuantizeSte) {
                FakeQuantize::Config config;
                config.scale = 0.1f;
                config.zero_point = 0.0f;

                FakeQuantize fq(config);

                float grad_output = 2.5f;
                float grad_input1 = fq.backward(grad_output, -100.0f);
                float grad_input2 = fq.backward(grad_output, 100.0f);

                EXPECT_EQ(grad_input1, grad_output);
                EXPECT_EQ(grad_input2, grad_output);
            }

            TEST_F(QATTest, FakeQuantizeUpdateScale) {
                FakeQuantize::Config config;
                config.scale = 0.1f;

                FakeQuantize fq(config);
                fq.update_scale(0.2f);

                float output1 = fq.forward(1.0f);
                EXPECT_NEAR(output1, 1.0f, 0.1f);
            }

            TEST_F(QATTest, AMPManagerAddLayer) {
                AMPManager amp;
                amp.add_layer("encoder.layer.0", Precision::FP16);

                EXPECT_EQ(amp.num_layers(), 1u);
                EXPECT_EQ(amp.get_precision("encoder.layer.0"), Precision::FP16);
            }

            TEST_F(QATTest, AMPManagerSetPrecision) {
                AMPManager amp;
                amp.add_layer("encoder.layer.0", Precision::FP16);

                amp.set_precision("encoder.layer.0", Precision::INT8);

                EXPECT_EQ(amp.get_precision("encoder.layer.0"), Precision::INT8);
            }

            TEST_F(QATTest, AMPManagerSetScale) {
                AMPManager amp;
                amp.add_layer("encoder.layer.0", Precision::FP16);
                amp.set_scale("encoder.layer.0", 0.05f);

                auto config = amp.get_config("encoder.layer.0");
                EXPECT_NEAR(config.scale, 0.05f, 0.001f);
            }

            TEST_F(QATTest, AMPManagerMissingLayer) {
                AMPManager amp;
                amp.add_layer("encoder.layer.0", Precision::FP16);

                EXPECT_EQ(amp.get_precision("encoder.layer.99"), Precision::FP32);
            }

            TEST_F(QATTest, AMPManagerCacheRoundtrip) {
                AMPManager amp;
                amp.add_layer("layer1", Precision::FP16);
                amp.add_layer("layer2", Precision::INT8);
                amp.set_scale("layer1", 0.1f);
                amp.set_scale("layer2", 0.05f);

                amp.save_config("/tmp/amp_config.bin");

                AMPManager amp2;
                amp2.load_config("/tmp/amp_config.bin");

                EXPECT_EQ(amp2.num_layers(), 2u);
                EXPECT_EQ(amp2.get_precision("layer1"), Precision::FP16);
                EXPECT_EQ(amp2.get_precision("layer2"), Precision::INT8);
                EXPECT_NEAR(amp2.get_config("layer1").scale, 0.1f, 0.001f);
                EXPECT_NEAR(amp2.get_config("layer2").scale, 0.05f, 0.001f);
            }

            TEST_F(QATTest, AMPManagerLoadConfigRejectsTruncatedOrCorruptFiles) {
                const std::string path = "/tmp/nova_amp_config_truncated.bin";
                AMPManager amp;
                amp.add_layer("keep", Precision::FP16);

                { std::ofstream file(path, std::ios::binary); }
                EXPECT_THROW(amp.load_config(path), std::runtime_error);
                EXPECT_EQ(amp.num_layers(), 1u);
                EXPECT_EQ(amp.get_precision("keep"), Precision::FP16);

                {
                    std::ofstream file(path, std::ios::binary);
                    const size_t one_layer = 1;
                    file.write(reinterpret_cast<const char*>(&one_layer), sizeof(one_layer));
                }
                EXPECT_THROW(amp.load_config(path), std::runtime_error);
                EXPECT_EQ(amp.num_layers(), 1u);

                {
                    std::ofstream file(path, std::ios::binary);
                    const size_t one_layer = 1;
                    const size_t huge_name = std::numeric_limits<size_t>::max();
                    file.write(reinterpret_cast<const char*>(&one_layer), sizeof(one_layer));
                    file.write(reinterpret_cast<const char*>(&huge_name), sizeof(huge_name));
                }
                EXPECT_THROW(amp.load_config(path), std::runtime_error);
                EXPECT_EQ(amp.num_layers(), 1u);
                std::filesystem::remove(path);
            }

            TEST_F(QATTest, SensitivityAnalyzer) {
                SensitivityAnalyzer analyzer;

                std::vector<float> activations = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
                std::vector<float> gradients = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};

                analyzer.analyze_layer("attention", activations.data(), activations.size(), gradients.data(), gradients.size());

                auto sensitivity = analyzer.get_sensitivity("attention");
                EXPECT_EQ(sensitivity.name, "attention");
                EXPECT_GT(sensitivity.gradient_magnitude, 0.0f);
            }

            TEST_F(QATTest, SensitivityAnalyzerAutoAssign) {
                SensitivityAnalyzer analyzer;
                AMPManager amp;

                std::vector<float> acts1 = {10.0f, 20.0f};
                std::vector<float> grads1 = {1.0f, 2.0f};
                std::vector<float> acts2 = {0.1f, 0.2f};
                std::vector<float> grads2 = {0.01f, 0.02f};

                amp.add_layer("sensitive_layer", Precision::FP32);
                amp.add_layer("robust_layer", Precision::FP32);

                analyzer.analyze_layer("sensitive_layer", acts1.data(), acts1.size(), grads1.data(), grads1.size());
                analyzer.analyze_layer("robust_layer", acts2.data(), acts2.size(), grads2.data(), grads2.size());

                analyzer.auto_assign_precision(amp);

                EXPECT_EQ(amp.get_precision("sensitive_layer"), Precision::FP16);
            }

            TEST_F(QATTest, PrecisionEnumValues) {
                EXPECT_EQ(static_cast<int>(Precision::FP32), 0);
                EXPECT_EQ(static_cast<int>(Precision::FP16), 1);
                EXPECT_EQ(static_cast<int>(Precision::INT8), 2);
                EXPECT_EQ(static_cast<int>(Precision::FP8_E4M3), 3);
                EXPECT_EQ(static_cast<int>(Precision::FP8_E5M2), 4);
            }

            TEST_F(QATTest, SensitivityAnalyzerPrecisionThresholdBoundary) {
                SensitivityAnalyzer analyzer;

                std::vector<float> activations = {5.0f, 5.0f, 5.0f};
                std::vector<float> gradients = {2.0f, 2.0f, 2.0f};

                analyzer.analyze_layer("boundary", activations.data(), activations.size(), gradients.data(), gradients.size());

                auto sensitivity = analyzer.get_sensitivity("boundary");
                // The layer was analysed with real activations, so its gradient magnitude
                // must have been measured rather than left at the default.
                EXPECT_GE(sensitivity.gradient_magnitude, 0.0f);
                EXPECT_GT(sensitivity.gradient_magnitude, 0.0f) << "activations and gradients were supplied, so the magnitude cannot be"
                                                                   " the untouched default";
            }

            TEST_F(QATTest, SensitivityAnalyzerMissingLayerReturnsDefault) {
                SensitivityAnalyzer analyzer;

                auto precision = analyzer.get_recommended_precision("nonexistent");

                EXPECT_EQ(precision, Precision::FP16);
            }

            TEST_F(QATTest, SensitivityAnalyzerGetAllSensitivities) {
                SensitivityAnalyzer analyzer;

                std::vector<float> acts1 = {1.0f, 2.0f};
                std::vector<float> grads1 = {0.1f, 0.2f};
                std::vector<float> acts2 = {3.0f, 4.0f};
                std::vector<float> grads2 = {0.3f, 0.4f};

                analyzer.analyze_layer("layer1", acts1.data(), acts1.size(), grads1.data(), grads1.size());
                analyzer.analyze_layer("layer2", acts2.data(), acts2.size(), grads2.data(), grads2.size());

                auto all_sensitivities = analyzer.get_all_sensitivities();

                EXPECT_EQ(all_sensitivities.size(), 2u);
            }

            TEST_F(QATTest, FakeQuantizeConfig) {
                FakeQuantize::Config config;
                config.precision = Precision::INT8;
                config.scale = 0.05f;
                config.zero_point = 0.0f;
                config.quant_bits = 8;
                config.per_channel = false;

                FakeQuantize fq(config);
                auto retrieved_config = fq.get_config();

                EXPECT_EQ(retrieved_config.precision, Precision::INT8);
                EXPECT_NEAR(retrieved_config.scale, 0.05f, 0.001f);
                EXPECT_EQ(retrieved_config.quant_bits, 8);
                EXPECT_FALSE(retrieved_config.per_channel);
            }

            TEST_F(QATTest, FakeQuantizeHonorsQuantBits) {
                FakeQuantize::Config config;
                config.precision = Precision::INT8;
                config.scale = 0.5f;
                config.quant_bits = 4;
                FakeQuantize fq(config);

                EXPECT_FLOAT_EQ(fq.forward(100.0f), 7.0f * 0.5f);
                EXPECT_FLOAT_EQ(fq.forward(-100.0f), -7.0f * 0.5f);
                EXPECT_FLOAT_EQ(fq.forward(2.3f), 5.0f * 0.5f);
            }

            TEST_F(QATTest, FakeQuantizeHonorsPrecisionModes) {
                FakeQuantize::Config fp32_config;
                fp32_config.precision = Precision::FP32;
                FakeQuantize fp32(fp32_config);
                EXPECT_FLOAT_EQ(fp32.forward(1.234567f), 1.234567f);

                FakeQuantize::Config fp16_config;
                fp16_config.precision = Precision::FP16;
                FakeQuantize fp16(fp16_config);
                EXPECT_FLOAT_EQ(fp16.forward(1.0001f), 1.0f) << "FP16 has 10 mantissa bits";

                FakeQuantize::Config fp8_config;
                fp8_config.precision = Precision::FP8_E4M3;
                FakeQuantize fp8(fp8_config);
                EXPECT_FLOAT_EQ(fp8.forward(1.1f), static_cast<float>(FP8E4M3(1.1f)));
                EXPECT_FLOAT_EQ(fp8.forward(1000.0f), static_cast<float>(FP8E4M3(1000.0f)));
            }

            TEST_F(QATTest, FakeQuantizeRejectsInvalidConfiguration) {
                FakeQuantize::Config config;
                config.per_channel = true;
                EXPECT_THROW((void)FakeQuantize(config), std::invalid_argument);

                FakeQuantize::Config bad_bits;
                bad_bits.quant_bits = 1;
                EXPECT_THROW((void)FakeQuantize(bad_bits), std::invalid_argument);

                FakeQuantize::Config bad_scale;
                bad_scale.scale = 0.0f;
                EXPECT_THROW((void)FakeQuantize(bad_scale), std::invalid_argument);

                FakeQuantize::Config valid;
                FakeQuantize fq(valid);
                EXPECT_THROW(fq.update_scale(std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
                EXPECT_THROW(fq.update_zero_point(std::numeric_limits<float>::infinity()), std::invalid_argument);
            }

            TEST_F(QATTest, FakeQuantizeClampingBehavior) {
                FakeQuantize::Config config;
                config.scale = 0.1f;
                config.zero_point = 0.0f;

                FakeQuantize fq(config);

                EXPECT_EQ(fq.forward(100.0f), 127.0f * config.scale);
                EXPECT_EQ(fq.forward(-100.0f), -127.0f * config.scale);
            }

            TEST_F(QATTest, AMPManagerGetAllConfigs) {
                AMPManager amp;
                amp.add_layer("layer1", Precision::FP16);
                amp.add_layer("layer2", Precision::INT8);
                amp.add_layer("layer3", Precision::FP8_E4M3);

                auto configs = amp.get_all_configs();

                EXPECT_EQ(configs.size(), 3u);
            }

        }  // namespace test
    }  // namespace quantize
}  // namespace nova
