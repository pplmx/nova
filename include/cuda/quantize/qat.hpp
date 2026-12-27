/**
 * @file qat.hpp
 * @brief Quantization-Aware Training support
 * @defgroup qat Quantization-Aware Training
 * @ingroup quantize
 *
 * Fake quantization, AMP precision management, and sensitivity analysis.
 */

#include <cuda/quantize/calibrator.hpp>
#include <algorithm>
#include <cmath>
#include <cuda/quantize/fp8_types.hpp>
#include <vector>
#include <string>
#include <map>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifndef NOVA_CUDA_QUANTIZE_QAT_HPP
#define NOVA_CUDA_QUANTIZE_QAT_HPP

namespace nova {
    namespace quantize {

        /**
         * @brief Numerical precision levels
         * @enum Precision
         * @ingroup qat
         */
        enum class Precision { FP32, FP16, INT8, FP8_E4M3, FP8_E5M2 };

        struct LayerConfig {
            std::string name;
            Precision precision {Precision::FP32};
            float scale {1.0f};
            float zero_point {0.0f};
            bool trainable {true};

            LayerConfig() = default;
            LayerConfig(const std::string& n, Precision p)
                : name(n),
                  precision(p) {}
        };

        class FakeQuantize {
        public:
            struct Config {
                Precision precision {Precision::INT8};
                float scale {1.0f};
                float zero_point {0.0f};
                int quant_bits {8};
                /// Per-channel quantization needs a tensor axis; the scalar forward() API
                /// rejects this flag instead of silently applying one shared scale.
                bool per_channel {false};
            };

            FakeQuantize(const Config& config)
                : config_(config) {
                validate_config(config_);
            }

            Config get_config() const { return config_; }

            float forward(float x) const {
                if (config_.precision == Precision::FP32) {
                    return x;
                }

                const float normalized = (x - config_.zero_point) / config_.scale;
                float quantized = 0.0f;
                switch (config_.precision) {
                    case Precision::INT8: {
                        const int max_q = (1 << (config_.quant_bits - 1)) - 1;
                        const float clamped = std::max(-static_cast<float>(max_q), std::min(static_cast<float>(max_q), std::round(normalized)));
                        quantized = clamped;
                        break;
                    }
                    case Precision::FP16:
                        quantized = round_to_fp16(normalized);
                        break;
                    case Precision::FP8_E4M3:
                        quantized = static_cast<float>(FP8E4M3(normalized));
                        break;
                    case Precision::FP8_E5M2:
                        quantized = static_cast<float>(FP8E5M2(normalized));
                        break;
                    case Precision::FP32:
                        return x;
                }
                return quantized * config_.scale + config_.zero_point;
            }

            float backward(float grad_output, float x) const {
                (void)x;
                return grad_output;
            }

            void update_scale(float new_scale) {
                if (!std::isfinite(new_scale) || !(new_scale > 0.0f)) {
                    throw std::invalid_argument("FakeQuantize::update_scale: scale must be finite and positive");
                }
                config_.scale = new_scale;
            }

            void update_zero_point(float new_zp) {
                if (!std::isfinite(new_zp)) {
                    throw std::invalid_argument("FakeQuantize::update_zero_point: zero point must be finite");
                }
                config_.zero_point = new_zp;
            }

        private:
            static void validate_config(const Config& config) {
                if (!std::isfinite(config.scale) || !(config.scale > 0.0f)) {
                    throw std::invalid_argument("FakeQuantize: scale must be finite and positive");
                }
                if (!std::isfinite(config.zero_point)) {
                    throw std::invalid_argument("FakeQuantize: zero_point must be finite");
                }
                if (config.quant_bits < 2 || config.quant_bits > 16) {
                    throw std::invalid_argument("FakeQuantize: quant_bits must be between 2 and 16, got " + std::to_string(config.quant_bits));
                }
                if (config.per_channel) {
                    throw std::invalid_argument(
                        "FakeQuantize: per_channel quantization requires a tensor/channel axis and is not supported by scalar forward(); "
                        "use per-channel calibration or pass per_channel=false");
                }
            }

            static float round_to_fp16(float value) {
                const uint32_t bits = detail::float_bits(value);
                const uint32_t sign = bits & 0x80000000u;
                const uint32_t exponent = (bits >> 23) & 0xFFu;
                const uint32_t mantissa = bits & 0x7FFFFFu;
                if (exponent == 0xFFu) {
                    return value;
                }
                if (exponent == 0u) {
                    return std::copysign(0.0f, value);
                }

                const int unbiased = static_cast<int>(exponent) - 127;
                if (unbiased > 15) {
                    return std::copysign(std::numeric_limits<float>::infinity(), value);
                }
                if (unbiased < -14) {
                    const float step = std::ldexp(1.0f, -24);
                    const float rounded = std::nearbyint(std::abs(value) / step) * step;
                    if (rounded >= std::ldexp(1.0f, -14)) {
                        return std::copysign(std::ldexp(1.0f, -14), value);
                    }
                    return std::copysign(rounded, value);
                }

                uint32_t kept = mantissa >> 13;
                const uint32_t remainder = mantissa & 0x1FFFu;
                bool carry = false;
                if (remainder > 0x1000u || (remainder == 0x1000u && (kept & 1u) != 0u)) {
                    ++kept;
                    if (kept == 0x400u) {
                        kept = 0;
                        carry = true;
                    }
                }
                const int half_exponent = unbiased + 15 + (carry ? 1 : 0);
                if (half_exponent >= 31) {
                    return std::copysign(std::numeric_limits<float>::infinity(), value);
                }
                const uint32_t result_bits = sign | (static_cast<uint32_t>(unbiased + (carry ? 1 : 0) + 127) << 23) | (kept << 13);
                float result = 0.0f;
                std::memcpy(&result, &result_bits, sizeof(result));
                return result;
            }

            Config config_;
        };

        class AMPManager {
        public:
            AMPManager() = default;

            void add_layer(const std::string& name, Precision precision = Precision::FP16) { configs_[name] = LayerConfig(name, precision); }

            void set_precision(const std::string& name, Precision precision) {
                if (configs_.find(name) != configs_.end()) {
                    configs_[name].precision = precision;
                }
            }

            void set_scale(const std::string& name, float scale) {
                if (configs_.find(name) != configs_.end()) {
                    configs_[name].scale = scale;
                }
            }

            Precision get_precision(const std::string& name) const {
                auto it = configs_.find(name);
                return (it != configs_.end()) ? it->second.precision : Precision::FP32;
            }

            const LayerConfig& get_config(const std::string& name) const {
                static LayerConfig default_config;
                auto it = configs_.find(name);
                return (it != configs_.end()) ? it->second : default_config;
            }

            std::vector<LayerConfig> get_all_configs() const {
                std::vector<LayerConfig> result;
                for (const auto& pair : configs_) {
                    result.push_back(pair.second);
                }
                return result;
            }

            void save_config(const std::string& path) const;
            void load_config(const std::string& path);

            size_t num_layers() const { return configs_.size(); }

        private:
            std::map<std::string, LayerConfig> configs_;
        };

        class SensitivityAnalyzer {
        public:
            struct LayerSensitivity {
                std::string name;
                float gradient_magnitude {0.0f};
                Precision recommended_precision {Precision::FP16};
                float confidence {0.0f};
            };

            void analyze_layer(const std::string& name, const float* activations, size_t n, const float* gradients, size_t grad_n) {
                LayerSensitivity result;
                result.name = name;

                float max_act = 0.0f;
                float max_grad = 0.0f;

                for (size_t i = 0; i < std::min(n, grad_n); ++i) {
                    max_act = std::max(max_act, std::abs(activations[i]));
                    max_grad = std::max(max_grad, std::abs(gradients[i]));
                }

                result.gradient_magnitude = max_act * max_grad;
                result.recommended_precision = (result.gradient_magnitude > 10.0f) ? Precision::FP16 : Precision::INT8;
                result.confidence = 0.7f;

                sensitivities_[name] = result;
            }

            Precision get_recommended_precision(const std::string& name) const {
                auto it = sensitivities_.find(name);
                return (it != sensitivities_.end()) ? it->second.recommended_precision : Precision::FP16;
            }

            const LayerSensitivity& get_sensitivity(const std::string& name) const {
                static LayerSensitivity default_sensitivity;
                auto it = sensitivities_.find(name);
                return (it != sensitivities_.end()) ? it->second : default_sensitivity;
            }

            std::vector<LayerSensitivity> get_all_sensitivities() const {
                std::vector<LayerSensitivity> result;
                for (const auto& pair : sensitivities_) {
                    result.push_back(pair.second);
                }
                return result;
            }

            void auto_assign_precision(AMPManager& amp) const {
                for (const auto& pair : sensitivities_) {
                    amp.set_precision(pair.first, pair.second.recommended_precision);
                }
            }

        private:
            std::map<std::string, LayerSensitivity> sensitivities_;
        };

    }  // namespace quantize
}  // namespace nova

#endif  // NOVA_CUDA_QUANTIZE_QAT_HPP
