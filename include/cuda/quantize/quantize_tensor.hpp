/**
 * @file quantize_tensor.hpp
 * @brief Tensor quantization types and utilities
 * @defgroup quantize_tensor Tensor Quantization
 * @ingroup quantize
 *
 * Quantization modes (PerTensor, PerChannel), metadata, and half-precision helpers.
 */

#ifndef NOVA_CUDA_QUANTIZE_TENSOR_HPP
#define NOVA_CUDA_QUANTIZE_TENSOR_HPP

#include <algorithm>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace nova {
    namespace quantize {

        /**
         * @brief Quantization granularity mode
         * @enum QuantizationMode
         * @ingroup quantize_tensor
         */
        enum class QuantizationMode { PerTensor, PerChannel };

        /**
         * @brief Metadata for quantized tensor
         * @struct QuantizationMetadata
         * @ingroup quantize_tensor
         */
        struct QuantizationMetadata {
            /** @brief Quantization granularity */
            QuantizationMode mode;

            /** @brief Scale factor */
            float scale;

            /** @brief Zero point for asymmetric quantization */
            float zero_point;

            /** @brief Number of bits per value */
            int num_bits;
        };

        /**
         * @brief IEEE 754 half-precision floating point
         * @struct float16
         * @ingroup quantize_tensor
         */
        struct alignas(2) float16 {
            /** @brief Raw 16-bit value */
            uint16_t value;

            float16() = default;
            explicit float16(float f);

            operator float() const;
        };

        inline float16::float16(float f) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
            const uint32_t exponent = (bits >> 23) & 0xFFu;
            const uint32_t mantissa = bits & 0x7FFFFFu;

            if (exponent == 0xFFu) {
                value = static_cast<uint16_t>(sign | (mantissa == 0u ? 0x7C00u : 0x7E00u));
                return;
            }
            if (exponent == 0u) {
                // Every float subnormal is far below the half minimum subnormal (2^-24).
                value = sign;
                return;
            }

            const int32_t half_exp = static_cast<int32_t>(exponent) - 127 + 15;
            if (half_exp >= 31) {
                value = static_cast<uint16_t>(sign | 0x7C00u);
                return;
            }

            // Significand carries the implicit leading bit, so it spans 24 bits.
            const uint32_t significand = mantissa | 0x800000u;
            if (half_exp > 0) {
                // Normal half: discard 13 bits with round-to-nearest-even.
                const uint32_t lsb = (significand >> 13) & 1u;
                const uint32_t rounded = (significand + 0xFFFu + lsb) >> 13;
                uint32_t out_exp = static_cast<uint32_t>(half_exp);
                uint32_t frac = rounded & 0x3FFu;
                if (rounded >= 0x800u) {
                    ++out_exp;
                    frac = 0;
                }
                if (out_exp >= 31u) {
                    value = static_cast<uint16_t>(sign | 0x7C00u);
                    return;
                }
                value = static_cast<uint16_t>(sign | (out_exp << 10) | frac);
                return;
            }

            // Subnormal half: shift so the leading bit lands in the 10-bit fraction.
            const int shift = 14 - half_exp;
            if (shift >= 26) {
                value = sign;
                return;
            }
            const uint32_t lsb = (significand >> shift) & 1u;
            const uint32_t round_mask = (1u << (shift - 1)) - 1u;
            const uint32_t rounded = (significand + round_mask + lsb) >> shift;
            value = static_cast<uint16_t>(sign | (rounded >= 0x400u ? 0x0400u : rounded));
        }

        inline float16::operator float() const {
            const uint16_t sign = (value & 0x8000u) >> 15;
            const uint16_t exp_bits = (value & 0x7C00u) >> 10;
            const uint16_t mantissa_bits = value & 0x03FFu;

            float result;
            if (exp_bits == 0) {
                result = mantissa_bits == 0 ? 0.0f : std::ldexp(static_cast<float>(mantissa_bits), -24);
            } else if (exp_bits == 31) {
                result = mantissa_bits == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
            } else {
                result = std::ldexp(1.0f + static_cast<float>(mantissa_bits) / 1024.0f, static_cast<int>(exp_bits) - 15);
            }
            return sign ? -result : result;
        }

        template <typename T>
        class QuantizedTensor {
        public:
            QuantizedTensor() = default;

            QuantizedTensor(std::vector<T> data, QuantizationMetadata meta, std::vector<int> shape)
                : data_(std::move(data)),
                  metadata_(meta),
                  shape_(std::move(shape)) {}

            std::vector<float> ToFloat() const;

            const T* data() const { return data_.data(); }
            T* data() { return data_.data(); }

            const QuantizationMetadata& metadata() const { return metadata_; }
            const std::vector<int>& shape() const { return shape_; }

            size_t size() const { return data_.size(); }

        private:
            std::vector<T> data_;
            QuantizationMetadata metadata_;
            std::vector<int> shape_;
        };

        /**
         * @brief Quantize float values to int8 with a per-tensor scale
         * @param data Source values; the span carries both the pointer and length
         * @param scale Per-tensor scale, or <= 0 to derive it from the max |value|
         * @return Quantized tensor, or nullopt for an empty or non-finite input
         *
         * @note Free function because static members would form an overload set with
         *       different return types.
         */
        inline std::optional<QuantizedTensor<int8_t>> quantize_int8_from_float(std::span<const float> data, float scale = 0.0f) {
            const size_t size = data.size();
            if (size == 0) {
                return std::nullopt;
            }

            // A NaN or an infinity in the input poisons max_val, and every later clamp
            // then produces a constant tensor that looks quantized. Reject it instead.
            for (const float value : data) {
                if (!std::isfinite(value)) {
                    return std::nullopt;
                }
            }

            if (scale <= 0.0f) {
                float max_val = 0.0f;
                for (const float value : data) {
                    max_val = std::max(max_val, std::abs(value));
                }
                scale = max_val / 127.0f;
            }

            if (scale == 0.0f) {
                scale = 1.0f;
            }

            std::vector<int8_t> quantized(size);
            for (size_t i = 0; i < size; ++i) {
                float normalized = data[i] / scale;
                float rounded = std::round(normalized);
                rounded = std::max(-127.0f, std::min(127.0f, rounded));
                quantized[i] = static_cast<int8_t>(rounded);
            }

            QuantizationMetadata meta;
            meta.mode = QuantizationMode::PerTensor;
            meta.scale = scale;
            meta.zero_point = 0.0f;
            meta.num_bits = 8;

            return QuantizedTensor<int8_t>(std::move(quantized), meta, {static_cast<int>(size)});
        }

        /**
         * @brief Convert float values to half precision
         * @param data Source values
         * @return Quantized tensor, or nullopt for an empty input
         */
        inline std::optional<QuantizedTensor<float16>> quantize_fp16_from_float(std::span<const float> data) {
            const size_t size = data.size();
            if (size == 0) {
                return std::nullopt;
            }

            std::vector<float16> quantized(size);
            for (size_t i = 0; i < size; ++i) {
                quantized[i] = float16(data[i]);
            }

            QuantizationMetadata meta;
            meta.mode = QuantizationMode::PerTensor;
            meta.scale = 1.0f;
            meta.zero_point = 0.0f;
            meta.num_bits = 16;

            return QuantizedTensor<float16>(std::move(quantized), meta, {static_cast<int>(size)});
        }

        template <typename T>
        std::vector<float> QuantizedTensor<T>::ToFloat() const {
            std::vector<float> result(size());

            if constexpr (std::is_same_v<T, int8_t>) {
                for (size_t i = 0; i < size(); ++i) {
                    result[i] = static_cast<float>(data_[i]) * metadata_.scale + metadata_.zero_point;
                }
            } else if constexpr (std::is_same_v<T, float16>) {
                for (size_t i = 0; i < size(); ++i) {
                    result[i] = static_cast<float>(data_[i]);
                }
            }

            return result;
        }

        using QuantizedInt8 = QuantizedTensor<int8_t>;
        using QuantizedFP16 = QuantizedTensor<float16>;

    }  // namespace quantize
}  // namespace nova

#endif  // NOVA_CUDA_QUANTIZE_TENSOR_HPP
