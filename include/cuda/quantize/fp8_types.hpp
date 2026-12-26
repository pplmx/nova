/**
 * @file fp8_types.hpp
 * @brief FP8 floating point type definitions
 * @defgroup fp8_types FP8 Types
 * @ingroup quantize
 *
 * Software FP8E4M3 and FP8E5M2 types with host/device conversions.
 */

#ifndef NOVA_CUDA_QUANTIZE_FP8_TYPES_HPP
#define NOVA_CUDA_QUANTIZE_FP8_TYPES_HPP

#include <type_traits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

// Device code uses __builtin_huge_valf()/__builtin_nanf() instead of std::numeric_limits.
// Avoid including <cuda/std/> here: it creates cuda::std, which shadows unqualified std:: in
// namespace cuda::.

#if defined(__CUDA_ARCH__)
#define NOVA_HD __host__ __device__
#else
#define NOVA_HD
#endif

namespace nova {
    namespace quantize {

        namespace detail {
            NOVA_HD inline uint32_t float_bits(float f) {
#if defined(__CUDA_ARCH__)
                return __float_as_uint(f);
#else
                uint32_t bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                return bits;
#endif
            }
        }  // namespace detail

        class FP8E4M3 {
        public:
            uint8_t value;

            NOVA_HD FP8E4M3()
                : value(0) {}

            NOVA_HD explicit FP8E4M3(float f)
                : value(float_to_fp8(f)) {}

            NOVA_HD explicit operator float() const { return fp8_to_float(value); }

            NOVA_HD static FP8E4M3 from_bits(uint8_t bits) {
                FP8E4M3 result;
                result.value = bits;
                return result;
            }

            NOVA_HD uint8_t to_bits() const { return value; }

            /// This encoding is NOT OCP FP8 E4M3: 0x7C is infinity, 0x7D is NaN, and the
            /// largest finite value is 240. Values from 256 to 448 saturate to infinity instead
            /// of being finite as in OCP E4M3.
            static constexpr uint8_t POS_INF = 0x7C;
            static constexpr uint8_t NEG_INF = 0xFC;
            static constexpr uint8_t NAN_VAL = 0x7D;
            static constexpr uint8_t NEG_ZERO = 0x80;

            static constexpr float MAX_NORMAL = 240.0f;
            static constexpr float MIN_NORMAL = 0.015625f;
            static constexpr int EXP_BIAS = 7;
            static constexpr int MANTISSA_BITS = 3;

        private:
            NOVA_HD static uint8_t float_to_fp8(float f) {
                const uint32_t raw_bits = detail::float_bits(f);
                const uint32_t magnitude = raw_bits & 0x7FFFFFFFu;
                const bool negative = (f < 0.0f) || (magnitude == 0u && (raw_bits & 0x80000000u) != 0u);
                const uint32_t sign = negative ? 0x80u : 0u;
                if (magnitude == 0u) {
                    return static_cast<uint8_t>(sign);
                }

                f = std::abs(f);

                if (magnitude == 0x7F800000u) {
                    return static_cast<uint8_t>(sign | POS_INF);
                }
                if (magnitude > 0x7F800000u) {
                    return NAN_VAL;
                }

                int exp;
                float mantissa = std::frexp(f, &exp);
                exp += EXP_BIAS - 1;

                if (exp <= 0) {
                    // Subnormal: field = value / 2^(1-BIAS-MANTISSA_BITS), stored with
                    // exponent field 0.
                    const float step = std::ldexp(1.0f, 1 - EXP_BIAS - MANTISSA_BITS);
                    const int field = static_cast<int>(std::lround(f / step));
                    if (field <= 0) {
                        return sign;
                    }
                    if (field >= (1 << MANTISSA_BITS)) {
                        return sign | static_cast<uint8_t>(1 << MANTISSA_BITS);
                    }
                    return sign | static_cast<uint8_t>(field);
                }

                if (exp >= 15) {
                    return sign | POS_INF;
                }

                mantissa = mantissa * 2.0f - 1.0f;
                mantissa = mantissa * (1 << MANTISSA_BITS);

                // Rounding can carry into the exponent when the fraction reaches
                // 2^MANTISSA_BITS (e.g. 1.9545 rounds up to the next binade).
                int rounded = static_cast<int>(std::lround(mantissa));
                if (rounded >= (1 << MANTISSA_BITS)) {
                    rounded = 0;
                    ++exp;
                    if (exp >= 15) {
                        return sign | POS_INF;
                    }
                }

                uint8_t exp_bits = static_cast<uint8_t>(exp) << MANTISSA_BITS;
                uint8_t mantissa_bits = static_cast<uint8_t>(rounded) & ((1 << MANTISSA_BITS) - 1);

                return sign | exp_bits | mantissa_bits;
            }

            NOVA_HD static float fp8_to_float(uint8_t bits) {
                if (bits == 0) {
                    return 0.0f;
                }
                if (bits == NEG_ZERO) {
                    return -0.0f;
                }
                if (bits == POS_INF) {
                    return __builtin_huge_valf();
                }
                if (bits == NEG_INF) {
                    return -__builtin_huge_valf();
                }
                if (bits == NAN_VAL) {
                    return __builtin_nanf("");
                }

                bool negative = (bits & 0x80) != 0;
                int exp_bits = (bits >> MANTISSA_BITS) & 0x0F;
                uint8_t mantissa_bits = bits & ((1 << MANTISSA_BITS) - 1);

                // exp_bits == 0 encodes 0.<mantissa> * 2^(1-BIAS).
                if (exp_bits == 0) {
                    const float sub = static_cast<float>(mantissa_bits) * std::ldexp(1.0f, 1 - EXP_BIAS - MANTISSA_BITS);
                    return negative ? -sub : sub;
                }

                const int exp = exp_bits - EXP_BIAS;
                const float mantissa = 1.0f + static_cast<float>(mantissa_bits) / (1 << MANTISSA_BITS);

                const float result = mantissa * std::ldexp(1.0f, exp);
                return negative ? -result : result;
            }
        };

        class FP8E5M2 {
        public:
            uint8_t value;

            NOVA_HD FP8E5M2()
                : value(0) {}

            NOVA_HD explicit FP8E5M2(float f)
                : value(float_to_fp8(f)) {}

            NOVA_HD explicit operator float() const { return fp8_to_float(value); }

            NOVA_HD static FP8E5M2 from_bits(uint8_t bits) {
                FP8E5M2 result;
                result.value = bits;
                return result;
            }

            NOVA_HD uint8_t to_bits() const { return value; }

            static constexpr uint8_t POS_INF = 0x7C;
            static constexpr uint8_t NEG_INF = 0xFC;
            static constexpr uint8_t NAN_VAL = 0x7D;
            static constexpr uint8_t NEG_ZERO = 0x80;

            static constexpr float MAX_NORMAL = 57344.0f;
            static constexpr float MIN_NORMAL = 1.0f / 16384.0f;
            static constexpr int EXP_BIAS = 15;
            static constexpr int MANTISSA_BITS = 2;

        private:
            NOVA_HD static uint8_t float_to_fp8(float f) {
                const uint32_t raw_bits = detail::float_bits(f);
                const uint32_t magnitude = raw_bits & 0x7FFFFFFFu;
                const bool negative = (f < 0.0f) || (magnitude == 0u && (raw_bits & 0x80000000u) != 0u);
                const uint32_t sign = negative ? 0x80u : 0u;
                if (magnitude == 0u) {
                    return static_cast<uint8_t>(sign);
                }

                f = std::abs(f);

                if (magnitude == 0x7F800000u) {
                    return static_cast<uint8_t>(sign | POS_INF);
                }
                if (magnitude > 0x7F800000u) {
                    return NAN_VAL;
                }

                int exp;
                float mantissa = std::frexp(f, &exp);
                exp += EXP_BIAS - 1;

                if (exp <= 0) {
                    // Subnormal: field = value / 2^(1-BIAS-MANTISSA_BITS), stored with
                    // exponent field 0.
                    const float step = std::ldexp(1.0f, 1 - EXP_BIAS - MANTISSA_BITS);
                    const int field = static_cast<int>(std::lround(f / step));
                    if (field <= 0) {
                        return sign;
                    }
                    if (field >= (1 << MANTISSA_BITS)) {
                        // Rounding reached the smallest normal value.
                        return sign | static_cast<uint8_t>(1 << MANTISSA_BITS);
                    }
                    return sign | static_cast<uint8_t>(field);
                }

                if (exp >= 31) {
                    return sign | POS_INF;
                }

                mantissa = mantissa * 2.0f - 1.0f;
                mantissa = mantissa * (1 << MANTISSA_BITS);

                uint8_t exp_bits = static_cast<uint8_t>(exp) << MANTISSA_BITS;
                uint8_t mantissa_bits = static_cast<uint8_t>(std::round(mantissa));

                if (mantissa_bits >= (1 << MANTISSA_BITS)) {
                    mantissa_bits = 0;
                    ++exp;
                    if (exp >= 31) {
                        return sign | POS_INF;
                    }
                    exp_bits = static_cast<uint8_t>(exp) << MANTISSA_BITS;
                }

                return sign | exp_bits | mantissa_bits;
            }

            NOVA_HD static float fp8_to_float(uint8_t bits) {
                if (bits == 0) {
                    return 0.0f;
                }
                if (bits == NEG_ZERO) {
                    return -0.0f;
                }

                const bool negative = (bits & 0x80) != 0;
                const int exp_bits = (bits >> MANTISSA_BITS) & 0x1F;
                const int mantissa_bits = bits & ((1 << MANTISSA_BITS) - 1);

                // Every exponent-all-ones pattern is non-finite; only mantissa zero is
                // infinity, the remaining patterns are NaN (matching IEEE E5M2).
                if (exp_bits == 0x1F) {
                    if (mantissa_bits == 0) {
                        return negative ? -__builtin_huge_valf() : __builtin_huge_valf();
                    }
                    return negative ? -__builtin_nanf("") : __builtin_nanf("");
                }

                // exp_bits == 0 is the subnormal form 0.<mantissa> * 2^(1-BIAS).
                if (exp_bits == 0) {
                    const float sub = static_cast<float>(mantissa_bits) * std::ldexp(1.0f, 1 - EXP_BIAS - MANTISSA_BITS);
                    return negative ? -sub : sub;
                }

                const int exp = exp_bits - EXP_BIAS;
                const float mantissa = 1.0f + static_cast<float>(mantissa_bits) / (1 << MANTISSA_BITS);
                const float result = mantissa * std::ldexp(1.0f, exp);
                return negative ? -result : result;
            }
        };

        template <typename T>
        struct is_fp8_type : std::false_type {};

        template <>
        struct is_fp8_type<FP8E4M3> : std::true_type {};

        template <>
        struct is_fp8_type<FP8E5M2> : std::true_type {};

        template <typename T>
        inline constexpr bool is_fp8_type_v = is_fp8_type<T>::value;

    }  // namespace quantize
}  // namespace nova

#endif  // NOVA_CUDA_QUANTIZE_FP8_TYPES_HPP
