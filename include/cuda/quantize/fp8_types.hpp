/**
 * @file fp8_types.hpp
 * @brief FP8 floating point type definitions
 * @defgroup fp8_types FP8 Types
 * @ingroup quantize
 *
 * Provides IEEE-like FP8 type definitions:
 * - FP8E4M3: 4-bit exponent, 3-bit mantissa (E4M3)
 * - FP8E5M2: 5-bit exponent, 2-bit mantissa (E5M2)
 *
 * Compatible with NVIDIA H100/H200 FP8 support.
 *
 * @see fp8_kernels.hpp For conversion kernels
 */

#ifndef NOVA_CUDA_QUANTIZE_FP8_TYPES_HPP
#define NOVA_CUDA_QUANTIZE_FP8_TYPES_HPP

#include <type_traits>
#include <cmath>
#include <cstdint>
#include <algorithm>

// <cuda/std/limits> used to be here for numeric_limits in fp8_to_float(), which is __host__
// __device__. std::numeric_limits is not available in device code, but the two values needed are:
// __builtin_huge_valf() and __builtin_nanf(""), both nvcc built-ins. Dropping the libcu++ include is
// worth doing because including anything under <cuda/std/> creates a cuda::std namespace, and every
// Nova header that writes unqualified `std::` inside namespace cuda:: then resolves it there instead
// of to ::std. See docs/include-order.md -- this header was the only place in the tree that pulled
// libcu++ in.

#if defined(__CUDA_ARCH__)
#define NOVA_HD __host__ __device__
#else
#define NOVA_HD
#endif

namespace nova {
    namespace quantize {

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

            /// This encoding is NOT OCP FP8 E4M3, and the difference is easy to trip over.
            ///
            /// OCP E4M3 uses exponent 15 for finite values and spends only the all-ones mantissa on
            /// NaN, so its range runs to 448:
            ///
            ///     OCP          0x78..0x7E = 256..448 finite, 0x7F = NaN, no infinity at all
            ///     this file    0x7C = inf, 0x7D = NaN, and 240 is the largest finite value
            ///
            /// Everything from 256 to 448 is therefore unrepresentable here and saturates to
            /// infinity. Measured: 256, 288, 320, 352, 384, 416 and 448 all encode as 0x7C and
            /// decode as inf. A caller that assumes the OCP layout -- a reasonable assumption given
            /// the E4M3 name -- will see infinities where it expected finite values in the top
            /// binade, and its guard for `x > 448` will never fire.
            ///
            /// This is a deliberate encoding, not a bug being excused: fp8_kernels_test.cpp pins
            /// the saturation behaviour ("the format saturates to infinity rather than clamping to a
            /// finite value"), and code outside this header reads POS_INF and NAN_VAL. Changing it
            /// would change what every quantised tensor means, so it needs a decision about the
            /// format rather than a fix. What was missing is this note: the constants below carried
            /// no explanation anywhere in the tree except one test comment about a different case.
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
                bool negative = (f < 0) || (f == 0 && std::signbit(f));
                uint32_t sign = negative ? 0x80 : 0;
                if (f == 0.0f || f == -0.0f) {
                    return sign;
                }

                f = std::abs(f);

                if (std::isinf(f)) {
                    return sign | POS_INF;
                }
                if (std::isnan(f)) {
                    return NAN_VAL;
                }

                int exp;
                float mantissa = std::frexp(f, &exp);
                exp += EXP_BIAS - 1;

                if (exp <= 0) {
                    // Subnormal: a multiple of 2^(1-BIAS) with the exponent field 0, so
                    // the stored field is value / 2^(1-BIAS). Folding the exponent into
                    // the mantissa bits (the old expression) leaked it into the top
                    // bits and produced a wrong magnitude for every subnormal input.
                    // Subnormal step = 2^(1-BIAS-MANTISSA_BITS), i.e. the fraction
                    // granularity of the smallest binade.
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

                // Rounding the fraction can carry into the exponent: 1.9545 rounds to
                // fraction 8 in a 3-bit field, which is the first value of the NEXT
                // binade. Masking it to 0 and leaving the exponent alone silently
                // encoded 1.0 instead of the nearest representable 2.0.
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

                // exp_bits == 0 encodes 0.<mantissa> * 2^(1-BIAS), not
                // 1.<mantissa> * 2^(-BIAS): decoding it with the normal formula turned
                // small values into much larger ones.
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
            static constexpr float MIN_NORMAL = 5.9604644775390625e-5f;
            static constexpr int EXP_BIAS = 15;
            static constexpr int MANTISSA_BITS = 2;

        private:
            NOVA_HD static uint8_t float_to_fp8(float f) {
                bool negative = (f < 0) || (f == 0 && std::signbit(f));
                uint32_t sign = negative ? 0x80 : 0;
                if (f == 0.0f || f == -0.0f) {
                    return sign;
                }

                f = std::abs(f);

                if (std::isinf(f)) {
                    return sign | POS_INF;
                }
                if (std::isnan(f)) {
                    return NAN_VAL;
                }

                int exp;
                float mantissa = std::frexp(f, &exp);
                exp += EXP_BIAS - 1;

                if (exp <= 0) {
                    // Subnormal: a multiple of 2^(1-BIAS-MANTISSA_BITS) with exponent field
                    // 0. The old body folded the exponent into the top bits and masked with
                    // 0x7F, so the result set exponent bits as well: measured with the real
                    // header, FP8E5M2(2^-16) produced bits 0x10 and decoded to 2^-11, 32x
                    // the input. The E4M3 path was fixed for the same mistake; this one was
                    // found by the bounded model in tools/formal/formal/fp8.py and
                    // reproduced by its host probe.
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
                int exp_bits = (bits >> MANTISSA_BITS) & 0x1F;
                uint8_t mantissa_bits = bits & ((1 << MANTISSA_BITS) - 1);

                // exp_bits == 0 is the subnormal form 0.<mantissa> * 2^(1-BIAS), not
                // 1.<mantissa> * 2^(-BIAS). The decoder had no such branch, so 0x01 decoded
                // to 3.81469727e-05 instead of 1.52587891e-05 and every subnormal pattern was
                // 2x-2.5x too large. Found by the same FP8 model.
                if (exp_bits == 0) {
                    const float sub = static_cast<float>(mantissa_bits) * std::ldexp(1.0f, 1 - EXP_BIAS - MANTISSA_BITS);
                    return negative ? -sub : sub;
                }

                int exp = exp_bits - EXP_BIAS;
                float mantissa = 1.0f + static_cast<float>(mantissa_bits) / (1 << MANTISSA_BITS);

                float result = mantissa * std::ldexp(1.0f, exp);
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
