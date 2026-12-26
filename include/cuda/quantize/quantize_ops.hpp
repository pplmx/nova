/**
 * @file quantize_ops.hpp
 * @brief Core quantization operations
 * @defgroup quantize_ops Quantization Operations
 * @ingroup quantize
 *
 * Quantized matrix multiplication and mixed-precision helpers.
 */

#ifndef NOVA_CUDA_QUANTIZE_OPS_HPP
#define NOVA_CUDA_QUANTIZE_OPS_HPP

#include <cuda/quantize/quantize_tensor.hpp>
#include <algorithm>
#include <utility>
#include <cuda/quantize/qat.hpp>
#include <vector>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace nova {
    namespace quantize {

        // Precision is defined in qat.hpp and shared across quantize headers.

        /**
         * @brief Quantized matrix multiplication
         * @class QuantizedMatmul
         * @ingroup quantize_ops
         */
        class QuantizedMatmul {
        public:
            /**
             * @brief Forward pass of quantized matmul
             * @param a Quantized input A
             * @param[out] c Output accumulator
             */
            static void forward(const QuantizedInt8& a, const QuantizedInt8& b, QuantizedInt8& output, int m, int k, int n);

            static std::vector<float> mixed_precision(const float* a, const int8_t* b, const float* scale_b, int m, int k, int n, Precision output_precision);
        };

        inline void QuantizedMatmul::forward(const QuantizedInt8& a, const QuantizedInt8& b, QuantizedInt8& output, int m, int k, int n) {
            if (m <= 0 || k <= 0 || n <= 0) {
                throw std::invalid_argument("QuantizedMatmul::forward: m, k and n must be positive");
            }
            if (a.size() < static_cast<size_t>(m) * static_cast<size_t>(k) || b.size() < static_cast<size_t>(k) * static_cast<size_t>(n)) {
                throw std::invalid_argument("QuantizedMatmul::forward: input tensors are smaller than m*k / k*n");
            }
            const int8_t* a_data = a.data();
            const int8_t* b_data = b.data();
            const size_t output_count = static_cast<size_t>(m) * static_cast<size_t>(n);
            std::vector<int8_t> output_data(output_count);

            const float scale_a = a.metadata().scale;
            const float scale_b = b.metadata().scale;
            const float output_scale = scale_a * scale_b;

            // The accumulator holds the integer dot product; real = scale_a * scale_b
            // * int_sum. The int8 output needs its own scale derived from the largest
            // accumulator magnitude so the full int8 range is used.
            std::vector<int64_t> int_sums(output_count, 0);
            int64_t max_abs_sum = 0;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    int64_t sum = 0;
                    for (int p = 0; p < k; ++p) {
                        sum += static_cast<int32_t>(a_data[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(p)])
                               * static_cast<int32_t>(b_data[static_cast<size_t>(p) * static_cast<size_t>(n) + static_cast<size_t>(j)]);
                    }
                    int_sums[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = sum;
                    max_abs_sum = std::max(max_abs_sum, sum < 0 ? -sum : sum);
                }
            }

            // real_max = output_scale * max_abs_sum must fit in 127 * out_scale, so
            // out_scale = scale_a * scale_b * max_abs_sum / 127.
            float result_scale = (max_abs_sum > 0) ? (output_scale * static_cast<float>(max_abs_sum) / 127.0f) : 1.0f;
            if (!(result_scale > 0.0f) || !std::isfinite(result_scale)) {
                result_scale = 1.0f;
            }
            const float inverse_result_scale = 1.0f / result_scale;

            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    const float real = static_cast<float>(int_sums[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)]) * output_scale;
                    float value = real * inverse_result_scale;
                    value = std::max(-127.0f, std::min(127.0f, value));
                    output_data[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = static_cast<int8_t>(std::lround(value));
                }
            }

            QuantizationMetadata meta = a.metadata();
            meta.scale = result_scale;
            meta.zero_point = 0.0f;
            output = QuantizedInt8(std::move(output_data), meta, {m, n});
        }

        inline std::vector<float> QuantizedMatmul::mixed_precision(const float* a, const int8_t* b, const float* scale_b, int m, int k, int n, Precision output_precision) {
            (void)output_precision;
            if (m <= 0 || k <= 0 || n <= 0) {
                throw std::invalid_argument("QuantizedMatmul::mixed_precision: m, k and n must be positive");
            }
            if (a == nullptr || b == nullptr || scale_b == nullptr) {
                throw std::invalid_argument("QuantizedMatmul::mixed_precision: inputs must not be null");
            }
            std::vector<float> output(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0f);

            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    float sum = 0.0f;
                    for (int p = 0; p < k; ++p) {
                        const float b_val = static_cast<float>(b[static_cast<size_t>(p) * static_cast<size_t>(n) + static_cast<size_t>(j)]) * scale_b[p];
                        sum += a[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(p)] * b_val;
                    }
                    output[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = sum;
                }
            }

            return output;
        }

        inline void quantized_matmul(const QuantizedInt8& a, const QuantizedInt8& b, QuantizedInt8& output, int m, int k, int n) {
            QuantizedMatmul::forward(a, b, output, m, k, n);
        }

        inline std::vector<float> mixed_precision_matmul(const float* a, const int8_t* b, const float* scale_b, int m, int k, int n, Precision precision = Precision::FP32) {
            return QuantizedMatmul::mixed_precision(a, b, scale_b, m, k, n, precision);
        }

    }  // namespace quantize
}  // namespace nova

#endif  // NOVA_CUDA_QUANTIZE_OPS_HPP
