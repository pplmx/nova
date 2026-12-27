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
#include <limits>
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
            if (!(scale_a > 0.0f) || !std::isfinite(scale_a)) {
                throw std::invalid_argument("QuantizedMatmul::forward: a.scale must be finite and positive");
            }
            if (!(scale_b > 0.0f) || !std::isfinite(scale_b)) {
                throw std::invalid_argument("QuantizedMatmul::forward: b.scale must be finite and positive");
            }
            const float zero_a = a.metadata().zero_point;
            const float zero_b = b.metadata().zero_point;
            if (!std::isfinite(zero_a) || !std::isfinite(zero_b)) {
                throw std::invalid_argument("QuantizedMatmul::forward: zero points must be finite");
            }
            const double output_scale = static_cast<double>(scale_a) * static_cast<double>(scale_b);
            if (!(output_scale > 0.0) || !std::isfinite(output_scale)) {
                throw std::invalid_argument("QuantizedMatmul::forward: combined input scale must be finite and positive");
            }

            // QuantizedTensor::ToFloat() defines real = q * scale + zero_point. Expanding
            // both affine operands gives the exact dot product in double precision:
            // scale_a*scale_b*A.B + scale_a*z_b*sum(A) + z_a*scale_b*sum(B) + k*z_a*z_b.
            std::vector<double> row_sums(static_cast<size_t>(m), 0.0);
            std::vector<double> col_sums(static_cast<size_t>(n), 0.0);
            for (int i = 0; i < m; ++i) {
                double sum = 0.0;
                for (int p = 0; p < k; ++p) {
                    sum += static_cast<double>(a_data[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(p)]);
                }
                row_sums[static_cast<size_t>(i)] = sum;
            }
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int p = 0; p < k; ++p) {
                    sum += static_cast<double>(b_data[static_cast<size_t>(p) * static_cast<size_t>(n) + static_cast<size_t>(j)]);
                }
                col_sums[static_cast<size_t>(j)] = sum;
            }

            std::vector<double> real_values(output_count, 0.0);
            double max_abs_real = 0.0;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    int64_t sum = 0;
                    for (int p = 0; p < k; ++p) {
                        sum += static_cast<int64_t>(a_data[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(p)])
                               * static_cast<int64_t>(b_data[static_cast<size_t>(p) * static_cast<size_t>(n) + static_cast<size_t>(j)]);
                    }
                    const size_t index = static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j);
                    const double real = output_scale * static_cast<double>(sum) + static_cast<double>(scale_a) * static_cast<double>(zero_b) * row_sums[static_cast<size_t>(i)]
                                        + static_cast<double>(zero_a) * static_cast<double>(scale_b) * col_sums[static_cast<size_t>(j)]
                                        + static_cast<double>(k) * static_cast<double>(zero_a) * static_cast<double>(zero_b);
                    real_values[index] = real;
                    max_abs_real = std::max(max_abs_real, std::abs(real));
                }
            }

            // The int8 output is symmetric (zero point 0), so its scale covers the largest
            // real accumulator magnitude over the full int8 range.
            float result_scale = 1.0f;
            if (max_abs_real > 0.0) {
                const double scaled = max_abs_real / 127.0;
                if (!(scaled > 0.0) || !std::isfinite(scaled) || scaled > static_cast<double>(std::numeric_limits<float>::max())) {
                    throw std::runtime_error("QuantizedMatmul::forward: computed output scale is not representable");
                }
                result_scale = static_cast<float>(scaled);
                if (!(result_scale > 0.0f) || !std::isfinite(result_scale)) {
                    throw std::runtime_error("QuantizedMatmul::forward: computed output scale is not representable");
                }
            }
            const double inverse_result_scale = 1.0 / static_cast<double>(result_scale);

            for (size_t index = 0; index < output_count; ++index) {
                double value = real_values[index] * inverse_result_scale;
                value = std::max(-127.0, std::min(127.0, value));
                output_data[index] = static_cast<int8_t>(std::lround(value));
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
