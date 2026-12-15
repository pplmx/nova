#include <cuda/quantize/fp8_gemm.hpp>
#include <cuda/quantize/fp8_types.hpp>

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>

namespace nova {
    namespace quantize {
        namespace test {

            class FP8GEMMTest : public ::testing::Test {
            protected:
                void SetUp() override {
                    cudaError_t err = cudaSetDevice(0);
                    if (err != cudaSuccess) {
                        GTEST_SKIP() << "CUDA not available";
                    }
                }

                static constexpr float kTol = 0.05f;

                float relative_error(float original, float recovered) {
                    if (std::abs(original) < 1e-6f) {
                        return 0.0f;
                    }
                    return std::abs(original - recovered) / std::abs(original);
                }

                void fill_random_fp32(std::vector<float>& vec, float scale = 1.0f) {
                    for (auto& v : vec) {
                        v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * scale;
                    }
                }

                std::vector<FP8E4M3> convert_to_fp8e4m3(const std::vector<float>& vec) {
                    std::vector<FP8E4M3> result(vec.size());
                    for (size_t i = 0; i < vec.size(); ++i) {
                        result[i] = FP8E4M3(vec[i]);
                    }
                    return result;
                }

                void reference_gemm(const float* a, const float* b, float* c, int m, int k, int n) {
                    for (int i = 0; i < m; ++i) {
                        for (int j = 0; j < n; ++j) {
                            float sum = 0.0f;
                            for (int p = 0; p < k; ++p) {
                                sum += a[i * k + p] * b[p * n + j];
                            }
                            c[i * n + j] = sum;
                        }
                    }
                }

                template <typename T>
                std::vector<float> run_forward_gemm(const std::vector<T>& a, const std::vector<T>& b, int m, int k, int n, float scale_a, float scale_b, float scale_out) {
                    T* d_a = nullptr;
                    T* d_b = nullptr;
                    float* d_c = nullptr;
                    const size_t a_bytes = a.size() * sizeof(T);
                    const size_t b_bytes = b.size() * sizeof(T);
                    const size_t c_bytes = static_cast<size_t>(m) * n * sizeof(float);
                    std::vector<float> output;
                    if (cudaMalloc(&d_a, a_bytes) != cudaSuccess || cudaMalloc(&d_b, b_bytes) != cudaSuccess || cudaMalloc(&d_c, c_bytes) != cudaSuccess) {
                        return output;
                    }
                    bool ok =
                        cudaMemcpy(d_a, a.data(), a_bytes, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(d_b, b.data(), b_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
                    if (ok) {
                        if constexpr (std::is_same_v<T, FP8E4M3>) {
                            FP8GEMM::forward(d_a, d_b, d_c, m, k, n, FP8GEMM::Config(scale_a, scale_b, scale_out), 0);
                        } else {
                            FP8E5M2GEMM::forward(d_a, d_b, d_c, m, k, n, FP8E5M2GEMM::Config(scale_a, scale_b, scale_out), 0);
                        }
                        ok = cudaDeviceSynchronize() == cudaSuccess;
                    }
                    if (ok) {
                        output.resize(static_cast<size_t>(m) * n);
                        ok = cudaMemcpy(output.data(), d_c, c_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
                    }
                    cudaFree(d_a);
                    cudaFree(d_b);
                    cudaFree(d_c);
                    if (!ok) {
                        output.clear();
                    }
                    return output;
                }

                template <typename T>
                std::vector<float> reference_gemm_decoded(const std::vector<T>& a, const std::vector<T>& b, int m, int k, int n, float scale_a, float scale_b, float scale_out) {
                    std::vector<float> reference(static_cast<size_t>(m) * n);
                    for (int row = 0; row < m; ++row) {
                        for (int col = 0; col < n; ++col) {
                            double sum = 0.0;
                            for (int idx = 0; idx < k; ++idx) {
                                const float av = static_cast<float>(a[static_cast<size_t>(row) * k + idx]);
                                const float bv = static_cast<float>(b[static_cast<size_t>(idx) * n + col]);
                                sum += static_cast<double>(av * scale_a) * static_cast<double>(bv * scale_b);
                            }
                            reference[static_cast<size_t>(row) * n + col] = static_cast<float>(sum * scale_out);
                        }
                    }
                    return reference;
                }

                template <typename T>
                std::vector<T> deterministic_fp8_values(size_t count, int salt) {
                    std::vector<T> values(count);
                    for (size_t i = 0; i < count; ++i) {
                        const int bucket = static_cast<int>((i * 37 + static_cast<size_t>(salt) * 11) % 17) - 8;
                        values[i] = T(static_cast<float>(bucket) * 0.125f);
                    }
                    return values;
                }
            };
            // forward() derives both grid dimensions from m and n:
            //
            //     dim3 grid_dim((n + BLOCK_SIZE - 1) / BLOCK_SIZE, (m + BLOCK_SIZE - 1) / BLOCK_SIZE);
            //
            // With m or n at zero that is a zero-sized grid, which CUDA rejects -- and the only reaction
            // here is a fprintf to stderr followed by a normal return, so the caller gets no error at all.
            // A negative dimension produces a negative grid, which the dim3 constructor takes as unsigned.
            // backward() has the same two launches and no check either.
            TEST_F(FP8GEMMTest, RejectsNonPositiveDimensions) {
                int device_count = 0;
                if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
                    (void)cudaGetLastError();
                    GTEST_SKIP() << "no CUDA device";
                }
                (void)cudaGetLastError();

                FP8GEMM::Config config;
                auto* null_a = static_cast<const FP8E4M3*>(nullptr);
                auto* null_c = static_cast<float*>(nullptr);

                EXPECT_THROW(FP8GEMM::forward(null_a, null_a, null_c, 0, 4, 4, config, nullptr), std::invalid_argument) << "m == 0 asks for a zero-row grid";
                EXPECT_THROW(FP8GEMM::forward(null_a, null_a, null_c, 4, 4, 0, config, nullptr), std::invalid_argument) << "n == 0 asks for a zero-column grid";
                EXPECT_THROW(FP8GEMM::forward(null_a, null_a, null_c, -1, 4, 4, config, nullptr), std::invalid_argument) << "a negative dimension cannot size a grid";

                EXPECT_THROW(FP8GEMM::backward(null_a, null_a, null_a, null_c, null_c, 0, 4, 4, config, nullptr), std::invalid_argument);
                EXPECT_THROW(FP8GEMM::backward(null_a, null_a, null_a, null_c, null_c, 4, 0, 4, config, nullptr), std::invalid_argument);

                (void)cudaGetLastError();
            }

            // FP8E5M2GEMM::forward shares FP8GEMM::forward's geometry -- both grid dimensions come from m
            // and n -- and was the entry left out when its sibling gained a dimension check. Same symptom: a
            // zero-sized grid is rejected by CUDA and the error was printed to stderr rather than raised.
            TEST_F(FP8GEMMTest, E5M2RejectsNonPositiveDimensions) {
                int device_count = 0;
                if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
                    (void)cudaGetLastError();
                    GTEST_SKIP() << "no CUDA device";
                }
                (void)cudaGetLastError();

                FP8E5M2GEMM::Config config;
                auto* null_a = static_cast<const FP8E5M2*>(nullptr);
                auto* null_c = static_cast<float*>(nullptr);

                EXPECT_THROW(FP8E5M2GEMM::forward(null_a, null_a, null_c, 0, 4, 4, config, nullptr), std::invalid_argument);
                EXPECT_THROW(FP8E5M2GEMM::forward(null_a, null_a, null_c, 4, 4, 0, config, nullptr), std::invalid_argument);
                EXPECT_THROW(FP8E5M2GEMM::forward(null_a, null_a, null_c, -1, 4, 4, config, nullptr), std::invalid_argument);

                (void)cudaGetLastError();
            }

            TEST_F(FP8GEMMTest, SmallMatrixMultiplication) {
                int m = 4, k = 4, n = 4;

                std::vector<float> a(m * k), b(k * n), c_ref(m * n);

                a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};

                b = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};

                reference_gemm(a.data(), b.data(), c_ref.data(), m, k, n);

                auto a_fp8 = convert_to_fp8e4m3(a);
                auto b_fp8 = convert_to_fp8e4m3(b);

                std::vector<float> c_gpu(m * n, 0.0f);

                float *d_a, *d_b, *d_c;
                cudaMalloc(&d_a, m * k * sizeof(FP8E4M3));
                cudaMalloc(&d_b, k * n * sizeof(FP8E4M3));
                cudaMalloc(&d_c, m * n * sizeof(float));

                cudaMemcpy(d_a, a_fp8.data(), m * k * sizeof(FP8E4M3), cudaMemcpyHostToDevice);
                cudaMemcpy(d_b, b_fp8.data(), k * n * sizeof(FP8E4M3), cudaMemcpyHostToDevice);

                FP8GEMM::Config config;
                config.scale_a = 1.0f;
                config.scale_b = 1.0f;
                config.scale_out = 1.0f;

                FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);

                cudaMemcpy(c_gpu.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);

                for (int i = 0; i < m * n; ++i) {
                    float rel_err = relative_error(c_ref[i], c_gpu[i]);
                    EXPECT_LE(rel_err, kTol) << "Mismatch at index " << i;
                }

                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
            }

            TEST_F(FP8GEMMTest, IdentityMatrix) {
                int m = 8, k = 8, n = 8;

                std::vector<float> a(m * k), b(k * n), c_ref(m * n);

                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < k; ++j) {
                        a[i * k + j] = (i == j) ? 1.0f : 0.0f;
                    }
                }

                for (int i = 0; i < k; ++i) {
                    for (int j = 0; j < n; ++j) {
                        b[i * n + j] = (i == j) ? 1.0f : 0.0f;
                    }
                }

                reference_gemm(a.data(), b.data(), c_ref.data(), m, k, n);

                auto a_fp8 = convert_to_fp8e4m3(a);
                auto b_fp8 = convert_to_fp8e4m3(b);

                std::vector<float> c_gpu(m * n, 0.0f);

                float *d_a, *d_b, *d_c;
                cudaMalloc(&d_a, m * k * sizeof(FP8E4M3));
                cudaMalloc(&d_b, k * n * sizeof(FP8E4M3));
                cudaMalloc(&d_c, m * n * sizeof(float));

                cudaMemcpy(d_a, a_fp8.data(), m * k * sizeof(FP8E4M3), cudaMemcpyHostToDevice);
                cudaMemcpy(d_b, b_fp8.data(), k * n * sizeof(FP8E4M3), cudaMemcpyHostToDevice);

                FP8GEMM::Config config;

                FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);

                cudaMemcpy(c_gpu.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);

                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < n; ++j) {
                        float expected = (i == j) ? 1.0f : 0.0f;
                        float rel_err = relative_error(expected, c_gpu[i * n + j]);
                        EXPECT_LE(rel_err, kTol) << "Mismatch at [" << i << "," << j << "]";
                    }
                }

                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
            }

            // Random inputs exercise the whole quantize-then-multiply path. The
            // reference is built from the QUANTIZED inputs, not the originals.
            //
            // The two differ, and by a lot: E4M3 keeps 3 mantissa bits, so each
            // operand is rounded by up to ~3% and the relative error of a
            // k=16 dot product is heavy-tailed near cancellation -- measured
            // worst case over 20000 random pairs, 553. It is bounded only by
            // |sum| >= 1e-4, the guard below. Comparing against the unquantized
            // product therefore cannot be made to pass with any tolerance that
            // still means something, which is why this case sat DISABLED_ and
            // reported a "2.12 > 2" failure when run.
            //
            // Against the quantized reference the kernel is exact: measured max
            // relative error 0.000000, i.e. the GEMM computes sum(q(a)*q(b)) in
            // fp32 with no drift of its own.
            TEST_F(FP8GEMMTest, RandomMatrices) {
                int m = 16, k = 16, n = 16;

                std::vector<float> a(m * k), b(k * n), c_ref(m * n);

                fill_random_fp32(a, 1.0f);
                fill_random_fp32(b, 1.0f);

                auto a_fp8 = convert_to_fp8e4m3(a);
                auto b_fp8 = convert_to_fp8e4m3(b);

                // The GEMM never sees a[] and b[]; it sees their FP8 encodings. The
                // reference has to start from the same values or it is comparing the
                // kernel against a different problem.
                std::vector<float> a_q(a.size()), b_q(b.size());
                for (size_t i = 0; i < a.size(); ++i) {
                    a_q[i] = static_cast<float>(a_fp8[i]);
                }
                for (size_t i = 0; i < b.size(); ++i) {
                    b_q[i] = static_cast<float>(b_fp8[i]);
                }
                reference_gemm(a_q.data(), b_q.data(), c_ref.data(), m, k, n);

                std::vector<float> c_gpu(m * n, 0.0f);

                float *d_a, *d_b, *d_c;
                cudaMalloc(&d_a, m * k * sizeof(FP8E4M3));
                cudaMalloc(&d_b, k * n * sizeof(FP8E4M3));
                cudaMalloc(&d_c, m * n * sizeof(float));

                cudaMemcpy(d_a, a_fp8.data(), m * k * sizeof(FP8E4M3), cudaMemcpyHostToDevice);
                cudaMemcpy(d_b, b_fp8.data(), k * n * sizeof(FP8E4M3), cudaMemcpyHostToDevice);

                FP8GEMM::Config config;

                FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);

                cudaMemcpy(c_gpu.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);

                float max_rel_err = 0.0f;
                for (int i = 0; i < m * n; ++i) {
                    if (std::abs(c_ref[i]) < 1e-4f) {
                        continue;
                    }
                    float rel_err = relative_error(c_ref[i], c_gpu[i]);
                    max_rel_err = std::max(max_rel_err, rel_err);
                }

                // The measured value is 0 against this reference; 1e-5 leaves room for
                // fp32 accumulation order without accepting a real deviation.
                EXPECT_LE(max_rel_err, 1e-5f) << "Max relative error: " << max_rel_err;

                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
            }

            TEST_F(FP8GEMMTest, ConfigScaling) {
                int m = 4, k = 4, n = 4;

                std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f};

                std::vector<float> b = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};

                auto a_fp8 = convert_to_fp8e4m3(a);
                auto b_fp8 = convert_to_fp8e4m3(b);

                float *d_a, *d_b, *d_c;
                cudaMalloc(&d_a, m * k * sizeof(FP8E4M3));
                cudaMalloc(&d_b, k * n * sizeof(FP8E4M3));
                cudaMalloc(&d_c, m * n * sizeof(float));

                cudaMemcpy(d_a, a_fp8.data(), m * k * sizeof(FP8E4M3), cudaMemcpyHostToDevice);
                cudaMemcpy(d_b, b_fp8.data(), k * n * sizeof(FP8E4M3), cudaMemcpyHostToDevice);

                {
                    FP8GEMM::Config config;
                    config.scale_a = 1.0f;
                    config.scale_b = 1.0f;
                    config.scale_out = 1.0f;

                    FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);

                    std::vector<float> c1(m * n);
                    cudaMemcpy(c1.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);

                    for (int i = 0; i < m; ++i) {
                        for (int j = 0; j < n; ++j) {
                            if (i == j) {
                                EXPECT_NEAR(c1[i * n + j], static_cast<float>(i + 1), 1.0f);
                            }
                        }
                    }
                }

                {
                    FP8GEMM::Config config;
                    config.scale_a = 2.0f;
                    config.scale_b = 0.5f;
                    config.scale_out = 1.0f;

                    FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);

                    std::vector<float> c2(m * n);
                    cudaMemcpy(c2.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);
                }

                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
            }

            TEST_F(FP8GEMMTest, WorkspaceSizeQuery) {
                int m = 128, k = 256, n = 128;

                FP8GEMM::Config config;

                size_t workspace = FP8GEMM::get_workspace_size(m, k, n, config);

                EXPECT_GE(workspace, static_cast<size_t>(m * k * sizeof(FP8E4M3)));
                EXPECT_GE(workspace, static_cast<size_t>(k * n * sizeof(FP8E4M3)));
                EXPECT_GE(workspace, static_cast<size_t>(m * n * sizeof(float)));
            }

            // Regression: backward() had no test, and both gradients were wrong. For C = A(m x k) * B(k x n)
            // with upstream gradient G(m x n):
            //   grad_a = G * B^T   (m x k)
            //   grad_b = A^T * G   (k x n)
            // The implementation computed grad_a as G * B (correct only when B happens to be symmetric)
            // and grad_b as G^T * A (transposed). Measured with A = B = [[1,2],[3,4]], G = ones:
            // grad_b came back [[4,6],[4,6]] where [[4,4],[6,6]] is correct.
            //
            // The shapes here are deliberately non-square and B is deliberately asymmetric, because a
            // square symmetric B makes every one of those mistakes look correct.
            TEST_F(FP8GEMMTest, BackwardProducesBothGradientsForAnAsymmetricB) {
                constexpr int m = 2, k = 3, n = 2;
                const float a_values[m * k] = {1, 2, 3, 4, 5, 6};
                const float b_values[k * n] = {1, 2, 3, 4, 5, 6};
                const float g_values[m * n] = {1, 1, 1, 1};

                std::vector<FP8E4M3> a(a_values, a_values + m * k);
                std::vector<FP8E4M3> b(b_values, b_values + k * n);
                std::vector<FP8E4M3> g(g_values, g_values + m * n);

                FP8E4M3* d_a = nullptr;
                FP8E4M3* d_b = nullptr;
                FP8E4M3* d_g = nullptr;
                float* d_grad_a = nullptr;
                float* d_grad_b = nullptr;
                ASSERT_EQ(cudaMalloc(&d_a, m * k), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_b, k * n), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_g, m * n), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_grad_a, m * k * sizeof(float)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_grad_b, k * n * sizeof(float)), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_a, a.data(), m * k, cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_b, b.data(), k * n, cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_g, g.data(), m * n, cudaMemcpyHostToDevice), cudaSuccess);

                nova::quantize::FP8GEMM::backward(d_g, d_a, d_b, d_grad_a, d_grad_b, m, k, n, nova::quantize::FP8GEMM::Config {});
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                std::vector<float> grad_a(m * k, 0.0f);
                std::vector<float> grad_b(k * n, 0.0f);
                ASSERT_EQ(cudaMemcpy(grad_a.data(), d_grad_a, m * k * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(grad_b.data(), d_grad_b, k * n * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_g);
                cudaFree(d_grad_a);
                cudaFree(d_grad_b);

                // Reference computed from the decoded values, so this checks the GEMM and not the format.
                auto decode = [](const FP8E4M3& v) { return static_cast<float>(v); };
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < k; ++j) {
                        double expected = 0.0;
                        for (int p = 0; p < n; ++p) {
                            expected += static_cast<double>(decode(g[static_cast<size_t>(i) * n + p])) * decode(b[static_cast<size_t>(j) * n + p]);
                        }
                        EXPECT_NEAR(grad_a[static_cast<size_t>(i) * k + j], expected, 1e-3) << "grad_a at [" << i << "," << j << "]";
                    }
                }
                for (int i = 0; i < k; ++i) {
                    for (int j = 0; j < n; ++j) {
                        double expected = 0.0;
                        for (int p = 0; p < m; ++p) {
                            expected += static_cast<double>(decode(a[static_cast<size_t>(p) * k + i])) * decode(g[static_cast<size_t>(p) * n + j]);
                        }
                        EXPECT_NEAR(grad_b[static_cast<size_t>(i) * n + j], expected, 1e-3) << "grad_b at [" << i << "," << j << "]";
                    }
                }
            }

            // Forward scales each operand and the output: C = scale_out * (A * scale_a)(B * scale_b).
            // Gradients therefore carry the other operand's scale: grad_a = scale_out * scale_b *
            // (G B^T) and grad_b = scale_out * scale_a * (A^T G). The old backward passed scale_b
            // as grad_b's A scale and only looked correct when scale_a == scale_b.
            TEST_F(FP8GEMMTest, BackwardAppliesInputScalesToTheirOwnOperands) {
                constexpr int m = 2, k = 3, n = 2;
                constexpr float scale_a = 2.0f;
                constexpr float scale_b = 3.0f;
                constexpr float scale_out = 5.0f;
                const float a_values[m * k] = {1, 2, 3, 4, 5, 6};
                const float b_values[k * n] = {1, 2, 3, 4, 5, 6};
                const float g_values[m * n] = {1, 1, 1, 1};

                std::vector<FP8E4M3> a(a_values, a_values + m * k);
                std::vector<FP8E4M3> b(b_values, b_values + k * n);
                std::vector<FP8E4M3> g(g_values, g_values + m * n);

                FP8E4M3* d_a = nullptr;
                FP8E4M3* d_b = nullptr;
                FP8E4M3* d_g = nullptr;
                float* d_grad_a = nullptr;
                float* d_grad_b = nullptr;
                ASSERT_EQ(cudaMalloc(&d_a, m * k), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_b, k * n), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_g, m * n), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_grad_a, m * k * sizeof(float)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_grad_b, k * n * sizeof(float)), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_a, a.data(), m * k, cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_b, b.data(), k * n, cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_g, g.data(), m * n, cudaMemcpyHostToDevice), cudaSuccess);

                FP8GEMM::backward(d_g, d_a, d_b, d_grad_a, d_grad_b, m, k, n, FP8GEMM::Config(scale_a, scale_b, scale_out));
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                std::vector<float> grad_a(m * k, 0.0f);
                std::vector<float> grad_b(k * n, 0.0f);
                ASSERT_EQ(cudaMemcpy(grad_a.data(), d_grad_a, m * k * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(grad_b.data(), d_grad_b, k * n * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_g);
                cudaFree(d_grad_a);
                cudaFree(d_grad_b);

                auto decode = [](const FP8E4M3& v) { return static_cast<float>(v); };
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < k; ++j) {
                        double expected = 0.0;
                        for (int p = 0; p < n; ++p) {
                            expected += static_cast<double>(decode(g[static_cast<size_t>(i) * n + p])) * decode(b[static_cast<size_t>(j) * n + p]);
                        }
                        expected *= static_cast<double>(scale_out) * scale_b;
                        EXPECT_NEAR(grad_a[static_cast<size_t>(i) * k + j], expected, 1e-3) << "grad_a at [" << i << "," << j << "]";
                    }
                }
                for (int i = 0; i < k; ++i) {
                    for (int j = 0; j < n; ++j) {
                        double expected = 0.0;
                        for (int p = 0; p < m; ++p) {
                            expected += static_cast<double>(decode(a[static_cast<size_t>(p) * k + i])) * decode(g[static_cast<size_t>(p) * n + j]);
                        }
                        expected *= static_cast<double>(scale_out) * scale_a;
                        EXPECT_NEAR(grad_b[static_cast<size_t>(i) * n + j], expected, 1e-3) << "grad_b at [" << i << "," << j << "]";
                    }
                }
            }

            // The tiled kernel decodes through a 256-entry table built from T::from_bits() instead
            // of calling the conversion operator per element. Pin that every bit pattern still
            // decodes to exactly what the type header's own operator float() returns, including
            // the formats' non-OCP special values: signed zero, infinity, NaN, subnormals and the
            // finite 0x78..0x7F / 0xF8..0xFF encodings above the nominal exponent range.
            TEST_F(FP8GEMMTest, EveryE4M3BitPatternDecodesExactly) {
                std::vector<FP8E4M3> a(256);
                for (int i = 0; i < 256; ++i) {
                    a[static_cast<size_t>(i)] = FP8E4M3::from_bits(static_cast<uint8_t>(i));
                }
                const std::vector<FP8E4M3> b(1, FP8E4M3(1.0f));

                const auto output = run_forward_gemm(a, b, 256, 1, 1, 1.0f, 1.0f, 1.0f);
                ASSERT_EQ(output.size(), 256u);
                for (int i = 0; i < 256; ++i) {
                    const float expected = static_cast<float>(FP8E4M3::from_bits(static_cast<uint8_t>(i)));
                    const float got = output[static_cast<size_t>(i)];
                    if (std::isnan(expected)) {
                        EXPECT_TRUE(std::isnan(got)) << "bit pattern " << i;
                    } else {
                        EXPECT_EQ(got, expected) << "bit pattern " << i;
                        // Accumulation starts from +0, so the result sums +0 with the decoded
                        // -0.0 of 0x80 into +0; the zero sign is not observable through a dot
                        // product. Every nonzero value, including the infinities, keeps it.
                        if (expected != 0.0f) {
                            EXPECT_EQ(std::signbit(got), std::signbit(expected)) << "bit pattern " << i;
                        }
                    }
                }
            }

            TEST_F(FP8GEMMTest, EveryE5M2BitPatternDecodesExactly) {
                std::vector<FP8E5M2> a(256);
                for (int i = 0; i < 256; ++i) {
                    a[static_cast<size_t>(i)] = FP8E5M2::from_bits(static_cast<uint8_t>(i));
                }
                const std::vector<FP8E5M2> b(1, FP8E5M2(1.0f));

                const auto output = run_forward_gemm(a, b, 256, 1, 1, 1.0f, 1.0f, 1.0f);
                ASSERT_EQ(output.size(), 256u);
                for (int i = 0; i < 256; ++i) {
                    const float expected = static_cast<float>(FP8E5M2::from_bits(static_cast<uint8_t>(i)));
                    const float got = output[static_cast<size_t>(i)];
                    if (std::isnan(expected)) {
                        EXPECT_TRUE(std::isnan(got)) << "bit pattern " << i;
                    } else {
                        EXPECT_EQ(got, expected) << "bit pattern " << i;
                        if (expected != 0.0f) {
                            EXPECT_EQ(std::signbit(got), std::signbit(expected)) << "bit pattern " << i;
                        }
                    }
                }
            }

            // Shapes chosen so every tile size selected by forward() is exercised on partial
            // tiles: 37x53x71 is all tails, 256x259 crosses the 16/32 row and column boundaries,
            // and 512x512 uses the large-product configuration. Both formats must match a
            // reference accumulated from the decoded FP8 values with the configured scales.
            TEST_F(FP8GEMMTest, TiledForwardMatchesQuantizedReferenceOnTailShapes) {
                struct Shape {
                    int m;
                    int k;
                    int n;
                    float scale_a;
                    float scale_b;
                    float scale_out;
                };
                const Shape shapes[] = {
                    {37, 53, 71, 2.0f, 0.5f, 3.0f},
                    {256, 37, 259, 1.5f, 0.25f, 2.0f},
                    {512, 17, 512, 1.0f, 1.0f, 0.5f},
                };
                for (const Shape& shape : shapes) {
                    const auto a = deterministic_fp8_values<FP8E4M3>(static_cast<size_t>(shape.m) * shape.k, 1);
                    const auto b = deterministic_fp8_values<FP8E4M3>(static_cast<size_t>(shape.k) * shape.n, 2);
                    const auto reference = reference_gemm_decoded(a, b, shape.m, shape.k, shape.n, shape.scale_a, shape.scale_b, shape.scale_out);
                    const auto output = run_forward_gemm(a, b, shape.m, shape.k, shape.n, shape.scale_a, shape.scale_b, shape.scale_out);
                    ASSERT_EQ(output.size(), reference.size()) << "shape " << shape.m << "x" << shape.k << "x" << shape.n;
                    for (size_t i = 0; i < reference.size(); ++i) {
                        const float tolerance = 1e-4f * std::max(1.0f, std::abs(reference[i]));
                        EXPECT_NEAR(output[i], reference[i], tolerance) << "shape " << shape.m << "x" << shape.k << "x" << shape.n << " index " << i;
                    }
                }

                const Shape e5m2_shapes[] = {
                    {37, 53, 71, 2.0f, 0.5f, 3.0f},
                    {256, 37, 259, 1.5f, 0.25f, 2.0f},
                };
                for (const Shape& shape : e5m2_shapes) {
                    const auto a = deterministic_fp8_values<FP8E5M2>(static_cast<size_t>(shape.m) * shape.k, 3);
                    const auto b = deterministic_fp8_values<FP8E5M2>(static_cast<size_t>(shape.k) * shape.n, 4);
                    const auto reference = reference_gemm_decoded(a, b, shape.m, shape.k, shape.n, shape.scale_a, shape.scale_b, shape.scale_out);
                    const auto output = run_forward_gemm(a, b, shape.m, shape.k, shape.n, shape.scale_a, shape.scale_b, shape.scale_out);
                    ASSERT_EQ(output.size(), reference.size()) << "shape " << shape.m << "x" << shape.k << "x" << shape.n;
                    for (size_t i = 0; i < reference.size(); ++i) {
                        const float tolerance = 1e-4f * std::max(1.0f, std::abs(reference[i]));
                        EXPECT_NEAR(output[i], reference[i], tolerance) << "shape " << shape.m << "x" << shape.k << "x" << shape.n << " index " << i;
                    }
                }
            }

            // The backward pass launches the transposed variants of the tiled kernel against
            // grad_a (m x k, B_TRANSPOSED) and grad_b (k x n, A_TRANSPOSED). These shapes cover
            // all-tail tiles and the medium/large tile selections with non-trivial scale_out.
            TEST_F(FP8GEMMTest, BackwardMatchesReferenceAcrossTiledConfigsAndTailShapes) {
                struct Shape {
                    int m;
                    int k;
                    int n;
                };
                const Shape shapes[] = {
                    {53, 37, 71},
                    {256, 256, 37},
                    {512, 512, 17},
                    {17, 512, 512},
                };
                constexpr float scale_out = 2.5f;
                for (const Shape& shape : shapes) {
                    const auto a = deterministic_fp8_values<FP8E4M3>(static_cast<size_t>(shape.m) * shape.k, 5);
                    const auto b = deterministic_fp8_values<FP8E4M3>(static_cast<size_t>(shape.k) * shape.n, 6);
                    const auto g = deterministic_fp8_values<FP8E4M3>(static_cast<size_t>(shape.m) * shape.n, 7);
                    FP8E4M3* d_a = nullptr;
                    FP8E4M3* d_b = nullptr;
                    FP8E4M3* d_g = nullptr;
                    float* d_grad_a = nullptr;
                    float* d_grad_b = nullptr;
                    const size_t a_bytes = a.size();
                    const size_t b_bytes = b.size();
                    const size_t g_bytes = g.size();
                    const size_t grad_a_bytes = a.size() * sizeof(float);
                    const size_t grad_b_bytes = b.size() * sizeof(float);
                    ASSERT_EQ(cudaMalloc(&d_a, a_bytes), cudaSuccess);
                    ASSERT_EQ(cudaMalloc(&d_b, b_bytes), cudaSuccess);
                    ASSERT_EQ(cudaMalloc(&d_g, g_bytes), cudaSuccess);
                    ASSERT_EQ(cudaMalloc(&d_grad_a, grad_a_bytes), cudaSuccess);
                    ASSERT_EQ(cudaMalloc(&d_grad_b, grad_b_bytes), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(d_a, a.data(), a_bytes, cudaMemcpyHostToDevice), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(d_b, b.data(), b_bytes, cudaMemcpyHostToDevice), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(d_g, g.data(), g_bytes, cudaMemcpyHostToDevice), cudaSuccess);
                    FP8GEMM::backward(d_g, d_a, d_b, d_grad_a, d_grad_b, shape.m, shape.k, shape.n, FP8GEMM::Config(1.0f, 1.0f, scale_out), 0);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    std::vector<float> grad_a(a.size());
                    std::vector<float> grad_b(b.size());
                    ASSERT_EQ(cudaMemcpy(grad_a.data(), d_grad_a, grad_a_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(grad_b.data(), d_grad_b, grad_b_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
                    cudaFree(d_a);
                    cudaFree(d_b);
                    cudaFree(d_g);
                    cudaFree(d_grad_a);
                    cudaFree(d_grad_b);

                    const int m = shape.m;
                    const int k = shape.k;
                    const int n = shape.n;
                    for (int i = 0; i < m; ++i) {
                        for (int j = 0; j < k; ++j) {
                            double expected = 0.0;
                            for (int p = 0; p < n; ++p) {
                                expected += static_cast<double>(static_cast<float>(g[static_cast<size_t>(i) * n + p]))
                                            * static_cast<double>(static_cast<float>(b[static_cast<size_t>(j) * n + p]));
                            }
                            expected *= static_cast<double>(scale_out);
                            const float tolerance = 1e-4f * std::max(1.0f, static_cast<float>(std::abs(expected)));
                            EXPECT_NEAR(grad_a[static_cast<size_t>(i) * k + j], expected, tolerance) << "grad_a [" << i << "," << j << "] shape " << m << "x" << k << "x" << n;
                        }
                    }
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < n; ++j) {
                            double expected = 0.0;
                            for (int p = 0; p < m; ++p) {
                                expected += static_cast<double>(static_cast<float>(a[static_cast<size_t>(p) * k + i]))
                                            * static_cast<double>(static_cast<float>(g[static_cast<size_t>(p) * n + j]));
                            }
                            expected *= static_cast<double>(scale_out);
                            const float tolerance = 1e-4f * std::max(1.0f, static_cast<float>(std::abs(expected)));
                            EXPECT_NEAR(grad_b[static_cast<size_t>(i) * n + j], expected, tolerance) << "grad_b [" << i << "," << j << "] shape " << m << "x" << k << "x" << n;
                        }
                    }
                }
            }
        }  // namespace test
    }  // namespace quantize
}  // namespace nova
