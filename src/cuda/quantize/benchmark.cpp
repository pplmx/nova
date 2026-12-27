#include <cuda/quantize/benchmark.hpp>
#include <cuda/quantize/int8_kernels.hpp>
#include <cuda/quantize/fp8_types.hpp>
#include <cuda/quantize/fp8_kernels.hpp>
#include <cuda/quantize/fp8_gemm.hpp>
#include <cuda/quantize/calibrator.hpp>
#include "cuda/device/error.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <random>
#include <fstream>

namespace nova {
    namespace quantize {
        namespace benchmark {

            namespace {

                void validate_benchmark_config(const QuantizationBenchmark::Config& config, const char* function) {
                    if (config.warmup_runs < 0) {
                        throw std::invalid_argument(std::string(function) + ": warmup_runs must be non-negative");
                    }
                    if (config.benchmark_runs <= 0) {
                        throw std::invalid_argument(std::string(function) + ": benchmark_runs must be positive");
                    }
                    if (config.batch_size <= 0) {
                        throw std::invalid_argument(std::string(function) + ": batch_size must be positive");
                    }
                }

            }  // namespace

            BenchmarkResult QuantizationBenchmark::benchmark_fp8_quantization(const std::vector<float>& data, Precision precision) {
                validate_benchmark_config(config_, "benchmark_fp8_quantization");
                BenchmarkResult result;
                result.name = "FP8 Quantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Guards release both device allocations on throwing paths too.
                float* d_data = nullptr;
                CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(float)));
                struct DeviceBufferGuard {
                    float*& p;
                    ~DeviceBufferGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } data_guard {d_data};

                const bool use_e5m2 = (precision == Precision::FP8_E5M2);
                float* d_quantized = nullptr;
                CUDA_CHECK(cudaMalloc(&d_quantized, data.size() * sizeof(FP8E4M3)));
                DeviceBufferGuard quantized_guard {d_quantized};

                CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

                auto run_quantize = [&]() {
                    if (use_e5m2) {
                        nova::quantize::cuda::quantize_f32_to_fp8e5m2(d_data, reinterpret_cast<FP8E5M2*>(d_quantized), data.size(), stream_);
                    } else {
                        nova::quantize::cuda::quantize_f32_to_fp8e4m3(d_data, reinterpret_cast<FP8E4M3*>(d_quantized), data.size(), stream_);
                    }
                };

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    run_quantize();
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    run_quantize();
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                // Convert bytes per microsecond to GB/s.
                const float total_bytes = static_cast<float>(data.size()) * sizeof(float) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                std::vector<uint8_t> quantized(data.size());
                CUDA_CHECK(cudaMemcpy(quantized.data(), d_quantized, data.size() * sizeof(FP8E4M3), cudaMemcpyDeviceToHost));

                std::vector<float> recovered(data.size());
                for (size_t i = 0; i < data.size(); ++i) {
                    recovered[i] = use_e5m2 ? static_cast<float>(FP8E5M2::from_bits(quantized[i])) : static_cast<float>(FP8E4M3::from_bits(quantized[i]));
                }

                // Report size-invariant RMSE (L2 norm / sqrt(n)).
                result.relative_error = data.empty() ? 0.0f : compute_l2_error(data, recovered) / std::sqrt(static_cast<float>(data.size()));

                (void)cudaFree(d_data);
                d_data = nullptr;
                (void)cudaFree(d_quantized);
                d_quantized = nullptr;

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_int8_quantization(const std::vector<float>& data) {
                validate_benchmark_config(config_, "benchmark_int8_quantization");
                BenchmarkResult result;
                result.name = "INT8 Quantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Guards release both device allocations on throwing paths.
                float* d_data = nullptr;
                CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(float)));
                struct DataGuard {
                    float*& p;
                    ~DataGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } data_guard {d_data};

                int8_t* d_quantized = nullptr;
                CUDA_CHECK(cudaMalloc(&d_quantized, data.size() * sizeof(int8_t)));
                struct QuantizedGuard {
                    int8_t*& p;
                    ~QuantizedGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } quantized_guard {d_quantized};

                CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

                cuda::QuantizationParams params(0.1f);

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    cuda::quantize_f32_to_int8(d_data, d_quantized, data.size(), params, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    cuda::quantize_f32_to_int8(d_data, d_quantized, data.size(), params, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                // Convert bytes per microsecond to GB/s.
                const float total_bytes = static_cast<float>(data.size()) * sizeof(float) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_dequantization(const std::vector<int8_t>& data, Precision precision) {
                validate_benchmark_config(config_, "benchmark_dequantization");
                BenchmarkResult result;
                result.name = "Dequantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Guards release both device allocations on throwing paths.
                int8_t* d_quantized = nullptr;
                CUDA_CHECK(cudaMalloc(&d_quantized, data.size() * sizeof(int8_t)));
                struct QuantizedGuard {
                    int8_t*& p;
                    ~QuantizedGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } quantized_guard {d_quantized};

                float* d_output = nullptr;
                CUDA_CHECK(cudaMalloc(&d_output, data.size() * sizeof(float)));
                struct OutputGuard {
                    float*& p;
                    ~OutputGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } output_guard {d_output};

                CUDA_CHECK(cudaMemcpy(d_quantized, data.data(), data.size() * sizeof(int8_t), cudaMemcpyHostToDevice));

                cuda::QuantizationParams params(0.1f);

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    cuda::dequantize_int8_to_f32(d_quantized, d_output, data.size(), params, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    cuda::dequantize_int8_to_f32(d_quantized, d_output, data.size(), params, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                // Five bytes moved per element (int8 read, float write).
                const float total_bytes = static_cast<float>(data.size()) * (sizeof(int8_t) + sizeof(float)) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                // Record the output precision in the result name.
                result.name += (precision == Precision::FP32) ? " (FP32)" : " (mixed)";

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_fp8_gemm(int m, int k, int n) {
                // Validate dimensions and compute element counts in 64-bit to avoid overflow.
                if (m <= 0 || k <= 0 || n <= 0) {
                    throw std::invalid_argument("benchmark_fp8_gemm: dimensions must be positive, got " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n));
                }
                const auto elements_a = static_cast<size_t>(m) * static_cast<size_t>(k);
                const auto elements_b = static_cast<size_t>(k) * static_cast<size_t>(n);
                const auto elements_c = static_cast<size_t>(m) * static_cast<size_t>(n);
                // Conservative bound on each allocation's element count.
                constexpr size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(double) / 4;
                if (elements_a > max_elements || elements_b > max_elements || elements_c > max_elements) {
                    throw std::invalid_argument("benchmark_fp8_gemm: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n)
                                                + " overflows the addressable element count");
                }

                BenchmarkResult result;
                result.name = "FP8 GEMM " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
                // Reject a shape whose combined element count cannot be represented in the
                // int-sized result metadata, while reporting the output element count in
                // batch_size consistently with benchmark_fp8_gemm_throughput().
                const size_t total_elements = elements_a + elements_b + elements_c;
                if (total_elements > static_cast<size_t>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("benchmark_fp8_gemm: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) + " needs "
                                                + std::to_string(total_elements) + " elements, which does not fit BenchmarkResult::batch_size");
                }
                validate_benchmark_config(config_, "benchmark_fp8_gemm");
                result.batch_size = static_cast<int>(elements_c);

                result.num_samples = config_.benchmark_runs;

                std::vector<FP8E4M3> a(elements_a);
                std::vector<FP8E4M3> b(elements_b);
                std::vector<float> c(elements_c);

                // Guards release each device allocation on throwing paths.
                struct DeviceGuard {
                    float*& p;
                    ~DeviceGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                };

                float* d_a = nullptr;
                CUDA_CHECK(cudaMalloc(&d_a, elements_a * sizeof(FP8E4M3)));
                DeviceGuard a_guard {d_a};

                float* d_b = nullptr;
                CUDA_CHECK(cudaMalloc(&d_b, elements_b * sizeof(FP8E4M3)));
                DeviceGuard b_guard {d_b};

                float* d_c = nullptr;
                CUDA_CHECK(cudaMalloc(&d_c, elements_c * sizeof(float)));
                DeviceGuard c_guard {d_c};

                CUDA_CHECK(cudaMemcpy(d_a, a.data(), elements_a * sizeof(FP8E4M3), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_b, b.data(), elements_b * sizeof(FP8E4M3), cudaMemcpyHostToDevice));

                FP8GEMM::Config gemm_config;

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, gemm_config, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, gemm_config, stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                // Report memory traffic in bytes (FP8 operands are one byte).
                const size_t operand_bytes = (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n) * sizeof(FP8E4M3);
                const float total_bytes = static_cast<float>(operand_bytes) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_calibration(const std::vector<float>& data, Calibrator& calibrator) {
                validate_benchmark_config(config_, "benchmark_calibration");
                BenchmarkResult result;
                result.name = "Calibration (" + calibrator.name() + ")";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                float* d_data = nullptr;
                CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(float)));
                struct DataGuard {
                    float*& p;
                    ~DataGuard() {
                        if (p != nullptr) {
                            (void)cudaFree(p);
                        }
                    }
                } data_guard {d_data};
                CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    calibrator.calibrate(d_data, data.size(), stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    calibrator.calibrate(d_data, data.size(), stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_accuracy_comparison(const std::vector<float>& original,
                                                                                 const std::vector<float>& quantized,
                                                                                 const std::string& metric) {
                BenchmarkResult result;
                result.name = "Accuracy (" + metric + ")";
                result.batch_size = static_cast<int>(original.size());

                if (metric == "l2") {
                    result.relative_error = original.empty() ? 0.0f : compute_l2_error(original, quantized) / std::sqrt(static_cast<float>(original.size()));
                } else if (metric == "kl") {
                    result.relative_error = compute_kl_divergence(original, quantized);
                } else {
                    // Reject unknown metric names instead of reporting zero error.
                    throw ::std::invalid_argument("benchmark_accuracy_comparison: unknown metric \"" + metric + "\"; the recognised names are \"l2\" and \"kl\"");
                }

                results_.push_back(result);
                return result;
            }

            std::vector<float> QuantizationBenchmark::generate_random_data(size_t n, float scale) {
                std::vector<float> data(n);
                std::random_device rd;
                std::mt19937 gen(rd());
                std::normal_distribution<float> dist(0.0f, scale);

                for (size_t i = 0; i < n; ++i) {
                    data[i] = dist(gen);
                }
                return data;
            }

            float QuantizationBenchmark::compute_l2_error(const std::vector<float>& a, const std::vector<float>& b) {
                float sum = 0.0f;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    float diff = a[i] - b[i];
                    sum += diff * diff;
                }
                return std::sqrt(sum);
            }

            float QuantizationBenchmark::compute_kl_divergence(const std::vector<float>& a, const std::vector<float>& b) {
                float kl = 0.0f;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    if (a[i] > 0.0f && b[i] > 0.0f) {
                        kl += a[i] * std::log(a[i] / b[i]);
                    }
                }
                return kl;
            }

            void QuantizationBenchmark::run_all_benchmarks() {
                validate_benchmark_config(config_, "run_all_benchmarks");
                results_.clear();

                auto data = generate_random_data(static_cast<size_t>(config_.batch_size), 1.0f);

                (void)benchmark_fp8_quantization(data);
                (void)benchmark_int8_quantization(data);

                MinMaxCalibrator minmax_cal;
                (void)benchmark_calibration(data, minmax_cal);

                (void)benchmark_fp8_gemm(128, 256, 128);
                (void)benchmark_fp8_gemm(256, 512, 256);

                if (config_.verify_accuracy) {
                    auto quantized = generate_random_data(static_cast<size_t>(config_.batch_size), 0.9f);
                    (void)benchmark_accuracy_comparison(data, quantized, "l2");
                }
            }

            void QuantizationBenchmark::save_results_json(const std::string& path) const {
                std::ofstream file(path);
                if (file.is_open()) {
                    file << "[\n";
                    for (size_t i = 0; i < results_.size(); ++i) {
                        results_[i].save_json(file);
                        if (i < results_.size() - 1) {
                            file << ",\n";
                        }
                    }
                    file << "]\n";
                }
            }

            void QuantizationBenchmark::print_summary() const {
                printf("\n=== Quantization Benchmark Summary ===\n");
                printf("%-40s %12s %12s\n", "Benchmark", "Throughput", "Latency");
                printf("%-40s %12s %12s\n", "", "(GB/s)", "(us)");
                printf("%-40s %12s %12s\n", "----------------------------------------", "------------", "------------");

                for (const auto& result : results_) {
                    printf("%-40s %11.2f %11.2f\n", result.name.c_str(), result.throughput_gbps, result.latency_us);
                }
            }

            BenchmarkResult benchmark_fp8_roundtrip(const float* data, size_t n, Precision precision) {
                if (data == nullptr && n > 0) {
                    throw std::invalid_argument("benchmark_fp8_roundtrip: data must not be null when n > 0");
                }
                if (n > static_cast<size_t>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("benchmark_fp8_roundtrip: n does not fit BenchmarkResult::batch_size");
                }
                BenchmarkResult result;
                result.name = "FP8 Roundtrip";
                result.batch_size = static_cast<int>(n);

                std::vector<float> recovered(n);
                if (precision == Precision::FP8_E5M2) {
                    std::vector<FP8E5M2> quantized(n);
                    for (size_t i = 0; i < n; ++i) {
                        quantized[i] = FP8E5M2(data[i]);
                    }
                    for (size_t i = 0; i < n; ++i) {
                        recovered[i] = static_cast<float>(quantized[i]);
                    }
                } else {
                    std::vector<FP8E4M3> quantized(n);
                    for (size_t i = 0; i < n; ++i) {
                        quantized[i] = FP8E4M3(data[i]);
                    }
                    for (size_t i = 0; i < n; ++i) {
                        recovered[i] = static_cast<float>(quantized[i]);
                    }
                }

                // Average relative error over elements above the 1e-6 magnitude guard.
                float sum_rel_err = 0.0f;
                size_t measured = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (std::abs(data[i]) > 1e-6f) {
                        sum_rel_err += std::abs(data[i] - recovered[i]) / std::abs(data[i]);
                        ++measured;
                    }
                }
                result.relative_error = measured > 0 ? sum_rel_err / static_cast<float>(measured) : 0.0f;

                return result;
            }

            BenchmarkResult benchmark_fp8_gemm_throughput(int m, int k, int n, int num_runs) {
                // Validate dimensions and compute element counts in 64-bit to avoid overflow.
                if (num_runs <= 0) {
                    throw std::invalid_argument("benchmark_fp8_gemm_throughput: num_runs must be positive, got " + std::to_string(num_runs));
                }
                if (m <= 0 || k <= 0 || n <= 0) {
                    throw std::invalid_argument("benchmark_fp8_gemm_throughput: dimensions must be positive, got " + std::to_string(m) + "x" + std::to_string(k) + "x"
                                                + std::to_string(n));
                }
                const auto elements_a = static_cast<size_t>(m) * static_cast<size_t>(k);
                const auto elements_b = static_cast<size_t>(k) * static_cast<size_t>(n);
                const auto elements_c = static_cast<size_t>(m) * static_cast<size_t>(n);
                constexpr size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(double) / 4;
                if (elements_a > max_elements || elements_b > max_elements || elements_c > max_elements) {
                    throw std::invalid_argument("benchmark_fp8_gemm_throughput: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n)
                                                + " overflows the addressable element count");
                }
                // Check the output count fits BenchmarkResult::batch_size.
                if (elements_c > static_cast<size_t>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("benchmark_fp8_gemm_throughput: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) + " needs "
                                                + std::to_string(elements_c) + " output elements, which does not fit BenchmarkResult::batch_size");
                }

                BenchmarkResult result;
                result.name = "FP8 GEMM " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
                result.batch_size = static_cast<int>(elements_c);
                result.num_samples = num_runs;

                std::vector<FP8E4M3> a(elements_a);
                std::vector<FP8E4M3> b(elements_b);
                std::vector<float> c(elements_c, 0.0f);

                // Owns the three device buffers and two events, releasing them on every exit.
                struct ThroughputResources {
                    FP8E4M3* d_a = nullptr;
                    FP8E4M3* d_b = nullptr;
                    float* d_c = nullptr;
                    cudaEvent_t start = nullptr;
                    cudaEvent_t end = nullptr;
                    ~ThroughputResources() noexcept {
                        if (start != nullptr) {
                            cudaEventDestroy(start);
                        }
                        if (end != nullptr) {
                            cudaEventDestroy(end);
                        }
                        if (d_a != nullptr) {
                            cudaFree(d_a);
                        }
                        if (d_b != nullptr) {
                            cudaFree(d_b);
                        }
                        if (d_c != nullptr) {
                            cudaFree(d_c);
                        }
                    }
                } owned;

                CUDA_CHECK(cudaMalloc(&owned.d_a, elements_a * sizeof(FP8E4M3)));
                CUDA_CHECK(cudaMalloc(&owned.d_b, elements_b * sizeof(FP8E4M3)));
                CUDA_CHECK(cudaMalloc(&owned.d_c, elements_c * sizeof(float)));

                FP8E4M3* d_a = owned.d_a;
                FP8E4M3* d_b = owned.d_b;
                float* d_c = owned.d_c;

                CUDA_CHECK(cudaMemcpy(d_a, a.data(), elements_a * sizeof(FP8E4M3), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_b, b.data(), elements_b * sizeof(FP8E4M3), cudaMemcpyHostToDevice));

                CUDA_CHECK(cudaEventCreate(&owned.start));
                CUDA_CHECK(cudaEventCreate(&owned.end));

                FP8GEMM::Config config;

                CUDA_CHECK(cudaEventRecord(owned.start));
                for (int i = 0; i < num_runs; ++i) {
                    FP8GEMM::forward(reinterpret_cast<const FP8E4M3*>(d_a), reinterpret_cast<const FP8E4M3*>(d_b), d_c, m, k, n, config, 0);
                }
                CUDA_CHECK(cudaEventRecord(owned.end));
                CUDA_CHECK(cudaEventSynchronize(owned.end));

                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, owned.start, owned.end));

                // cudaEventElapsedTime is in ms; convert bytes/ms to GB/s.
                const size_t operand_bytes = (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n) * sizeof(FP8E4M3);
                const float total_bytes = static_cast<float>(operand_bytes) * num_runs;
                result.throughput_gbps = total_bytes / ms * 1e3f / 1e9f;
                result.latency_us = ms * 1000.0f / num_runs;

                return result;
            }

            std::vector<BenchmarkResult> run_precision_comparison(const float* a, const float* b, const float* c_ref, int m, int k, int n) {
                // Benchmark the GEMM shape at each precision against a reference result.
                std::vector<BenchmarkResult> results;

                if (a == nullptr || b == nullptr || c_ref == nullptr || m <= 0 || k <= 0 || n <= 0) {
                    return results;
                }

                struct PrecisionCase {
                    const char* label;
                    float (*quantize)(float);  // per-element rounding used for this case
                };

                // Each case quantises the inputs to its grid, runs the product, and compares
                // against the float reference. The error is therefore the error that
                // precision introduces, not an artefact of the timing loop.
                for (const PrecisionCase& test_case : {
                         PrecisionCase {"fp8_e4m3", [](float v) { return static_cast<float>(FP8E4M3(v)); }},
                         PrecisionCase {"int8", [](float v) { return static_cast<float>(static_cast<int8_t>(std::round(std::fmin(std::fmax(v, -127.0f), 127.0f)))); }},
                     }) {
                    BenchmarkResult result;
                    result.name = std::string("precision_compare_") + test_case.label + " " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
                    result.batch_size = m * n;
                    result.num_samples = 1;

                    // Max-abs error and relative error against the reference product.
                    double max_abs_error = 0.0;
                    double reference_norm = 0.0;
                    for (int i = 0; i < m; ++i) {
                        for (int j = 0; j < n; ++j) {
                            float sum = 0.0f;
                            for (int p = 0; p < k; ++p) {
                                sum += test_case.quantize(a[i * k + p]) * test_case.quantize(b[p * n + j]);
                            }
                            const float reference = c_ref[i * n + j];
                            max_abs_error = std::max<double>(max_abs_error, std::fabs(static_cast<double>(sum - reference)));
                            reference_norm += static_cast<double>(reference) * reference;
                        }
                    }

                    result.relative_error = reference_norm > 0.0 ? static_cast<float>(max_abs_error / std::sqrt(reference_norm)) : static_cast<float>(max_abs_error);
                    result.accuracy_loss = result.relative_error;
                    results.push_back(std::move(result));
                }

                return results;
            }

            void generate_report(const std::vector<BenchmarkResult>& results, const std::string& output_path) {
                std::ofstream file(output_path);
                if (file.is_open()) {
                    file << "# Quantization Benchmark Report\n\n";

                    file << "| Benchmark | Throughput (GB/s) | Latency (us) | Relative Error |\n";
                    file << "|-----------|-------------------|--------------|----------------|\n";

                    for (const auto& result : results) {
                        file << "| " << result.name << " | " << result.throughput_gbps << " | " << result.latency_us << " | " << result.relative_error << " |\n";
                    }
                }
            }

        }  // namespace benchmark
    }  // namespace quantize
}  // namespace nova
