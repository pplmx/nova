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

            BenchmarkResult QuantizationBenchmark::benchmark_fp8_quantization(const std::vector<float>& data, Precision precision) {
                BenchmarkResult result;
                result.name = "FP8 Quantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Both buffers are freed at the end of the block, but every CUDA_CHECK between them
                // and the cudaFree throws -- and so does std::vector<FP8E4M3>'s own allocation. The
                // first version allocated d_data, then d_quantized, then a vector: a failure at
                // either later step stranded d_data with nothing holding it. The guards release in
                // reverse order of acquisition, including on the throwing paths.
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

                std::vector<FP8E4M3> quantized(data.size());
                float* d_quantized = nullptr;
                CUDA_CHECK(cudaMalloc(&d_quantized, data.size() * sizeof(FP8E4M3)));
                DeviceBufferGuard quantized_guard {d_quantized};

                CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

                for (int i = 0; i < config_.warmup_runs; ++i) {
                    nova::quantize::cuda::quantize_f32_to_fp8e4m3(d_data, reinterpret_cast<FP8E4M3*>(d_quantized), data.size(), stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto start = std::chrono::high_resolution_clock::now();

                for (int i = 0; i < config_.benchmark_runs; ++i) {
                    nova::quantize::cuda::quantize_f32_to_fp8e4m3(d_data, reinterpret_cast<FP8E4M3*>(d_quantized), data.size(), stream_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

                // throughput_gbps is printed as GB/s, so the byte count must be scaled by the
                // duration in seconds and then divided by 1e9. Dividing bytes by microseconds
                // yields MB/s, which reported values ~1000x too large: a 1 MiB buffer measured
                // as 364088.88 GB/s against a device whose peak is about 2039 GB/s.
                const float total_bytes = static_cast<float>(data.size()) * sizeof(float) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                CUDA_CHECK(cudaMemcpy(quantized.data(), d_quantized, data.size() * sizeof(FP8E4M3), cudaMemcpyDeviceToHost));

                std::vector<float> recovered(data.size());
                for (size_t i = 0; i < data.size(); ++i) {
                    recovered[i] = static_cast<float>(quantized[i]);
                }

                // RMSE, not the L2 norm divided by the element count. Dividing a norm by n made
                // the reported error shrink as the batch grew: a uniform 100% error read 0.7071
                // at n=2, 0.5000 at n=4 and 0.2500 at n=16. A benchmark whose accuracy number
                // depends on the batch size cannot compare two configurations, which is the one
                // thing it exists to do. Dividing by sqrt(n) gives the size-invariant RMSE.
                result.relative_error = data.empty() ? 0.0f : compute_l2_error(data, recovered) / std::sqrt(static_cast<float>(data.size()));

                // The guards above free both buffers on every path out of this block, including the
                // throwing ones, so this no longer has to be the only exit that releases them.
                (void)cudaFree(d_data);
                d_data = nullptr;
                (void)cudaFree(d_quantized);
                d_quantized = nullptr;

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_int8_quantization(const std::vector<float>& data) {
                BenchmarkResult result;
                result.name = "INT8 Quantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Released by a guard rather than by a CUDA_CHECK at the end of the function: the
                // copy, both kernel loops and both synchronizes in between can throw, and the two
                // pointers were not even initialised.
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

                // Same unit correction as the quantization benchmark above: bytes per
                // microsecond is MB/s, not GB/s.
                const float total_bytes = static_cast<float>(data.size()) * sizeof(float) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                results_.push_back(result);
                return result;
            }

            // Declared in the header and never defined. Any caller got a link error naming this symbol
            // rather than a benchmark: the class advertises six measurements and shipped five. Found by
            // taking the address of every declared member and linking.
            BenchmarkResult QuantizationBenchmark::benchmark_dequantization(const std::vector<int8_t>& data, Precision precision) {
                BenchmarkResult result;
                result.name = "Dequantization";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                // Same shape as benchmark_int8_quantization above: both buffers released by a
                // guard, because everything between the acquisitions and the old cudaFree calls can
                // throw.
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

                // Reads one byte per element and writes four, so the moved bytes are five per element —
                // the same unit convention the neighbouring benchmarks use (bytes per microsecond).
                const float total_bytes = static_cast<float>(data.size()) * (sizeof(int8_t) + sizeof(float)) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                // The output precision names what the caller asked the values to be interpreted as;
                // recording it keeps the result self-describing rather than assuming FP32 downstream.
                result.name += (precision == Precision::FP32) ? " (FP32)" : " (mixed)";

                results_.push_back(result);
                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_fp8_gemm(int m, int k, int n) {
                // Every size below is an int product widened afterwards, so the multiplication
                // itself wraps before it is ever widened: with m = k = 65536, `m * k` is exactly
                // 0 and cudaMalloc is asked for zero bytes while the kernel is launched over the
                // full extent. Measured on this host, benchmark_fp8_gemm(65536, 65536, 8) died
                // with "CUDA error: an illegal memory access was encountered" from inside
                // cudaStreamSynchronize, pointing at a line unrelated to the real cause. The
                // dimensions are checked and the element counts computed in 64-bit here.
                if (m <= 0 || k <= 0 || n <= 0) {
                    throw std::invalid_argument("benchmark_fp8_gemm: dimensions must be positive, got " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n));
                }
                const auto elements_a = static_cast<size_t>(m) * static_cast<size_t>(k);
                const auto elements_b = static_cast<size_t>(k) * static_cast<size_t>(n);
                const auto elements_c = static_cast<size_t>(m) * static_cast<size_t>(n);
                // 8 bytes covers an int64 element count plus the three allocation sizes, so the
                // bound below is conservative rather than tight; what matters is that it cannot
                // wrap.
                constexpr size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(double) / 4;
                if (elements_a > max_elements || elements_b > max_elements || elements_c > max_elements) {
                    throw std::invalid_argument("benchmark_fp8_gemm: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n)
                                                + " overflows the addressable element count");
                }

                BenchmarkResult result;
                result.name = "FP8 GEMM " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
                // batch_size is an int on BenchmarkResult, so the 64-bit sum has to be checked
                // before it is stored: narrowing it silently would report a wrapped total for
                // exactly the large shapes where the number matters.
                const size_t total_elements = elements_a + elements_b + elements_c;
                if (total_elements > static_cast<size_t>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("benchmark_fp8_gemm: shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) + " needs "
                                                + std::to_string(total_elements) + " elements, which does not fit BenchmarkResult::batch_size");
                }
                result.batch_size = static_cast<int>(total_elements);

                result.num_samples = config_.benchmark_runs;

                std::vector<FP8E4M3> a(elements_a);
                std::vector<FP8E4M3> b(elements_b);
                std::vector<float> c(elements_c);

                // Three buffers, each released by its own guard: the copies, both kernel loops and
                // both synchronizes below can throw, and the frees used to sit after all of them.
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

                // This field is printed as GB/s, but the value here is a compute rate. Report
                // the memory traffic the product actually moves (each operand is one byte in
                // FP8) so the number means what its name and its printf say.
                const size_t operand_bytes = (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n) * sizeof(FP8E4M3);
                const float total_bytes = static_cast<float>(operand_bytes) * config_.benchmark_runs;
                result.throughput_gbps = total_bytes / (static_cast<float>(duration.count()) * 1e3f);
                result.latency_us = static_cast<float>(duration.count()) / config_.benchmark_runs;

                return result;
            }

            BenchmarkResult QuantizationBenchmark::benchmark_calibration(const std::vector<float>& data, Calibrator& calibrator) {
                BenchmarkResult result;
                result.name = "Calibration (" + calibrator.name() + ")";
                result.batch_size = static_cast<int>(data.size());
                result.num_samples = config_.benchmark_runs;

                float* d_data;
                CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(float)));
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

                CUDA_CHECK(cudaFree(d_data));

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
                    // An unrecognised metric used to fall through both branches, leaving
                    // relative_error at its 0.0 initialiser -- which reads as "the quantized tensor
                    // is identical to the original". A caller that misspells the name, or passes one
                    // from another API, was told the quantization was perfect. The parameter was
                    // never documented, so there is no other value it could legitimately mean.
                    throw ::std::invalid_argument("benchmark_accuracy_comparison: unknown metric \"" + metric + "\"; the recognised names are \"l2\" and \"kl\"");
                }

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
                results_.clear();

                auto data = generate_random_data(config_.batch_size, 1.0f);

                results_.push_back(benchmark_fp8_quantization(data));
                results_.push_back(benchmark_int8_quantization(data));

                MinMaxCalibrator minmax_cal;
                results_.push_back(benchmark_calibration(data, minmax_cal));

                results_.push_back(benchmark_fp8_gemm(128, 256, 128));
                results_.push_back(benchmark_fp8_gemm(256, 512, 256));

                if (config_.verify_accuracy) {
                    auto quantized = generate_random_data(config_.batch_size, 0.9f);
                    results_.push_back(benchmark_accuracy_comparison(data, quantized, "l2"));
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
                BenchmarkResult result;
                result.name = "FP8 Roundtrip";
                result.batch_size = static_cast<int>(n);

                std::vector<FP8E4M3> quantized(n);
                for (size_t i = 0; i < n; ++i) {
                    quantized[i] = FP8E4M3(data[i]);
                }

                std::vector<float> recovered(n);
                for (size_t i = 0; i < n; ++i) {
                    recovered[i] = static_cast<float>(quantized[i]);
                }

                // Average over the elements that were actually measured. Elements whose magnitude
                // falls below the 1e-6 guard are skipped, because a relative error against ~zero
                // is meaningless -- but the divisor was still n, so any run containing such
                // elements under-reported: one measurable element with error 1.0 alongside nine
                // near-zero ones reported 0.1 instead of 1.0.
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
                // Same int-product wrapping as benchmark_fp8_gemm(), and this entry point had no
                // validation at all. Measured before the fix: benchmark_fp8_gemm_throughput(65536,
                // 65536, 8, 1) died with "CUDA error: an illegal memory access was encountered" --
                // `m * k` had wrapped to 0, so the FP8 operand was allocated as zero bytes.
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
                // BenchmarkResult::batch_size is an int, so a total that does not fit it has to be
                // refused rather than narrowed.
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

                // Three device buffers and two events, all released at the bottom behind the work
                // below. Any throw in between -- a failed allocation, a failed create, a failing
                // copy or a synchronize -- used to leak everything taken before it. The guard owns
                // the handles the function works with and releases whatever exists on every exit.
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

                // cudaEventElapsedTime reports milliseconds, so bytes / ms * 1e3 = bytes/s and
                // bytes/s / 1e9 = GB/s. The previous expression multiplied the FLOP count by
                // 1e9 and divided by ms * 1e6, which both mixed FLOPs into a GB/s field and
                // scaled it to a figure no hardware could produce.
                const size_t operand_bytes = (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n) * sizeof(FP8E4M3);
                const float total_bytes = static_cast<float>(operand_bytes) * num_runs;
                result.throughput_gbps = total_bytes / ms * 1e3f / 1e9f;
                result.latency_us = ms * 1000.0f / num_runs;

                return result;
            }

            std::vector<BenchmarkResult> run_precision_comparison(const float* a, const float* b, const float* c_ref, int m, int k, int n) {
                // Declared in benchmark.hpp but never defined, so every caller failed to
                // link with "undefined reference to run_precision_comparison". It benchmarks
                // the same GEMM shape at each quantisation precision and reports the error
                // against a reference result, which is what the name promises.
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
