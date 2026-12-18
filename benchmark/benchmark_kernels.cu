#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "cuda/benchmark/benchmark.h"
#include "cuda/benchmark/nvtx.h"
#include "cuda/algo/spmv.h"
#include "cuda/algo/reduce.h"
#include "cuda/fft/fft.h"
#include "cuda/graph/bfs.h"
#include "cuda/graph/csr_graph.h"
#include "cuda/graph/pagerank.h"
#include "cuda/neural/layer_norm.h"
#include "cuda/neural/matmul.h"
#include "cuda/neural/softmax.h"
#include "cuda/neural/tensor_parallel_attention.h"
#include "cuda/memory/buffer.h"
#include "cuda/quantize/fp8_gemm.hpp"
#include "cuda/sparse/matrix.hpp"
#include "cuda/algo/scan.h"
#include "cuda/algo/parallel_sort.h"

namespace {

    constexpr int BLOCK_SIZE = 256;

    __global__ void init_kernel(float* data, size_t n, float value) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            data[idx] = value;
        }
    }

    float* allocate_device(size_t size) {
        float* ptr = nullptr;
        cudaMalloc(&ptr, size * sizeof(float));
        return ptr;
    }

    void free_device(float* ptr) {
        if (ptr) {
            cudaFree(ptr);
        }
    }

    void host_to_device(float* dst, const float* src, size_t n) {
        cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice);
    }

    void device_to_device(float* dst, const float* src, size_t n) {
        cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    void init_device_array(float* d_data, size_t n, float value) {
        init_kernel<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_data, n, value);
        cudaDeviceSynchronize();
    }

    struct CsrHost {
        std::vector<float> values;
        std::vector<int> row_offsets;
        std::vector<int> col_indices;
    };

    CsrHost make_csr(int rows, int cols, int nnz_per_row, unsigned seed) {
        CsrHost csr;
        csr.values.reserve(static_cast<size_t>(rows) * nnz_per_row);
        csr.col_indices.reserve(static_cast<size_t>(rows) * nnz_per_row);
        csr.row_offsets.resize(static_cast<size_t>(rows) + 1);

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> col_dist(0, cols - 1);
        std::uniform_real_distribution<float> value_dist(-1.0f, 1.0f);

        for (int row = 0; row < rows; ++row) {
            csr.row_offsets[static_cast<size_t>(row)] = static_cast<int>(csr.values.size());
            for (int k = 0; k < nnz_per_row; ++k) {
                csr.col_indices.push_back(col_dist(rng));
                csr.values.push_back(value_dist(rng));
            }
        }
        csr.row_offsets[static_cast<size_t>(rows)] = static_cast<int>(csr.values.size());
        return csr;
    }

    struct CscHost {
        std::vector<float> values;
        std::vector<int> col_offsets;
        std::vector<int> row_indices;
    };

    CscHost make_csc(int rows, int cols, int nnz_per_col, unsigned seed) {
        CscHost csc;
        csc.values.reserve(static_cast<size_t>(cols) * nnz_per_col);
        csc.row_indices.reserve(static_cast<size_t>(cols) * nnz_per_col);
        csc.col_offsets.resize(static_cast<size_t>(cols) + 1);

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> row_dist(0, rows - 1);
        std::uniform_real_distribution<float> value_dist(-1.0f, 1.0f);

        for (int col = 0; col < cols; ++col) {
            csc.col_offsets[static_cast<size_t>(col)] = static_cast<int>(csc.values.size());
            for (int k = 0; k < nnz_per_col; ++k) {
                csc.row_indices.push_back(row_dist(rng));
                csc.values.push_back(value_dist(rng));
            }
        }
        csc.col_offsets[static_cast<size_t>(cols)] = static_cast<int>(csc.values.size());
        return csc;
    }

    std::unique_ptr<cuda::graph::CSRGraph> make_bench_graph(int vertices, int degree) {
        std::uniform_int_distribution<int> offset_dist(1, 4093);
        std::mt19937 rng(20261220u);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(vertices));
        for (int v = 0; v < vertices; ++v) {
            adjacency[static_cast<size_t>(v)].reserve(static_cast<size_t>(degree));
            // Keep every vertex reachable from 0 by including the ring successor
            // and fill the rest with deterministic long-range edges.
            adjacency[static_cast<size_t>(v)].push_back((v + 1) % vertices);
            for (int k = 1; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back((v + offset_dist(rng) * (k + 1)) % vertices);
            }
        }
        return cuda::graph::create_csr_from_adjacency(adjacency);
    }

}  // namespace

static void BM_MemoryH2D(benchmark::State& state) {
    const size_t n = state.range(0);
    const size_t bytes = n * sizeof(float);

    std::vector<float> h_data(n, 1.0f);
    float* d_data = allocate_device(n);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("H2D_transfer");
        cudaMemcpy(d_data, h_data.data(), bytes, cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(bytes * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_MemoryD2H(benchmark::State& state) {
    const size_t n = state.range(0);
    const size_t bytes = n * sizeof(float);

    std::vector<float> h_result(n);
    float* d_data = allocate_device(n);
    init_device_array(d_data, n, 1.0f);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("D2H_transfer");
        cudaMemcpy(h_result.data(), d_data, bytes, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(bytes * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_MemoryD2D(benchmark::State& state) {
    const size_t n = state.range(0);
    const size_t bytes = n * sizeof(float);

    float* d_src = allocate_device(n);
    float* d_dst = allocate_device(n);
    init_device_array(d_src, n, 1.0f);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("D2D_transfer");
        device_to_device(d_dst, d_src, n);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(bytes * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_src);
    free_device(d_dst);
}

static void BM_AlgoReduceSum(benchmark::State& state) {
    const size_t n = state.range(0);

    float* d_data = allocate_device(n);
    init_device_array(d_data, n, 1.0f);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("reduce_sum");
        float result = cuda::algo::reduce_sum(d_data, n);
        (void)result;
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_AlgoReduceMax(benchmark::State& state) {
    const size_t n = state.range(0);

    float* d_data = allocate_device(n);
    init_device_array(d_data, n, 1.0f);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("reduce_max");
        float result = cuda::algo::reduce_max(d_data, n);
        (void)result;
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_AlgoReduceOptimized(benchmark::State& state) {
    const size_t n = state.range(0);

    float* d_data = allocate_device(n);
    init_device_array(d_data, n, 1.0f);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("reduce_sum_optimized");
        float result = cuda::algo::reduce_sum_optimized(d_data, n);
        (void)result;
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_AlgoSpmvCsr(benchmark::State& state) {
    const int rows = static_cast<int>(state.range(0));
    const int cols = rows;
    constexpr int kNonzerosPerRow = 8;
    const CsrHost csr = make_csr(rows, cols, kNonzerosPerRow, 20261215u);
    const int nnz = static_cast<int>(csr.values.size());

    float* d_values = nullptr;
    int* d_row_offsets = nullptr;
    int* d_col_indices = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_values, csr.values.size() * sizeof(float));
    cudaMalloc(&d_row_offsets, csr.row_offsets.size() * sizeof(int));
    cudaMalloc(&d_col_indices, csr.col_indices.size() * sizeof(int));
    cudaMalloc(&d_x, static_cast<size_t>(cols) * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(rows) * sizeof(float));

    std::vector<float> h_x(static_cast<size_t>(cols), 1.0f);
    cudaMemcpy(d_values, csr.values.data(), csr.values.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, csr.row_offsets.data(), csr.row_offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_indices, csr.col_indices.data(), csr.col_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("spmv_csr");
        cuda::algo::spmv::multiply_csr(d_values, d_row_offsets, d_col_indices, d_x, d_y, rows);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(csr.values.size() * sizeof(float) + csr.col_indices.size() * sizeof(int) + csr.row_offsets.size() * sizeof(int)
                                                 + cols * sizeof(float) + rows * sizeof(float))
                            * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(nnz) * state.iterations());

    cudaFree(d_values);
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_x);
    cudaFree(d_y);
}

static void BM_AlgoSpmvCsc(benchmark::State& state) {
    const int rows = static_cast<int>(state.range(0));
    const int cols = rows;
    constexpr int kNonzerosPerCol = 8;
    const CscHost csc = make_csc(rows, cols, kNonzerosPerCol, 20261216u);
    const int nnz = static_cast<int>(csc.values.size());

    float* d_values = nullptr;
    int* d_col_offsets = nullptr;
    int* d_row_indices = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_values, csc.values.size() * sizeof(float));
    cudaMalloc(&d_col_offsets, csc.col_offsets.size() * sizeof(int));
    cudaMalloc(&d_row_indices, csc.row_indices.size() * sizeof(int));
    cudaMalloc(&d_x, static_cast<size_t>(cols) * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(rows) * sizeof(float));

    std::vector<float> h_x(static_cast<size_t>(cols), 1.0f);
    cudaMemcpy(d_values, csc.values.data(), csc.values.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_offsets, csc.col_offsets.data(), csc.col_offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_indices, csc.row_indices.data(), csc.row_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("spmv_csc");
        cuda::algo::spmv::multiply_csc(d_values, d_col_offsets, d_row_indices, d_x, d_y, rows, cols);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(csc.values.size() * sizeof(float) + csc.row_indices.size() * sizeof(int) + csc.col_offsets.size() * sizeof(int)
                                                 + cols * sizeof(float) + rows * sizeof(float))
                            * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(nnz) * state.iterations());

    cudaFree(d_values);
    cudaFree(d_col_offsets);
    cudaFree(d_row_indices);
    cudaFree(d_x);
    cudaFree(d_y);
}

static void BM_SparseSpmv(benchmark::State& state) {
    const int rows = static_cast<int>(state.range(0));
    const int cols = rows;
    constexpr int kNonzerosPerRow = 8;
    const CsrHost csr = make_csr(rows, cols, kNonzerosPerRow, 20261217u);
    const int nnz = static_cast<int>(csr.values.size());
    const auto matrix = nova::sparse::SparseMatrix<float>::FromHostData(csr.values, csr.row_offsets, csr.col_indices, rows, cols);

    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_x, static_cast<size_t>(cols) * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(rows) * sizeof(float));
    std::vector<float> h_x(static_cast<size_t>(cols), 1.0f);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("sparse_spmv");
        nova::sparse::spmv(matrix, d_x, d_y);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(csr.values.size() * sizeof(float) + csr.col_indices.size() * sizeof(int) + csr.row_offsets.size() * sizeof(int)
                                                 + cols * sizeof(float) + rows * sizeof(float))
                            * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(nnz) * state.iterations());

    cudaFree(d_x);
    cudaFree(d_y);
}

static void BM_Fp8GemmForward(benchmark::State& state) {
    const int m = static_cast<int>(state.range(0));
    const int k = m;
    const int n = m;

    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<nova::quantize::FP8E4M3> h_a(static_cast<size_t>(m) * k);
    std::vector<nova::quantize::FP8E4M3> h_b(static_cast<size_t>(k) * n);
    for (auto& value : h_a) {
        value = nova::quantize::FP8E4M3(dist(rng));
    }
    for (auto& value : h_b) {
        value = nova::quantize::FP8E4M3(dist(rng));
    }

    auto* d_a = static_cast<nova::quantize::FP8E4M3*>(nullptr);
    auto* d_b = static_cast<nova::quantize::FP8E4M3*>(nullptr);
    float* d_c = nullptr;
    cudaMalloc(&d_a, h_a.size() * sizeof(nova::quantize::FP8E4M3));
    cudaMalloc(&d_b, h_b.size() * sizeof(nova::quantize::FP8E4M3));
    cudaMalloc(&d_c, static_cast<size_t>(m) * n * sizeof(float));
    cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(nova::quantize::FP8E4M3), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(nova::quantize::FP8E4M3), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    nova::quantize::FP8GEMM::Config config;
    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("fp8_gemm_forward");
        nova::quantize::FP8GEMM::forward(d_a, d_b, d_c, m, k, n, config, 0);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n * sizeof(float)) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(m) * n * state.iterations());

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}

static void BM_Fp8GemmBackward(benchmark::State& state) {
    const int m = static_cast<int>(state.range(0));
    const int k = m;
    const int n = m;

    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<nova::quantize::FP8E4M3> h_a(static_cast<size_t>(m) * k);
    std::vector<nova::quantize::FP8E4M3> h_b(static_cast<size_t>(k) * n);
    std::vector<nova::quantize::FP8E4M3> h_g(static_cast<size_t>(m) * n);
    for (auto& value : h_a) {
        value = nova::quantize::FP8E4M3(dist(rng));
    }
    for (auto& value : h_b) {
        value = nova::quantize::FP8E4M3(dist(rng));
    }
    for (auto& value : h_g) {
        value = nova::quantize::FP8E4M3(dist(rng));
    }

    auto* d_a = static_cast<nova::quantize::FP8E4M3*>(nullptr);
    auto* d_b = static_cast<nova::quantize::FP8E4M3*>(nullptr);
    auto* d_g = static_cast<nova::quantize::FP8E4M3*>(nullptr);
    float* d_ga = nullptr;
    float* d_gb = nullptr;
    cudaMalloc(&d_a, h_a.size() * sizeof(nova::quantize::FP8E4M3));
    cudaMalloc(&d_b, h_b.size() * sizeof(nova::quantize::FP8E4M3));
    cudaMalloc(&d_g, h_g.size() * sizeof(nova::quantize::FP8E4M3));
    cudaMalloc(&d_ga, static_cast<size_t>(m) * k * sizeof(float));
    cudaMalloc(&d_gb, static_cast<size_t>(k) * n * sizeof(float));
    cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(nova::quantize::FP8E4M3), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(nova::quantize::FP8E4M3), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(nova::quantize::FP8E4M3), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    nova::quantize::FP8GEMM::Config config;
    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("fp8_gemm_backward");
        nova::quantize::FP8GEMM::backward(d_g, d_a, d_b, d_ga, d_gb, m, k, n, config, 0);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(static_cast<size_t>(m) * n + static_cast<size_t>(m) * k + static_cast<size_t>(k) * n
                                                 + (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n) * sizeof(float))
                            * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(m) * k * state.iterations());

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_g);
    cudaFree(d_ga);
    cudaFree(d_gb);
}

static void BM_Softmax(benchmark::State& state) {
    const int outer = static_cast<int>(state.range(0));
    const int inner = static_cast<int>(state.range(1));
    std::vector<float> h_input(static_cast<size_t>(outer) * inner);
    for (size_t i = 0; i < h_input.size(); ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, h_input.size() * sizeof(float));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("softmax");
        cuda::neural::softmax(d_input, d_output, outer, inner, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(h_input.size() * sizeof(float) * 2) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(h_input.size()) * state.iterations());

    cudaFree(d_input);
    cudaFree(d_output);
}

static void BM_SoftmaxStable(benchmark::State& state) {
    const int outer = static_cast<int>(state.range(0));
    const int inner = static_cast<int>(state.range(1));
    std::vector<float> h_input(static_cast<size_t>(outer) * inner);
    for (size_t i = 0; i < h_input.size(); ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, h_input.size() * sizeof(float));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("softmax_stable");
        cuda::neural::softmax_stable(d_input, d_output, outer, inner, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(h_input.size() * sizeof(float) * 2) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(h_input.size()) * state.iterations());

    cudaFree(d_input);
    cudaFree(d_output);
}

static void BM_LayerNorm(benchmark::State& state) {
    const int rows = static_cast<int>(state.range(0));
    const int hidden = static_cast<int>(state.range(1));
    std::vector<float> h_input(static_cast<size_t>(rows) * hidden);
    for (size_t i = 0; i < h_input.size(); ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }
    std::vector<float> h_gamma(static_cast<size_t>(hidden), 1.0f);
    std::vector<float> h_beta(static_cast<size_t>(hidden), 0.0f);

    float* d_input = nullptr;
    float* d_gamma = nullptr;
    float* d_beta = nullptr;
    float* d_output = nullptr;
    float* d_mean = nullptr;
    float* d_variance = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float));
    cudaMalloc(&d_beta, h_beta.size() * sizeof(float));
    cudaMalloc(&d_output, h_input.size() * sizeof(float));
    cudaMalloc(&d_mean, static_cast<size_t>(rows) * sizeof(float));
    cudaMalloc(&d_variance, static_cast<size_t>(rows) * sizeof(float));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("layer_norm");
        cuda::neural::layer_norm(d_input, d_gamma, d_beta, d_output, d_mean, d_variance, rows, hidden, 1e-5f, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>((h_input.size() * 2 + h_gamma.size() * 2 + static_cast<size_t>(rows) * 2) * sizeof(float)) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(h_input.size()) * state.iterations());

    cudaFree(d_input);
    cudaFree(d_gamma);
    cudaFree(d_beta);
    cudaFree(d_output);
    cudaFree(d_mean);
    cudaFree(d_variance);
}

static void BM_LayerNormInference(benchmark::State& state) {
    const int rows = static_cast<int>(state.range(0));
    const int hidden = static_cast<int>(state.range(1));
    std::vector<float> h_input(static_cast<size_t>(rows) * hidden);
    for (size_t i = 0; i < h_input.size(); ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }
    std::vector<float> h_gamma(static_cast<size_t>(hidden), 1.0f);
    std::vector<float> h_beta(static_cast<size_t>(hidden), 0.0f);

    float* d_input = nullptr;
    float* d_gamma = nullptr;
    float* d_beta = nullptr;
    float* d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float));
    cudaMalloc(&d_beta, h_beta.size() * sizeof(float));
    cudaMalloc(&d_output, h_input.size() * sizeof(float));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("layer_norm_inference");
        cuda::neural::layer_norm_inference(d_input, d_gamma, d_beta, d_output, rows, hidden, 1e-5f, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>((h_input.size() * 2 + h_gamma.size() * 2) * sizeof(float)) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(h_input.size()) * state.iterations());

    cudaFree(d_input);
    cudaFree(d_gamma);
    cudaFree(d_beta);
    cudaFree(d_output);
}

static void BM_SdpaForward(benchmark::State& state) {
    const int m = static_cast<int>(state.range(0));
    const int heads = static_cast<int>(state.range(1));
    const int head_dim = static_cast<int>(state.range(2));
    const size_t elements = static_cast<size_t>(m) * heads * head_dim;
    std::vector<float> h_input(elements);
    for (size_t i = 0; i < elements; ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }

    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_q, elements * sizeof(float));
    cudaMalloc(&d_k, elements * sizeof(float));
    cudaMalloc(&d_v, elements * sizeof(float));
    cudaMalloc(&d_out, elements * sizeof(float));
    cudaMemcpy(d_q, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("sdpa_forward");
        cuda::neural::sdpa_forward(d_q, d_k, d_v, d_out, m, heads, head_dim, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(elements * sizeof(float) * 4) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(elements) * state.iterations());

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
}

static void BM_SdpaBackward(benchmark::State& state) {
    const int m = static_cast<int>(state.range(0));
    const int heads = static_cast<int>(state.range(1));
    const int head_dim = static_cast<int>(state.range(2));
    const size_t elements = static_cast<size_t>(m) * heads * head_dim;
    std::vector<float> h_input(elements);
    for (size_t i = 0; i < elements; ++i) {
        h_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    }

    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_out = nullptr;
    float* d_dout = nullptr;
    float* d_dq = nullptr;
    float* d_dk = nullptr;
    float* d_dv = nullptr;
    cudaMalloc(&d_q, elements * sizeof(float));
    cudaMalloc(&d_k, elements * sizeof(float));
    cudaMalloc(&d_v, elements * sizeof(float));
    cudaMalloc(&d_out, elements * sizeof(float));
    cudaMalloc(&d_dout, elements * sizeof(float));
    cudaMalloc(&d_dq, elements * sizeof(float));
    cudaMalloc(&d_dk, elements * sizeof(float));
    cudaMalloc(&d_dv, elements * sizeof(float));
    cudaMemcpy(d_q, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dout, h_input.data(), elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, elements * sizeof(float));
    cudaDeviceSynchronize();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("sdpa_backward");
        cuda::neural::sdpa_backward(d_q, d_k, d_v, d_out, d_dout, d_dq, d_dk, d_dv, m, heads, head_dim, nullptr);
        cudaDeviceSynchronize();
    }

    state.SetBytesProcessed(static_cast<int64_t>(elements * sizeof(float) * 8) * state.iterations());
    state.SetItemsProcessed(static_cast<int64_t>(elements) * state.iterations());

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    cudaFree(d_dout);
    cudaFree(d_dq);
    cudaFree(d_dk);
    cudaFree(d_dv);
}

static void BM_Bfs(benchmark::State& state) {
    const int vertices = static_cast<int>(state.range(0));
    const auto graph = make_bench_graph(vertices, 8);
    graph->upload();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("bfs");
        auto result = cuda::graph::bfs(*graph, 0);
        (void)result;
    }

    state.SetItemsProcessed(static_cast<int64_t>(vertices) * state.iterations());
}

static void BM_PageRank(benchmark::State& state) {
    const int vertices = static_cast<int>(state.range(0));
    const auto graph = make_bench_graph(vertices, 8);
    graph->upload();

    cuda::graph::PageRankOptions options;
    options.max_iterations = 20;
    options.tolerance = 1e-20f;

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("pagerank");
        auto result = cuda::graph::pagerank(*graph, options);
        (void)result;
    }

    state.SetItemsProcessed(static_cast<int64_t>(vertices) * state.iterations());
}

static void BM_NeuralMatmul(benchmark::State& state) {
    const int m = state.range(0);
    const int k = state.range(1);
    const int n = state.range(2);

    float* d_A = allocate_device(m * k);
    float* d_B = allocate_device(k * n);
    float* d_C = allocate_device(m * n);

    std::vector<float> h_A(m * k, 1.0f);
    std::vector<float> h_B(k * n, 1.0f);
    host_to_device(d_A, h_A.data(), m * k);
    host_to_device(d_B, h_B.data(), k * n);

    cuda::neural::MatmulOptions options;
    options.handle = cuda::neural::get_cublas_handle();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("matmul");
        cuda::neural::matmul(d_A, d_B, d_C, m, n, k, options);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t((m * k + k * n + m * n) * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(m * n * state.iterations()));

    free_device(d_A);
    free_device(d_B);
    free_device(d_C);
}

static void BM_NeuralMatmulBatch(benchmark::State& state) {
    const int batch = state.range(0);
    const int m = 64;
    const int k = 64;
    const int n = 64;

    float* d_A = allocate_device(batch * m * k);
    float* d_B = allocate_device(batch * k * n);
    float* d_C = allocate_device(batch * m * n);

    std::vector<float> h_A(batch * m * k, 1.0f);
    std::vector<float> h_B(batch * k * n, 1.0f);
    host_to_device(d_A, h_A.data(), batch * m * k);
    host_to_device(d_B, h_B.data(), batch * k * n);

    cuda::neural::MatmulOptions options;
    options.handle = cuda::neural::get_cublas_handle();

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("matmul_batch");
        cuda::neural::matmul_batch(d_A, d_B, d_C, batch, m, n, k, options);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t((batch * m * k + batch * k * n + batch * m * n) * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(batch * m * n * state.iterations()));

    free_device(d_A);
    free_device(d_B);
    free_device(d_C);
}

static void BM_FFTForward(benchmark::State& state) {
    const size_t n = state.range(0);

    float* d_data = allocate_device(n * 2);
    init_device_array(d_data, n * 2, 1.0f);

    cuda::fft::FFTPlan plan(n, cuda::fft::Direction::Forward, cuda::fft::TransformType::RealToComplex);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("fft_forward");
        plan.forward(d_data, reinterpret_cast<cuComplex*>(d_data));
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * 2 * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_FFTInverse(benchmark::State& state) {
    const size_t n = state.range(0);

    float* d_data = allocate_device(n * 2);
    init_device_array(d_data, n * 2, 1.0f);

    cuda::fft::FFTPlan plan(n, cuda::fft::Direction::Inverse, cuda::fft::TransformType::ComplexToReal);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("fft_inverse");
        plan.inverse(reinterpret_cast<const cuComplex*>(d_data), d_data);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * 2 * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));

    free_device(d_data);
}

static void BM_AlgoScanInclusive(benchmark::State& state) {
    const size_t n = state.range(0);

    if (n > cuda::algo::MAX_SCAN_SIZE) {
        state.SkipWithError("Scan size exceeds maximum supported size");
        return;
    }

    cuda::memory::Buffer<float> input(n);
    cuda::memory::Buffer<float> output(n);

    std::vector<float> h_data(n, 1.0f);
    input.copy_from(h_data.data(), n);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("scan_inclusive");
        cuda::algo::inclusiveScan(input, output, n);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));
}

static void BM_AlgoScanExclusive(benchmark::State& state) {
    const size_t n = state.range(0);

    if (n > cuda::algo::MAX_SCAN_SIZE) {
        state.SkipWithError("Scan size exceeds maximum supported size");
        return;
    }

    cuda::memory::Buffer<float> input(n);
    cuda::memory::Buffer<float> output(n);

    std::vector<float> h_data(n, 1.0f);
    input.copy_from(h_data.data(), n);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("scan_exclusive");
        cuda::algo::exclusiveScan(input, output, n);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));
}

static void BM_SortOddEven(benchmark::State& state) {
    const size_t n = state.range(0);

    cuda::memory::Buffer<float> input(n);
    cuda::memory::Buffer<float> output(n);

    std::vector<float> h_data(n);
    std::iota(h_data.begin(), h_data.end(), 0.0f);
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(h_data.begin(), h_data.end(), g);
    input.copy_from(h_data.data(), n);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("sort_odd_even");
        cuda::algo::oddEvenSort(input, output, n);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));
}

static void BM_SortBitonic(benchmark::State& state) {
    const size_t n = state.range(0);

    cuda::memory::Buffer<float> input(n);
    cuda::memory::Buffer<float> output(n);

    std::vector<float> h_data(n);
    std::iota(h_data.begin(), h_data.end(), 0.0f);
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(h_data.begin(), h_data.end(), g);
    input.copy_from(h_data.data(), n);

    for (auto _ : state) {
        NOVA_NVTX_SCOPED_RANGE("sort_bitonic");
        cuda::algo::bitonicSort(input, output, n);
    }
    cudaDeviceSynchronize();

    state.SetBytesProcessed(int64_t(n * sizeof(float) * state.iterations()));
    state.SetItemsProcessed(int64_t(n * state.iterations()));
}

BENCHMARK(BM_MemoryH2D)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 24}})->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MemoryD2H)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 24}})->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MemoryD2D)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 24}})->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoReduceSum)->RangeMultiplier(2)->Ranges({{1 << 16, 1 << 24}})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_AlgoReduceMax)->RangeMultiplier(2)->Ranges({{1 << 16, 1 << 24}})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_AlgoReduceOptimized)->RangeMultiplier(2)->Ranges({{1 << 16, 1 << 24}})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_AlgoSpmvCsr)->Args({1 << 18})->Args({1 << 20})->Args({1 << 22})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_AlgoSpmvCsc)->Args({1 << 18})->Args({1 << 20})->Args({1 << 22})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SparseSpmv)->Args({1 << 18})->Args({1 << 20})->Args({1 << 22})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Fp8GemmForward)->Args({64})->Args({128})->Args({256})->Args({512})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Fp8GemmBackward)->Args({64})->Args({128})->Args({256})->Args({512})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Softmax)->Args({64, 256})->Args({64, 1024})->Args({64, 4096})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SoftmaxStable)->Args({64, 256})->Args({64, 1024})->Args({64, 4096})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_LayerNorm)->Args({1024, 1024})->Args({1024, 2048})->Args({1024, 4096})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_LayerNormInference)->Args({1024, 1024})->Args({1024, 2048})->Args({1024, 4096})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SdpaForward)->Args({128, 8, 64})->Args({256, 8, 64})->Args({512, 8, 64})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SdpaBackward)->Args({128, 8, 64})->Args({256, 8, 64})->Args({512, 8, 64})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Bfs)->Args({1 << 14})->Args({1 << 16})->Args({1 << 18})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_PageRank)->Args({1 << 14})->Args({1 << 16})->Args({1 << 18})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_AlgoScanInclusive)->RangeMultiplier(2)->Ranges({{256, 1024}})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_AlgoScanExclusive)->RangeMultiplier(2)->Ranges({{256, 1024}})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_NeuralMatmul)->Args({64, 64, 64})->Args({128, 128, 128})->Args({256, 256, 256})->Args({512, 512, 512})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_NeuralMatmulBatch)->Args({1})->Args({8})->Args({32})->Args({128})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_FFTForward)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 20}})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_FFTInverse)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 20}})->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_SortOddEven)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 16}})->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_SortBitonic)->RangeMultiplier(2)->Ranges({{1 << 10, 1 << 16}})->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();
