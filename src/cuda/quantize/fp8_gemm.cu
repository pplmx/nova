#include <cuda/quantize/fp8_gemm.hpp>
#include <cuda_runtime.h>
#include "cuda/device/error.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cstring>

namespace nova {
    namespace quantize {

        namespace detail {
            /// Shared-memory tiled, prefetch-pipelined FP8 GEMM kernel.
            /// Decodes operands through per-block 256-entry tables, uses size_t address arithmetic,
            /// and supports transposed A/B for backward gradients.
            template <int BM, int BN, int BK, int THREADS_M, int THREADS_N, typename T, bool A_TRANSPOSED = false, bool B_TRANSPOSED = false>
            __global__ void fp8_gemm_tiled_kernel(
                const T* __restrict__ a, const T* __restrict__ b, float* __restrict__ c, int m, int k, int n, float scale_a, float scale_b, float scale_out) {
                static_assert(BM % THREADS_M == 0, "BM must be a multiple of THREADS_M");
                static_assert(BN % THREADS_N == 0, "BN must be a multiple of THREADS_N");
                constexpr int TM = BM / THREADS_M;
                constexpr int TN = BN / THREADS_N;
                constexpr int NUM_THREADS = THREADS_M * THREADS_N;
                constexpr int ELEMS_A = (BM * BK) / NUM_THREADS;
                constexpr int ELEMS_B = (BK * BN) / NUM_THREADS;
                static_assert(ELEMS_A * NUM_THREADS == BM * BK, "A tile must split evenly across the block");
                static_assert(ELEMS_B * NUM_THREADS == BK * BN, "B tile must split evenly across the block");
                constexpr int VEC_A = (TM % 4 == 0) ? 4 : ((TM % 2 == 0) ? 2 : 1);
                constexpr int VEC_B = (TN % 4 == 0) ? 4 : ((TN % 2 == 0) ? 2 : 1);
                constexpr int STRIDE_A = BM + VEC_A;
                constexpr int STRIDE_B = BN + VEC_B;
                static_assert(BM % VEC_A == 0 && BN % VEC_B == 0, "tile dimensions must keep vector loads aligned");

                __shared__ float decode_a[256];
                __shared__ float decode_b[256];
                __shared__ __align__(16) float smem_a[BK][STRIDE_A];
                __shared__ __align__(16) float smem_b[BK][STRIDE_B];

                const int tid = threadIdx.y * THREADS_N + threadIdx.x;
                const int m0 = blockIdx.y * BM;
                const int n0 = blockIdx.x * BN;
                const int rows_valid = (m - m0 < BM) ? (m - m0) : BM;
                const int cols_valid = (n - n0 < BN) ? (n - n0) : BN;

                for (int i = tid; i < 256; i += NUM_THREADS) {
                    const T code = T::from_bits(static_cast<uint8_t>(i));
                    decode_a[i] = static_cast<float>(code) * scale_a;
                    decode_b[i] = static_cast<float>(code) * scale_b;
                }
                __syncthreads();

                auto slot_a = [&](int s, int& r, int& t) {
                    const int idx = tid + s * NUM_THREADS;
                    if constexpr (!A_TRANSPOSED) {
                        r = idx / BK;
                        t = idx % BK;
                    } else {
                        // A transposed (k x m): consecutive r are contiguous in memory.
                        t = idx / BM;
                        r = idx % BM;
                    }
                };
                auto slot_b = [&](int s, int& t, int& col) {
                    const int idx = tid + s * NUM_THREADS;
                    if constexpr (!B_TRANSPOSED) {
                        t = idx / BN;
                        col = idx % BN;
                    } else {
                        // B transposed (n x k): consecutive t are contiguous in memory.
                        col = idx / BK;
                        t = idx % BK;
                    }
                };

                using BytesA = uint8_t[ELEMS_A];
                using BytesB = uint8_t[ELEMS_B];
                auto prefetch = [&](int k0, BytesA& bytes_a, BytesB& bytes_b) {
                    const int tile_k = (k - k0 < BK) ? (k - k0) : BK;
#pragma unroll
                    for (int s = 0; s < ELEMS_A; ++s) {
                        int r, t;
                        slot_a(s, r, t);
                        uint8_t value = 0;
                        if (r < rows_valid && t < tile_k) {
                            if constexpr (!A_TRANSPOSED) {
                                value = a[static_cast<size_t>(m0 + r) * static_cast<size_t>(k) + static_cast<size_t>(k0 + t)].value;
                            } else {
                                value = a[static_cast<size_t>(k0 + t) * static_cast<size_t>(m) + static_cast<size_t>(m0 + r)].value;
                            }
                        }
                        bytes_a[s] = value;
                    }
#pragma unroll
                    for (int s = 0; s < ELEMS_B; ++s) {
                        int t, col;
                        slot_b(s, t, col);
                        uint8_t value = 0;
                        if (t < tile_k && col < cols_valid) {
                            if constexpr (!B_TRANSPOSED) {
                                value = b[static_cast<size_t>(k0 + t) * static_cast<size_t>(n) + static_cast<size_t>(n0 + col)].value;
                            } else {
                                value = b[static_cast<size_t>(n0 + col) * static_cast<size_t>(k) + static_cast<size_t>(k0 + t)].value;
                            }
                        }
                        bytes_b[s] = value;
                    }
                };

                auto store_tile = [&](int k0, const BytesA& bytes_a, const BytesB& bytes_b) {
                    const int tile_k = (k - k0 < BK) ? (k - k0) : BK;
#pragma unroll
                    for (int s = 0; s < ELEMS_A; ++s) {
                        int r, t;
                        slot_a(s, r, t);
                        float value = 0.0f;
                        if (r < rows_valid && t < tile_k) {
                            value = decode_a[bytes_a[s]];
                        }
                        smem_a[t][r] = value;
                    }
#pragma unroll
                    for (int s = 0; s < ELEMS_B; ++s) {
                        int t, col;
                        slot_b(s, t, col);
                        float value = 0.0f;
                        if (t < tile_k && col < cols_valid) {
                            value = decode_b[bytes_b[s]];
                        }
                        smem_b[t][col] = value;
                    }
                };

                BytesA bytes_a;
                BytesB bytes_b;
                prefetch(0, bytes_a, bytes_b);
                store_tile(0, bytes_a, bytes_b);
                __syncthreads();

                float acc[TM][TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j] = 0.0f;
                    }
                }

                const int row0 = threadIdx.y * TM;
                const int col0 = threadIdx.x * TN;
                int k0 = 0;
                while (k0 < k) {
                    const int tile_k = (k - k0 < BK) ? (k - k0) : BK;
                    const int next_k0 = k0 + tile_k;
                    if (next_k0 < k) {
                        prefetch(next_k0, bytes_a, bytes_b);
                    }
                    for (int t = 0; t < tile_k; ++t) {
                        float a_reg[TM];
                        float b_reg[TN];
                        if constexpr (VEC_A == 4) {
                            const float4 v = *reinterpret_cast<const float4*>(&smem_a[t][row0]);
                            a_reg[0] = v.x;
                            a_reg[1] = v.y;
                            a_reg[2] = v.z;
                            a_reg[3] = v.w;
                        } else if constexpr (VEC_A == 2) {
                            const float2 v = *reinterpret_cast<const float2*>(&smem_a[t][row0]);
                            a_reg[0] = v.x;
                            a_reg[1] = v.y;
                        } else {
                            a_reg[0] = smem_a[t][row0];
                        }
                        if constexpr (VEC_B == 4) {
                            const float4 v = *reinterpret_cast<const float4*>(&smem_b[t][col0]);
                            b_reg[0] = v.x;
                            b_reg[1] = v.y;
                            b_reg[2] = v.z;
                            b_reg[3] = v.w;
                        } else if constexpr (VEC_B == 2) {
                            const float2 v = *reinterpret_cast<const float2*>(&smem_b[t][col0]);
                            b_reg[0] = v.x;
                            b_reg[1] = v.y;
                        } else {
                            b_reg[0] = smem_b[t][col0];
                        }
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
#pragma unroll
                            for (int j = 0; j < TN; ++j) {
                                acc[i][j] += a_reg[i] * b_reg[j];
                            }
                        }
                    }
                    if (next_k0 >= k) {
                        break;
                    }
                    __syncthreads();
                    store_tile(next_k0, bytes_a, bytes_b);
                    __syncthreads();
                    k0 = next_k0;
                }

#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int local_row = row0 + i;
                    if (local_row >= rows_valid) {
                        continue;
                    }
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int local_col = col0 + j;
                        if (local_col >= cols_valid) {
                            continue;
                        }
                        c[static_cast<size_t>(m0 + local_row) * static_cast<size_t>(n) + static_cast<size_t>(n0 + local_col)] = acc[i][j] * scale_out;
                    }
                }
            }

            template <int BM, int BN, int BK, int THREADS_M, int THREADS_N, typename T, bool A_TRANSPOSED, bool B_TRANSPOSED>
            void launch_fp8_gemm_config(const T* a, const T* b, float* c, int m, int k, int n, float scale_a, float scale_b, float scale_out, cudaStream_t stream) {
                const dim3 block_dim(THREADS_N, THREADS_M);
                const dim3 grid_dim(static_cast<unsigned>((n - 1) / BN + 1), static_cast<unsigned>((m - 1) / BM + 1));
                fp8_gemm_tiled_kernel<BM, BN, BK, THREADS_M, THREADS_N, T, A_TRANSPOSED, B_TRANSPOSED>
                    <<<grid_dim, block_dim, 0, stream>>>(a, b, c, m, k, n, scale_a, scale_b, scale_out);
            }

            template <typename T, bool A_TRANSPOSED, bool B_TRANSPOSED>
            void launch_fp8_gemm(const T* a, const T* b, float* c, int m, int k, int n, float scale_a, float scale_b, float scale_out, cudaStream_t stream) {
                // Pick the tile by how many 32x32 output tiles the problem has. The 16x16 tile
                // exposes the most parallelism for small products; the 32x32 / BK=128 variant
                // trades block count for vectorized register-tiled reuse when the grid still
                // fits in one wave; the 32x32 / BK=16 variant keeps enough blocks and enough
                // pipeline stages for large products.
                const long long tiles32 = static_cast<long long>((m - 1) / 32 + 1) * static_cast<long long>((n - 1) / 32 + 1);
                if (tiles32 >= 128) {
                    launch_fp8_gemm_config<32, 32, 16, 8, 16, T, A_TRANSPOSED, B_TRANSPOSED>(a, b, c, m, k, n, scale_a, scale_b, scale_out, stream);
                } else if (tiles32 >= 32) {
                    launch_fp8_gemm_config<32, 32, 128, 16, 16, T, A_TRANSPOSED, B_TRANSPOSED>(a, b, c, m, k, n, scale_a, scale_b, scale_out, stream);
                } else {
                    launch_fp8_gemm_config<16, 16, 64, 16, 16, T, A_TRANSPOSED, B_TRANSPOSED>(a, b, c, m, k, n, scale_a, scale_b, scale_out, stream);
                }
            }

        }  // namespace detail

        size_t FP8GEMM::get_workspace_size(int m, int k, int n, const Config& config) {
            (void)config;
            if (m <= 0 || k <= 0 || n <= 0) {
                throw std::invalid_argument("FP8GEMM::get_workspace_size: m, k and n must be positive, got m=" + std::to_string(m) + " k=" + std::to_string(k)
                                            + " n=" + std::to_string(n));
            }
            const auto checked_mul = [](size_t lhs, size_t rhs, const char* what) {
                if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
                    throw std::invalid_argument(std::string("FP8GEMM::get_workspace_size: ") + what + " overflows size_t");
                }
                return lhs * rhs;
            };
            const size_t a_size = checked_mul(checked_mul(static_cast<size_t>(m), static_cast<size_t>(k), "A element count"), sizeof(FP8E4M3), "A byte size");
            const size_t b_size = checked_mul(checked_mul(static_cast<size_t>(k), static_cast<size_t>(n), "B element count"), sizeof(FP8E4M3), "B byte size");
            const size_t c_size = checked_mul(checked_mul(static_cast<size_t>(m), static_cast<size_t>(n), "C element count"), sizeof(float), "C byte size");

            constexpr size_t alignment = 256;
            const auto align = [&](size_t bytes, const char* what) {
                if (bytes > std::numeric_limits<size_t>::max() - (alignment - 1)) {
                    throw std::invalid_argument(std::string("FP8GEMM::get_workspace_size: ") + what + " alignment overflows size_t");
                }
                return ((bytes + alignment - 1) / alignment) * alignment;
            };
            const size_t aligned_a = align(a_size, "A");
            const size_t aligned_b = align(b_size, "B");
            const size_t aligned_c = align(c_size, "C");
            if (aligned_a > std::numeric_limits<size_t>::max() - aligned_b) {
                throw std::invalid_argument("FP8GEMM::get_workspace_size: workspace size overflows size_t");
            }
            const size_t ab_sum = aligned_a + aligned_b;
            if (aligned_c > std::numeric_limits<size_t>::max() - ab_sum) {
                throw std::invalid_argument("FP8GEMM::get_workspace_size: workspace size overflows size_t");
            }
            return ab_sum + aligned_c;
        }

        namespace {

            /// Reject non-positive dimensions, which would give an invalid grid.
            void require_positive_dims(int m, int k, int n, const char* fn) {
                if (m <= 0 || k <= 0 || n <= 0) {
                    throw ::std::invalid_argument(::std::string(fn) + ": m, k and n must be positive, got m=" + ::std::to_string(m) + " k=" + ::std::to_string(k)
                                                  + " n=" + ::std::to_string(n));
                }
            }

        }  // namespace

        void FP8GEMM::forward(const FP8E4M3* a, const FP8E4M3* b, float* output, int m, int k, int n, Config config, cudaStream_t stream) {
            require_positive_dims(m, k, n, "FP8GEMM::forward");

            detail::launch_fp8_gemm<FP8E4M3, false, false>(a, b, output, m, k, n, config.scale_a, config.scale_b, config.scale_out, stream);

            CUDA_CHECK(cudaGetLastError());
        }

        void FP8GEMM::forward_async(const FP8E4M3* a, const FP8E4M3* b, float* output, int m, int k, int n, Config config, cudaStream_t stream) {
            forward(a, b, output, m, k, n, config, stream);
        }

        void FP8GEMM::backward(
            const FP8E4M3* grad_output, const FP8E4M3* a, const FP8E4M3* b, float* grad_a, float* grad_b, int m, int k, int n, Config config, cudaStream_t stream) {
            require_positive_dims(m, k, n, "FP8GEMM::backward");
            // grad_a = G * B^T [m x k] and grad_b = A^T * G [k x n]; the transposed flags make
            // the kernel read the operands in transposed layout, and scale_out is applied.
            FP8GEMM::Config grad_a_config;
            grad_a_config.scale_a = config.scale_out;
            grad_a_config.scale_b = config.scale_b;
            grad_a_config.scale_out = 1.0f;
            detail::launch_fp8_gemm<FP8E4M3, false, true>(grad_output, b, grad_a, m, n, k, grad_a_config.scale_a, grad_a_config.scale_b, grad_a_config.scale_out, stream);
            CUDA_CHECK(cudaGetLastError());

            FP8GEMM::Config grad_b_config;
            grad_b_config.scale_a = config.scale_a;
            grad_b_config.scale_b = config.scale_out;
            grad_b_config.scale_out = 1.0f;
            // grad_b = A^T * G, with A read transposed.
            detail::launch_fp8_gemm<FP8E4M3, true, false>(a, grad_output, grad_b, k, m, n, grad_b_config.scale_a, grad_b_config.scale_b, grad_b_config.scale_out, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        void FP8E5M2GEMM::forward(const FP8E5M2* a, const FP8E5M2* b, float* output, int m, int k, int n, Config config, cudaStream_t stream) {
            require_positive_dims(m, k, n, "FP8E5M2GEMM::forward");

            // Instantiate with the caller's own format.
            detail::launch_fp8_gemm<FP8E5M2, false, false>(a, b, output, m, k, n, config.scale_a, config.scale_b, config.scale_out, stream);

            CUDA_CHECK(cudaGetLastError());
        }

    }  // namespace quantize
}  // namespace nova
