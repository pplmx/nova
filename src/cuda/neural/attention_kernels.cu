/**
 * @file attention_kernels.cu
 * @brief Device multi-head scaled-dot-product attention kernels.
 *
 * Forward and backward use warp-per-row online-softmax kernels for head_dim <= 256:
 * forward writes the output directly; backward reuses per-query-row stats in a
 * stream-ordered workspace so dQ/dK/dV are written once without atomics. For larger
 * head_dim a block-per-row fallback uses shared memory and global atomics.
 */

#include "cuda/neural/tensor_parallel_attention.h"

#include "cuda/device/error.h"
#include "cuda/testing/test_isolation.h"

#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace cuda::neural {

    namespace {

        constexpr int kSdpaBlock = 256;  // multiple of 32 (reductions use full masks)
        constexpr int kSdpaWarps = kSdpaBlock / 32;
        // Must be strictly below every finite score: a finite sentinel loses the
        // max comparison for legitimate scores below it and leaves exp() summing to 0.
        __device__ __forceinline__ float minus_infinity() {
            return -__int_as_float(0x7f800000U);
        }

        // Warp-wide sum broadcast: every lane ends with the total. Used for the
        // key-score and dP dots; all 32 lanes are always active in these kernels
        // (inactive rows return as a whole warp before any shuffle).
        __device__ __forceinline__ float warp_allreduce_sum(float v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, offset);
            }
            return v;
        }

        // ---------------------------------------------------------------------
        // Fast forward: one warp per (position, head) query row, online softmax.
        // R register slots per lane, each lane handling dims lane + r*32.
        // ---------------------------------------------------------------------
        template <int R>
        __global__ void sdpa_forward_warp_kernel(
            const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out, int m, int local_heads, int hd) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t row = static_cast<int64_t>(blockIdx.x) * kSdpaWarps + warp;
            const int64_t rows = static_cast<int64_t>(m) * local_heads;
            if (row >= rows) {
                return;
            }
            const int head = static_cast<int>(row / m);
            const int pos = static_cast<int>(row - static_cast<int64_t>(head) * m);
            const float inv = 1.0f / sqrtf(static_cast<float>(hd));
            const size_t pos_stride = static_cast<size_t>(local_heads) * static_cast<size_t>(hd);
            const size_t hoff = static_cast<size_t>(head) * static_cast<size_t>(hd);

            const float* qr = q + static_cast<size_t>(pos) * pos_stride + hoff;
            float qreg[R];
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                qreg[r] = (d < hd) ? qr[d] : 0.0f;
                acc[r] = 0.0f;
            }

            float max_run = minus_infinity();
            float sum = 0.0f;
            for (int j = 0; j < m; ++j) {
                const size_t joff = static_cast<size_t>(j) * pos_stride + hoff;
                const float* krow = k + joff;
                const float* vrow = v + joff;
                float kreg[R];
                float vreg[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + r * 32;
                    kreg[r] = (d < hd) ? krow[d] : 0.0f;
                    vreg[r] = (d < hd) ? vrow[d] : 0.0f;
                }
                float s = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    s += qreg[r] * kreg[r];
                }
                s = warp_allreduce_sum(s) * inv;
                // Every lane holds the same score, so this branch is warp-uniform.
                if (s > max_run) {
                    const float corr = __expf(max_run - s);
                    sum = sum * corr + 1.0f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] = acc[r] * corr + vreg[r];
                    }
                    max_run = s;
                } else {
                    const float p = __expf(s - max_run);
                    sum += p;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] += p * vreg[r];
                    }
                }
            }

            const float inv_sum = 1.0f / sum;
            float* orow = out + static_cast<size_t>(pos) * pos_stride + hoff;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                if (d < hd) {
                    orow[d] = acc[r] * inv_sum;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Fast backward pass A: one warp per query row. Produces dQ and the three
        // per-query-row stats (max, 1/sum, delta = sum_j P_j dP_j) that pass B
        // consumes. delta_j = exp(s - max)/sum * (dP - delta) * inv.
        // ---------------------------------------------------------------------
        template <int R>
        __global__ void sdpa_backward_dq_kernel(const float* __restrict__ q,
                                                const float* __restrict__ k,
                                                const float* __restrict__ v,
                                                const float* __restrict__ dout,
                                                float* __restrict__ dq,
                                                float* __restrict__ stats,
                                                int m,
                                                int local_heads,
                                                int hd) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t row = static_cast<int64_t>(blockIdx.x) * kSdpaWarps + warp;
            const int64_t rows = static_cast<int64_t>(m) * local_heads;
            if (row >= rows) {
                return;
            }
            const int head = static_cast<int>(row / m);
            const int pos = static_cast<int>(row - static_cast<int64_t>(head) * m);
            const float inv = 1.0f / sqrtf(static_cast<float>(hd));
            const size_t pos_stride = static_cast<size_t>(local_heads) * static_cast<size_t>(hd);
            const size_t hoff = static_cast<size_t>(head) * static_cast<size_t>(hd);
            const size_t row_off = static_cast<size_t>(pos) * pos_stride + hoff;

            const float* qr = q + row_off;
            const float* doutr = dout + row_off;
            float qreg[R];
            float dreg[R];
            float ak[R];
            float bk[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                qreg[r] = (d < hd) ? qr[d] : 0.0f;
                dreg[r] = (d < hd) ? doutr[d] : 0.0f;
                ak[r] = 0.0f;  // sum_j exp(s-max) dP_j k_j
                bk[r] = 0.0f;  // sum_j exp(s-max) k_j
            }

            float max_run = minus_infinity();
            float sum = 0.0f;
            float delta_num = 0.0f;  // sum_j exp(s-max) dP_j
            for (int j = 0; j < m; ++j) {
                const size_t joff = static_cast<size_t>(j) * pos_stride + hoff;
                const float* krow = k + joff;
                const float* vrow = v + joff;
                float kreg[R];
                float vreg[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + r * 32;
                    kreg[r] = (d < hd) ? krow[d] : 0.0f;
                    vreg[r] = (d < hd) ? vrow[d] : 0.0f;
                }
                float s = 0.0f;
                float dp = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    s += qreg[r] * kreg[r];
                    dp += dreg[r] * vreg[r];
                }
                s = warp_allreduce_sum(s) * inv;
                dp = warp_allreduce_sum(dp);
                if (s > max_run) {
                    const float corr = __expf(max_run - s);
                    sum = sum * corr + 1.0f;
                    delta_num = delta_num * corr + dp;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        ak[r] = ak[r] * corr + dp * kreg[r];
                        bk[r] = bk[r] * corr + kreg[r];
                    }
                    max_run = s;
                } else {
                    const float p = __expf(s - max_run);
                    sum += p;
                    delta_num += p * dp;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        ak[r] += p * dp * kreg[r];
                        bk[r] += p * kreg[r];
                    }
                }
            }

            const float inv_sum = 1.0f / sum;
            const float delta = delta_num * inv_sum;
            float* dqrow = dq + row_off;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                if (d < hd) {
                    dqrow[d] = inv * inv_sum * (ak[r] - delta * bk[r]);
                }
            }
            const size_t srow = static_cast<size_t>(row);
            const size_t total = static_cast<size_t>(rows);
            stats[srow] = max_run;
            stats[total + srow] = inv_sum;
            stats[2 * total + srow] = delta;
        }

        // ---------------------------------------------------------------------
        // Fast backward pass B: one warp per key row. Recomputes scores and dP
        // from the per-query-row stats and writes dK/dV once, so no global
        // atomics and no zeroing are needed.
        // ---------------------------------------------------------------------
        template <int R>
        __global__ void sdpa_backward_dkdv_kernel(const float* __restrict__ q,
                                                  const float* __restrict__ k,
                                                  const float* __restrict__ v,
                                                  const float* __restrict__ dout,
                                                  const float* __restrict__ stats,
                                                  float* __restrict__ dk,
                                                  float* __restrict__ dv,
                                                  int m,
                                                  int local_heads,
                                                  int hd) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t row = static_cast<int64_t>(blockIdx.x) * kSdpaWarps + warp;
            const int64_t rows = static_cast<int64_t>(m) * local_heads;
            if (row >= rows) {
                return;
            }
            const int head = static_cast<int>(row / m);
            const int kpos = static_cast<int>(row - static_cast<int64_t>(head) * m);
            const float inv = 1.0f / sqrtf(static_cast<float>(hd));
            const size_t pos_stride = static_cast<size_t>(local_heads) * static_cast<size_t>(hd);
            const size_t hoff = static_cast<size_t>(head) * static_cast<size_t>(hd);
            const size_t row_off = static_cast<size_t>(kpos) * pos_stride + hoff;

            const float* krow = k + row_off;
            const float* vrow = v + row_off;
            float kreg[R];
            float vreg[R];
            float dkreg[R];
            float dvreg[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                kreg[r] = (d < hd) ? krow[d] : 0.0f;
                vreg[r] = (d < hd) ? vrow[d] : 0.0f;
                dkreg[r] = 0.0f;
                dvreg[r] = 0.0f;
            }

            const size_t total = static_cast<size_t>(rows);
            for (int i = 0; i < m; ++i) {
                const size_t ioff = static_cast<size_t>(i) * pos_stride + hoff;
                const float* qrow = q + ioff;
                const float* drow = dout + ioff;
                float qreg[R];
                float dreg[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + r * 32;
                    qreg[r] = (d < hd) ? qrow[d] : 0.0f;
                    dreg[r] = (d < hd) ? drow[d] : 0.0f;
                }
                float s = 0.0f;
                float dp = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    s += qreg[r] * kreg[r];
                    dp += dreg[r] * vreg[r];
                }
                s = warp_allreduce_sum(s) * inv;
                dp = warp_allreduce_sum(dp);
                const size_t irow = static_cast<size_t>(head) * static_cast<size_t>(m) + static_cast<size_t>(i);
                const float max_i = stats[irow];
                const float inv_sum_i = stats[total + irow];
                const float delta_i = stats[2 * total + irow];
                const float p = __expf(s - max_i) * inv_sum_i;
                const float ds = p * (dp - delta_i) * inv;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    dkreg[r] += ds * qreg[r];
                    dvreg[r] += p * dreg[r];
                }
            }

            float* dkrow = dk + row_off;
            float* dvrow = dv + row_off;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + r * 32;
                if (d < hd) {
                    dkrow[d] = dkreg[r];
                    dvrow[d] = dvreg[r];
                }
            }
        }

        // Large-head_dim fallbacks (head_dim > 256): block-per-row kernels.

        // Block-wide sum reduction; `red` needs blockDim/32 floats and the result is
        // valid in all threads. The entry barrier prevents a later call's first write
        // from racing the previous call's final read of red[0].
        __device__ float block_reduce_sum(float v, float* red) {
            __syncthreads();
            constexpr unsigned kFull = 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_down_sync(kFull, v, o);
            }
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) {
                red[wid] = v;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float acc = (threadIdx.x < kSdpaBlock / 32) ? red[threadIdx.x] : 0.0f;
                for (int o = 16; o > 0; o >>= 1) {
                    acc += __shfl_down_sync(kFull, acc, o);
                }
                if (lane == 0) {
                    red[0] = acc;
                }
            }
            __syncthreads();
            return red[0];
        }

        __device__ float block_reduce_max(float v, float* red) {
            __syncthreads();
            constexpr unsigned kFull = 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1) {
                v = fmaxf(v, __shfl_down_sync(kFull, v, o));
            }
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) {
                red[wid] = v;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float acc = (threadIdx.x < kSdpaBlock / 32) ? red[threadIdx.x] : minus_infinity();
                for (int o = 16; o > 0; o >>= 1) {
                    acc = fmaxf(acc, __shfl_down_sync(kFull, acc, o));
                }
                if (lane == 0) {
                    red[0] = acc;
                }
            }
            __syncthreads();
            return red[0];
        }

        // Score of key j against query row qr: q[p,h] . k[j,h] / sqrt(hd).
        __device__ float key_score(const float* qr, const float* k, int j, size_t pos_stride, size_t hoff, int hd, float inv) {
            const float* kj = k + static_cast<size_t>(j) * pos_stride + hoff;
            float s = 0.0f;
            for (int d = 0; d < hd; ++d) {
                s += qr[d] * kj[d];
            }
            return s * inv;
        }

        // exp(score - max_score) must never exceed 1: recomputing a score in a later
        // pass can differ from the max-used pass by rounding, and for very large
        // finite magnitudes that positive rounding error would overflow exp() to inf.
        __device__ __forceinline__ float exp_shifted(float score, float max_score) {
            const float diff = score - max_score;
            return __expf(diff > 0.0f ? 0.0f : diff);
        }

        // out = softmax_j( q[p,h] . k[j,h] / sqrt(d) ) v[j,h] per (p,h).
        // Dynamic shared memory: red[kSdpaBlock/32] + out_acc[hd].
        __global__ void sdpa_forward_fallback_kernel(const float* q, const float* k, const float* v, float* out, int m, int local_heads, int hd) {
            const int grid_row = blockIdx.x;
            const int head = grid_row % local_heads;
            const int pos = grid_row / local_heads;
            const float inv = 1.0f / sqrtf(static_cast<float>(hd));
            extern __shared__ float sh[];
            float* red = sh;
            float* out_acc = sh + kSdpaBlock / 32;
            const size_t pos_stride = static_cast<size_t>(local_heads) * hd;
            const size_t hoff = static_cast<size_t>(head) * hd;
            const float* qr = q + static_cast<size_t>(pos) * pos_stride + hoff;

            for (int d = threadIdx.x; d < hd; d += kSdpaBlock) {
                out_acc[d] = 0.0f;
            }
            __syncthreads();

            float max_s = minus_infinity();
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                max_s = fmaxf(max_s, key_score(qr, k, j, pos_stride, hoff, hd, inv));
            }
            max_s = block_reduce_max(max_s, red);

            float sum = 0.0f;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                const float expv = exp_shifted(key_score(qr, k, j, pos_stride, hoff, hd, inv), max_s);
                sum += expv;
                const float* vj = v + static_cast<size_t>(j) * pos_stride + hoff;
                for (int d = 0; d < hd; ++d) {
                    atomicAdd(&out_acc[d], expv * vj[d]);
                }
            }
            sum = block_reduce_sum(sum, red);

            for (int d = threadIdx.x; d < hd; d += kSdpaBlock) {
                out[static_cast<size_t>(pos) * pos_stride + hoff + d] = out_acc[d] / sum;
            }
        }

        // Analytic backward fallback: writes dq/dk/dv (must be zeroed by the
        // caller/wrapper — the public API overwrites them). Shared: red[kSdpaBlock/32]
        // + qacc[hd].
        __global__ void sdpa_backward_fallback_kernel(
            const float* q, const float* k, const float* v, const float* dout, float* dq, float* dk, float* dv, int m, int local_heads, int hd) {
            const int grid_row = blockIdx.x;
            const int head = grid_row % local_heads;
            const int pos = grid_row / local_heads;
            const float inv = 1.0f / sqrtf(static_cast<float>(hd));
            extern __shared__ float sh[];
            float* red = sh;
            float* qacc = sh + kSdpaBlock / 32;
            const size_t pos_stride = static_cast<size_t>(local_heads) * hd;
            const size_t hoff = static_cast<size_t>(head) * hd;
            const float* qr = q + static_cast<size_t>(pos) * pos_stride + hoff;
            const float* doutr = dout + static_cast<size_t>(pos) * pos_stride + hoff;
            const float* kbase = k + hoff;  // key j row: kbase + j*pos_stride
            const float* vbase = v + hoff;  // value j row: vbase + j*pos_stride
            const float* kq = qr;

            for (int d = threadIdx.x; d < hd; d += kSdpaBlock) {
                qacc[d] = 0.0f;
            }
            __syncthreads();

            float max_s = minus_infinity();
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                max_s = fmaxf(max_s, key_score(qr, k, j, pos_stride, hoff, hd, inv));
            }
            max_s = block_reduce_max(max_s, red);

            float esum = 0.0f, wsum = 0.0f;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                const float expv = exp_shifted(key_score(qr, k, j, pos_stride, hoff, hd, inv), max_s);
                esum += expv;
                const float* vj = vbase + static_cast<size_t>(j) * pos_stride;
                float dp = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dp += doutr[d] * vj[d];
                }
                wsum += expv * dp;
            }
            esum = block_reduce_sum(esum, red);
            wsum = block_reduce_sum(wsum, red);
            const float inv_sum = 1.0f / esum;
            const float weighted = wsum * inv_sum;

            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                const float expv = exp_shifted(key_score(qr, k, j, pos_stride, hoff, hd, inv), max_s);
                const float p = expv * inv_sum;
                const float* vj = vbase + static_cast<size_t>(j) * pos_stride;
                float dp = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dp += doutr[d] * vj[d];
                }
                const float ds = p * (dp - weighted) * inv;
                const float* kj = kbase + static_cast<size_t>(j) * pos_stride;
                for (int d = 0; d < hd; ++d) {
                    atomicAdd(&qacc[d], ds * kj[d]);
                }
                float* dvj = dv + static_cast<size_t>(j) * pos_stride + hoff;
                float* dkj = dk + static_cast<size_t>(j) * pos_stride + hoff;
                for (int d = 0; d < hd; ++d) {
                    atomicAdd(&dvj[d], p * doutr[d]);
                    atomicAdd(&dkj[d], ds * kq[d]);
                }
            }
            __syncthreads();
            float* dqout = dq + static_cast<size_t>(pos) * pos_stride + hoff;
            for (int d = threadIdx.x; d < hd; d += kSdpaBlock) {
                dqout[d] = qacc[d];
            }
        }

        void validate_sdpa_dims(int m, int local_heads, int head_dim, const char* fn) {
            if (m <= 0 || local_heads <= 0 || head_dim <= 0) {
                throw std::invalid_argument(std::string(fn) + " requires positive m, local_heads, head_dim");
            }

            // Reject head_dim whose required dynamic shared memory exceeds the device
            // per-block limit, before CUDA reports a generic invalid launch.
            constexpr int kReductionSlots = kSdpaBlock / 32;
            const size_t required_bytes = static_cast<size_t>(kReductionSlots + head_dim) * sizeof(float);

            int max_shared_per_block = 0;
            if (cudaDeviceGetAttribute(&max_shared_per_block, cudaDevAttrMaxSharedMemoryPerBlock, 0) == cudaSuccess && max_shared_per_block > 0) {
                if (required_bytes > static_cast<size_t>(max_shared_per_block)) {
                    throw std::invalid_argument(std::string(fn) + ": head_dim " + std::to_string(head_dim) + " needs " + std::to_string(required_bytes)
                                                + " bytes of shared memory per block, exceeding the device limit of " + std::to_string(max_shared_per_block));
                }
            }
        }

        constexpr int kFastHeadDimMax = 256;  // 8 register slots per lane

        // Stream-ordered scratch from one library-owned pool per device, keeping up
        // to 32 MiB idle to avoid costly reallocation. Pools are created on first use
        // and released through the singleton reset registry before test harnesses
        // reset the CUDA context.
        struct SdpaWorkspacePoolState {
            std::mutex mutex;
            std::unordered_map<int, cudaMemPool_t> pools;
        };

        SdpaWorkspacePoolState& sdpa_workspace_pool_state() {
            static SdpaWorkspacePoolState state;
            return state;
        }

        void sdpa_release_workspace_pools() {
            auto& state = sdpa_workspace_pool_state();
            const std::lock_guard<std::mutex> lock(state.mutex);
            for (const auto& entry : state.pools) {
                (void)cudaMemPoolDestroy(entry.second);
            }
            state.pools.clear();
        }

        cudaMemPool_t sdpa_workspace_pool() {
            constexpr uint64_t kPoolReleaseThreshold = 32ull << 20;
            auto& state = sdpa_workspace_pool_state();
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            const std::lock_guard<std::mutex> lock(state.mutex);
            const auto found = state.pools.find(device);
            if (found != state.pools.end()) {
                return found->second;
            }
            cudaMemPoolProps props {};
            props.allocType = cudaMemAllocationTypePinned;
            props.location.type = cudaMemLocationTypeDevice;
            props.location.id = device;
            cudaMemPool_t pool = nullptr;
            CUDA_CHECK(cudaMemPoolCreate(&pool, &props));
            uint64_t threshold = kPoolReleaseThreshold;
            const cudaError_t status = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
            if (status != cudaSuccess) {
                (void)cudaMemPoolDestroy(pool);
                CUDA_CHECK(status);
            }
            state.pools.emplace(device, pool);
            return pool;
        }

        /// Releases the cached pools when the test harness resets the CUDA context.
        struct SdpaWorkspacePoolRegistration {
            SdpaWorkspacePoolRegistration() {
                cuda::testing::register_singleton_resetter("SdpaWorkspacePools", [] { sdpa_release_workspace_pools(); });
            }
        } g_sdpa_workspace_pool_registration;

        template <int R>
        void launch_forward_fast(const float* q, const float* k, const float* v, float* out, int m, int local_heads, int hd, int grid, cudaStream_t stream) {
            sdpa_forward_warp_kernel<R><<<grid, kSdpaBlock, 0, stream>>>(q, k, v, out, m, local_heads, hd);
        }

        template <int R>
        void launch_backward_fast(const float* q,
                                  const float* k,
                                  const float* v,
                                  const float* dout,
                                  float* dq,
                                  float* dk,
                                  float* dv,
                                  float* stats,
                                  int m,
                                  int local_heads,
                                  int hd,
                                  int grid,
                                  cudaStream_t stream) {
            sdpa_backward_dq_kernel<R><<<grid, kSdpaBlock, 0, stream>>>(q, k, v, dout, dq, stats, m, local_heads, hd);
            sdpa_backward_dkdv_kernel<R><<<grid, kSdpaBlock, 0, stream>>>(q, k, v, dout, stats, dk, dv, m, local_heads, hd);
        }

    }  // namespace

    namespace detail {

        void sdpa_forward_device(const float* q, const float* k, const float* v, float* out, int m, int local_heads, int head_dim, cudaStream_t stream) {
            validate_sdpa_dims(m, local_heads, head_dim, "sdpa_forward_device");
            const size_t grid_size = static_cast<size_t>(m) * static_cast<size_t>(local_heads);
            if (grid_size > 0x7fffffffu) {
                throw std::invalid_argument("sdpa_forward_device: m * local_heads exceeds the gridDim.x max");
            }
            if (head_dim <= kFastHeadDimMax) {
                const int grid = static_cast<int>((grid_size + kSdpaWarps - 1) / kSdpaWarps);
                if (head_dim <= 32) {
                    launch_forward_fast<1>(q, k, v, out, m, local_heads, head_dim, grid, stream);
                } else if (head_dim <= 64) {
                    launch_forward_fast<2>(q, k, v, out, m, local_heads, head_dim, grid, stream);
                } else if (head_dim <= 128) {
                    launch_forward_fast<4>(q, k, v, out, m, local_heads, head_dim, grid, stream);
                } else {
                    launch_forward_fast<8>(q, k, v, out, m, local_heads, head_dim, grid, stream);
                }
            } else {
                const int grid = static_cast<int>(grid_size);
                const int shared = (kSdpaBlock / 32 + head_dim) * sizeof(float);
                sdpa_forward_fallback_kernel<<<grid, kSdpaBlock, shared, stream>>>(q, k, v, out, m, local_heads, head_dim);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        void sdpa_backward_device(
            const float* q, const float* k, const float* v, const float* dout, float* dq, float* dk, float* dv, int m, int local_heads, int head_dim, cudaStream_t stream) {
            validate_sdpa_dims(m, local_heads, head_dim, "sdpa_backward_device");
            const size_t grid_size = static_cast<size_t>(m) * static_cast<size_t>(local_heads);
            if (grid_size > 0x7fffffffu) {
                throw std::invalid_argument("sdpa_backward_device: m * local_heads exceeds the gridDim.x max");
            }
            if (head_dim <= kFastHeadDimMax) {
                // Pass B needs three floats per (position, head) query row; the
                // stream-ordered allocation is released on the same stream after the
                // launches, so its lifetime covers both kernels without a host sync.
                float* stats = nullptr;
                CUDA_CHECK(cudaMallocFromPoolAsync(&stats, grid_size * 3 * sizeof(float), sdpa_workspace_pool(), stream));
                const int grid = static_cast<int>((grid_size + kSdpaWarps - 1) / kSdpaWarps);
                const cudaError_t launch_status = [&] {
                    if (head_dim <= 32) {
                        launch_backward_fast<1>(q, k, v, dout, dq, dk, dv, stats, m, local_heads, head_dim, grid, stream);
                    } else if (head_dim <= 64) {
                        launch_backward_fast<2>(q, k, v, dout, dq, dk, dv, stats, m, local_heads, head_dim, grid, stream);
                    } else if (head_dim <= 128) {
                        launch_backward_fast<4>(q, k, v, dout, dq, dk, dv, stats, m, local_heads, head_dim, grid, stream);
                    } else {
                        launch_backward_fast<8>(q, k, v, dout, dq, dk, dv, stats, m, local_heads, head_dim, grid, stream);
                    }
                    return cudaGetLastError();
                }();
                if (launch_status != cudaSuccess) {
                    (void)cudaFreeAsync(stats, stream);
                    CUDA_CHECK(launch_status);
                }
                CUDA_CHECK(cudaFreeAsync(stats, stream));
            } else {
                const size_t n = grid_size * static_cast<size_t>(head_dim);
                // The fallback accumulates dK/dV across query rows with global atomics,
                // so zero first; the fast path overwrites every element exactly once.
                CUDA_CHECK(cudaMemsetAsync(dq, 0, n * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(dk, 0, n * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(dv, 0, n * sizeof(float), stream));
                const int grid = static_cast<int>(grid_size);
                const int shared = (kSdpaBlock / 32 + head_dim) * sizeof(float);
                sdpa_backward_fallback_kernel<<<grid, kSdpaBlock, shared, stream>>>(q, k, v, dout, dq, dk, dv, m, local_heads, head_dim);
                CUDA_CHECK(cudaGetLastError());
            }
        }

    }  // namespace detail

}  // namespace cuda::neural
