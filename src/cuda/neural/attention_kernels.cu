/**
 * @file attention_kernels.cu
 * @brief Device multi-head SDPA kernels (milestone v2.29)
 *
 * Milestone v2.29: the public sdpa_forward/sdpa_backward in
 * tensor_parallel_attention.cpp used to compute multi-head scaled-dot-product
 * attention ON THE HOST — full D2H copies, host loops over
 * m x local_heads x m x head_dim, H2D copies back — once per block per
 * train_step. That was the binding deep-transformer training-latency
 * constraint (Round-28 LEARN M3; the v2.26 header deferred the move). This
 * module is the exact port of the host algorithm to CUDA, behind the detail::
 * entry points declared in tensor_parallel_attention.h and wired into the
 * public sdpa_forward/sdpa_backward in P2 (mirroring optimizers_kernels.cu).
 *
 * Layout (matches the public API): q/k/v/dq/dk/dv/out are [m x local_heads x
 * head_dim], position-major then head then dim; key j sits at
 * [j*local_heads*head_dim + h*head_dim + d].
 *
 * Parallel mapping:
 *
 * - Forward (head_dim <= 256): one warp per (position, head) query row, eight
 *   warps per block ordered head-major so the warps of a block stream the same
 *   head's key/value rows in lockstep and share the cache lines. Each lane owns
 *   ceil(head_dim/32) register slots of q, of the online-softmax output
 *   accumulator and of every key/value row; the key score is an all-lane warp
 *   reduction and the online softmax rescales the register accumulators only
 *   when a new max appears. No shared memory, no atomics, no block barriers.
 *   head_dim is dispatched to a register-slot template (1/2/4/8 slots per
 *   lane); larger head_dim keeps the original block-per-row kernel as a
 *   fallback.
 *
 * - Backward (head_dim <= 256): two warp-per-row kernels with no global
 *   atomics. Kernel A walks query rows (head-major), maintains the online
 *   softmax plus the two weighted sums needed for dQ (sum exp(s-max)*dP*k and
 *   sum exp(s-max)*k), writes dQ once and stores three per-query-row scalars
 *   (running max, 1/sum, weighted dP mean) in a small stream-ordered
 *   workspace. Kernel B walks key rows (head-major), recomputes scores and dP
 *   against the stored per-query-row stats, and writes dK/dV once. dq/dk/dv are
 *   fully overwritten (no pre-zeroing needed on this path). The workspace is
 *   allocated and released with cudaMallocFromPoolAsync/cudaFreeAsync from a
 *   private memory pool on the caller's stream, so its lifetime is
 *   stream-ordered and concurrent streams never share it.
 *
 * - Backward fallback (head_dim > 256): the original block-per-row kernel that
 *   reduces dQ in shared memory and accumulates dK/dV with global atomics; the
 *   wrapper zeroes dq/dk/dv first on this path.
 *
 * Dynamic shared memory: the fast paths use none; validate_sdpa_dims still
 * reserves (kSdpaBlock / 32 + head_dim) floats because the fallback kernels
 * need exactly that, and rejects a head_dim past the device limit with the
 * computed requirement.
 */

#include "cuda/neural/tensor_parallel_attention.h"

#include "cuda/device/error.h"
#include "cuda/testing/test_isolation.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace cuda::neural {

    namespace {

        constexpr int kSdpaBlock = 256;  // multiple of 32 (reductions use full masks)
        constexpr int kSdpaWarps = kSdpaBlock / 32;
        constexpr float kMinusInf = -1e30f;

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

            float max_run = kMinusInf;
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

            float max_run = kMinusInf;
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

        // ---------------------------------------------------------------------
        // Large-head_dim fallbacks (head_dim > 256): the original block-per-row
        // kernels. Kept verbatim so arbitrary head_dim up to the shared-memory
        // limit keeps its exact error contract and numeric behaviour.
        // ---------------------------------------------------------------------

        // Lane collapse of a per-thread sum/max across the block. `red` must hold at
        // least blockDim/32 floats; the reduced value is valid in ALL threads on
        // return (kSdpaBlock threads are always active, so no partial-warp UB).
        //
        // The entry __syncthreads() is load-bearing: this helper both returns `red[0]`
        // (a read every thread issues after the final barrier) AND writes `red[wid]`
        // (lane 0's STS) at its start. Kernels call it several times on the same
        // buffer, so without the entry barrier the first writer of the next call races
        // the last reader of the previous call (compute-sanitizer racecheck-verified;
        // masked natively only by warp lockstep).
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
                float acc = (threadIdx.x < kSdpaBlock / 32) ? red[threadIdx.x] : kMinusInf;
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

            float max_s = kMinusInf;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                max_s = fmaxf(max_s, key_score(qr, k, j, pos_stride, hoff, hd, inv));
            }
            max_s = block_reduce_max(max_s, red);

            float sum = 0.0f;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                const float expv = __expf(key_score(qr, k, j, pos_stride, hoff, hd, inv) - max_s);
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

            float max_s = kMinusInf;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                max_s = fmaxf(max_s, key_score(qr, k, j, pos_stride, hoff, hd, inv));
            }
            max_s = block_reduce_max(max_s, red);

            float esum = 0.0f, wsum = 0.0f;
            for (int j = threadIdx.x; j < m; j += kSdpaBlock) {
                const float expv = __expf(key_score(qr, k, j, pos_stride, hoff, hd, inv) - max_s);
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
                const float expv = __expf(key_score(qr, k, j, pos_stride, hoff, hd, inv) - max_s);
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

            // The fallback kernels use (kSdpaBlock / 32 + head_dim) floats of dynamic
            // shared memory. Past the per-block limit CUDA rejects the launch with a
            // generic "invalid argument", which names neither the parameter nor the
            // limit — measured with head_dim = 20000, which needs 78 KiB against the
            // 48 KiB default. Reject it here with the computed requirement so the
            // caller knows what to change.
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

        // Stream-ordered scratch allocation from a library-owned memory pool. The
        // default pool returns idle blocks to the OS, and on this setup the first
        // allocation after such a release costs ~1 ms (measured with
        // cudaMallocAsync + cudaFreeAsync + sync: ~1 ms with the default release
        // threshold vs ~6 us when the pool keeps the block). The pool therefore
        // keeps up to 32 MiB idle; workspaces above that may still be released,
        // which only affects very large m * local_heads. One pool per device,
        // created on first use and released by the singleton reset registry before
        // a test harness resets the CUDA context (the same contract as the cuBLAS
        // handle cache); ordinary process teardown does not call CUDA from a
        // static destructor.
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
