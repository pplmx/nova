#include "cuda/neural/loss/loss_functions.h"
#include "cuda/device/error.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cuda::neural::loss {

    float cross_entropy_loss(const float* predictions, const int* targets, float* output, int batch_size, int num_classes, const CrossEntropyConfig& config, cudaStream_t stream) {
        // Reject invalid geometry; an empty batch returns 0.
        if (batch_size < 0 || num_classes <= 0) {
            throw std::invalid_argument(
                "cross_entropy_loss: batch_size must be non-negative and num_classes "
                "positive, got batch_size="
                + std::to_string(batch_size) + " num_classes=" + std::to_string(num_classes));
        }
        if (batch_size == 0) {
            return 0.0f;
        }

        std::vector<float> log_probs(batch_size * num_classes);
        float total_loss = 0.0f;

        // Validate targets before indexing log_probs.
        for (int b = 0; b < batch_size; ++b) {
            if (targets[b] < 0 || targets[b] >= num_classes) {
                throw std::invalid_argument("cross_entropy_loss: target " + std::to_string(targets[b]) + " at index " + std::to_string(b) + " is outside [0, "
                                            + std::to_string(num_classes) + ")");
            }
        }

        for (int b = 0; b < batch_size; ++b) {
            float max_logit = -INFINITY;
            for (int c = 0; c < num_classes; ++c) {
                max_logit = std::max(max_logit, predictions[b * num_classes + c]);
            }

            // Compute the full softmax denominator before filling log_probs.
            float sum_exp = 0.0f;
            for (int c = 0; c < num_classes; ++c) {
                float logit = predictions[b * num_classes + c] - max_logit;
                sum_exp += expf(logit);
            }
            const float log_sum_exp = logf(sum_exp);
            for (int c = 0; c < num_classes; ++c) {
                float logit = predictions[b * num_classes + c] - max_logit;
                log_probs[b * num_classes + c] = logit - log_sum_exp;
            }

            int target_class = targets[b];
            float loss = -log_probs[b * num_classes + target_class];

            if (config.reduction_mean) {
                output[b] = loss / static_cast<float>(batch_size);
            } else {
                output[b] = loss;
            }

            total_loss += loss;
        }

        return config.reduction_mean ? total_loss / batch_size : total_loss;
    }

    // Device cross-entropy-with-logits backward:
    //   grad_logits[b*C+c] = (softmax_c(logits_b) - [c == targets[b]]) * scale
    // with scale = 1/B for reduction_mean, 1 otherwise. One thread per (b, c);
    // per-row max/sum is recomputed per class.
    template <typename T>
    __global__ void cross_entropy_logits_backward_kernel(const T* logits, const int* targets, T* grad_logits, int batch_size, int num_classes, T scale) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = batch_size * num_classes;
        if (idx >= total) {
            return;
        }

        const int b = idx / num_classes;
        const int c = idx % num_classes;

        T max_logit = -INFINITY;
        for (int j = 0; j < num_classes; ++j) {
            max_logit = max(max_logit, logits[b * num_classes + j]);
        }

        T sum_exp = static_cast<T>(0.0);
        for (int j = 0; j < num_classes; ++j) {
            sum_exp += exp(logits[b * num_classes + j] - max_logit);
        }

        const T softmax_c = exp(logits[idx] - max_logit) / sum_exp;
        const T onehot = (c == targets[b]) ? static_cast<T>(1.0) : static_cast<T>(0.0);
        grad_logits[idx] = (softmax_c - onehot) * scale;
    }

    void cross_entropy_logits_backward(
        const float* logits, const int* targets, float* grad_logits, int batch_size, int num_classes, const CrossEntropyConfig& config, cudaStream_t stream) {
        if (batch_size <= 0 || num_classes <= 0) {
            throw std::invalid_argument(
                "cross_entropy_logits_backward requires positive batch_size and "
                "num_classes");
        }
        // Reject batch_size * num_classes products that overflow int.
        const auto total_wide = static_cast<long long>(batch_size) * static_cast<long long>(num_classes);
        if (total_wide > static_cast<long long>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("cross_entropy_logits_backward: batch_size * num_classes = " + std::to_string(total_wide)
                                        + " does not fit the int element count the launch and the kernel use");
        }

        const float scale = config.reduction_mean ? 1.0f / static_cast<float>(batch_size) : 1.0f;
        const int block_size = 256;
        const int total = static_cast<int>(total_wide);
        const int grid_size = (total + block_size - 1) / block_size;
        cross_entropy_logits_backward_kernel<float><<<grid_size, block_size, 0, stream>>>(logits, targets, grad_logits, batch_size, num_classes, scale);
        // async launch errors surface on the next sync; check immediately so a
        // bad launch is reported here, not in a caller's later cudaStreamSync.
        CUDA_CHECK(cudaGetLastError());
    }

    namespace {

        constexpr int kCeLossBlock = 256;  // multiple of 32 (full reduction masks)
        constexpr unsigned kCeFull = 0xffffffffu;

        // Block-wide max reduction; `red` needs blockDim/32 floats and the result is
        // valid in all threads. The entry barrier prevents cross-call races on red.
        __device__ float ce_block_reduce_max(float v, float* red) {
            __syncthreads();
            for (int o = 16; o > 0; o >>= 1) {
                v = fmaxf(v, __shfl_down_sync(kCeFull, v, o));
            }
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) {
                red[wid] = v;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float acc = (threadIdx.x < kCeLossBlock / 32) ? red[threadIdx.x] : -INFINITY;
                for (int o = 16; o > 0; o >>= 1) {
                    acc = fmaxf(acc, __shfl_down_sync(kCeFull, acc, o));
                }
                if (lane == 0) {
                    red[0] = acc;
                }
            }
            __syncthreads();
            return red[0];
        }

        // Same lane-collapse for a sum. Identity value is 0.0f.
        __device__ float ce_block_reduce_sum(float v, float* red) {
            __syncthreads();
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_down_sync(kCeFull, v, o);
            }
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) {
                red[wid] = v;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float acc = (threadIdx.x < kCeLossBlock / 32) ? red[threadIdx.x] : 0.0f;
                for (int o = 16; o > 0; o >>= 1) {
                    acc += __shfl_down_sync(kCeFull, acc, o);
                }
                if (lane == 0) {
                    red[0] = acc;
                }
            }
            __syncthreads();
            return red[0];
        }

        // Mean/sum CE loss over a logits matrix: one block per row, block-reduced
        // max and exp-sum, then thread 0 atomicAdds -log_softmax(target) into out[0].
        __global__ void ce_loss_rows_kernel(const float* logits, const int* targets, float* out, int batch, int C, float loss_scale, int* bad_target) {
            extern __shared__ float red[];
            const int b = blockIdx.x;
            if (b >= batch) {
                return;
            }
            const float* row = logits + static_cast<size_t>(b) * C;

            // Record an out-of-range target for the host wrapper to throw; skip its
            // loss contribution so the scalar is not partially corrupt.
            if (threadIdx.x == 0) {
                const int t = targets[b];
                if (t < 0 || t >= C) {
                    atomicExch(bad_target, t == 0 ? -1 : t);
                }
            }
            __syncthreads();

            float mx = -INFINITY;
            for (int c = threadIdx.x; c < C; c += kCeLossBlock) {
                mx = fmaxf(mx, row[c]);
            }
            mx = ce_block_reduce_max(mx, red);

            float sum_exp = 0.0f;
            for (int c = threadIdx.x; c < C; c += kCeLossBlock) {
                sum_exp += __expf(row[c] - mx);
            }
            sum_exp = ce_block_reduce_sum(sum_exp, red);

            if (threadIdx.x == 0) {
                const int t = targets[b];
                if (t >= 0 && t < C) {
                    const float log_prob = row[t] - mx - logf(sum_exp);
                    atomicAdd(&out[0], -log_prob * loss_scale);
                }
            }
        }

        // Per-row argmax vs target; count of correct rows (caller divides by batch_size).
        __global__ void accuracy_rows_kernel(const float* logits, const int* targets, float* correct, int batch, int C, int* bad_target) {
            const int b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b >= batch) {
                return;
            }
            // Report out-of-range targets the same way as ce_loss_rows_kernel.
            if (targets[b] < 0 || targets[b] >= C) {
                atomicExch(bad_target, targets[b] == 0 ? -1 : targets[b]);
            }
            const float* row = logits + static_cast<size_t>(b) * C;
            int argmax = 0;
            for (int c = 1; c < C; ++c) {
                if (row[c] > row[argmax]) {
                    argmax = c;
                }
            }
            if (argmax == targets[b]) {
                atomicAdd(&correct[0], 1.0f);
            }
        }

    }  // namespace

    void cross_entropy_loss_device(
        const float* logits, const int* targets, float* loss_out, int batch_size, int num_classes, const CrossEntropyConfig& config, cudaStream_t stream) {
        // Device mean/sum CE loss: computes the scalar on-device so callers avoid
        // copying the full logits buffer back.
        if (batch_size <= 0 || num_classes <= 0) {
            throw std::invalid_argument(
                "cross_entropy_loss_device requires positive batch_size and "
                "num_classes");
        }
        const float loss_scale = config.reduction_mean ? 1.0f / static_cast<float>(batch_size) : 1.0f;
        const size_t shmem = (kCeLossBlock / 32) * sizeof(float);

        // Zero loss_out on the same stream before the kernel's atomicAdd.
        CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));

        // Device-side target validation flag: zero means all targets are in range;
        // otherwise it holds the offending class index (-1 for an offending 0).
        int* bad_target = nullptr;
        CUDA_CHECK(cudaMallocAsync(&bad_target, sizeof(int), stream));
        auto release_scratch = [&bad_target, stream]() noexcept {
            if (bad_target != nullptr) {
                (void)cudaFreeAsync(bad_target, stream);
                bad_target = nullptr;
            }
        };

        const cudaError_t scratch_err = cudaMemsetAsync(bad_target, 0, sizeof(int), stream);
        if (scratch_err != cudaSuccess) {
            release_scratch();
            CUDA_CHECK(scratch_err);
        }

        ce_loss_rows_kernel<<<batch_size, kCeLossBlock, shmem, stream>>>(logits, targets, loss_out, batch_size, num_classes, loss_scale, bad_target);
        // async launch errors surface on the next sync; check immediately so a
        // bad launch is reported here, not in a caller's later cudaStreamSync.
        const cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) {
            release_scratch();
            CUDA_CHECK(launch_err);
        }

        int offending = 0;
        const cudaError_t copy_err = cudaMemcpyAsync(&offending, bad_target, sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (copy_err != cudaSuccess) {
            release_scratch();
            CUDA_CHECK(copy_err);
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            release_scratch();
            CUDA_CHECK(sync_err);
        }
        CUDA_CHECK(cudaFreeAsync(bad_target, stream));

        bad_target = nullptr;
        if (offending != 0) {
            throw std::invalid_argument("cross_entropy_loss_device: a target is outside [0, " + std::to_string(num_classes)
                                        + "); the host cross_entropy_loss rejects the same inputs");
        }
    }

    void accuracy_device(const float* logits, const int* targets, float* correct_out, int batch_size, int num_classes, cudaStream_t stream) {
        if (batch_size <= 0 || num_classes <= 0) {
            throw std::invalid_argument("accuracy_device requires positive batch_size and num_classes");
        }
        // Zero the counter on the same stream before the kernel.
        CUDA_CHECK(cudaMemsetAsync(correct_out, 0, sizeof(float), stream));
        int* bad_target = nullptr;
        CUDA_CHECK(cudaMallocAsync(&bad_target, sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(bad_target, 0, sizeof(int), stream));
        const int block_size = 256;
        const int grid_size = (batch_size + block_size - 1) / block_size;
        accuracy_rows_kernel<<<grid_size, block_size, 0, stream>>>(logits, targets, correct_out, batch_size, num_classes, bad_target);
        CUDA_CHECK(cudaGetLastError());

        int offending = 0;
        CUDA_CHECK(cudaMemcpyAsync(&offending, bad_target, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFreeAsync(bad_target, stream));
        if (offending != 0) {
            throw std::invalid_argument("accuracy_device: a target is outside [0, " + std::to_string(num_classes) + ")");
        }
    }

    float focal_loss(const float* predictions, const int* targets, float* output, int batch_size, int num_classes, const FocalLossConfig& config, cudaStream_t stream) {
        // Validate geometry, pointers, and targets; an empty batch returns 0.
        if (batch_size < 0) {
            throw ::std::invalid_argument("focal_loss: batch_size must not be negative, got " + ::std::to_string(batch_size));
        }
        if (num_classes <= 0) {
            throw ::std::invalid_argument("focal_loss: num_classes must be positive, got " + ::std::to_string(num_classes));
        }
        if (batch_size == 0) {
            return 0.0f;
        }
        if (predictions == nullptr || targets == nullptr || output == nullptr) {
            throw ::std::invalid_argument("focal_loss: predictions, targets and output must all be non-null");
        }
        for (int b = 0; b < batch_size; ++b) {
            if (targets[b] < 0 || targets[b] >= num_classes) {
                throw ::std::invalid_argument("focal_loss: targets[" + std::to_string(b) + "] = " + std::to_string(targets[b]) + " is outside [0, " + std::to_string(num_classes)
                                              + ")");
            }
        }

        std::vector<float> probs(batch_size * num_classes);

        for (int b = 0; b < batch_size; ++b) {
            float max_logit = -INFINITY;
            for (int c = 0; c < num_classes; ++c) {
                max_logit = std::max(max_logit, predictions[b * num_classes + c]);
            }

            // Compute the full softmax denominator before filling probs.
            float sum_exp = 0.0f;
            for (int c = 0; c < num_classes; ++c) {
                sum_exp += expf(predictions[b * num_classes + c] - max_logit);
            }
            for (int c = 0; c < num_classes; ++c) {
                probs[b * num_classes + c] = expf(predictions[b * num_classes + c] - max_logit) / sum_exp;
            }
        }

        float total_loss = 0.0f;
        for (int b = 0; b < batch_size; ++b) {
            int target_class = targets[b];
            float p = probs[b * num_classes + target_class];
            p = std::max(std::min(p, 1.0f - config.epsilon), config.epsilon);

            float focal_weight = powf(1.0f - p, config.gamma);
            float loss = -config.alpha * focal_weight * logf(p);

            output[b] = loss;
            total_loss += loss;
        }

        return total_loss / batch_size;
    }

    float contrastive_loss(
        const float* embeddings1, const float* embeddings2, float* output, int batch_size, int embedding_dim, const ContrastiveLossConfig& config, cudaStream_t stream) {
        // temperature must be positive: zero yields inf, negative inverts pair weights.
        if (!(config.temperature > 0.0f)) {
            throw std::invalid_argument("contrastive_loss: config.temperature must be positive, got " + std::to_string(config.temperature));
        }
        // Reject negative batch; an empty batch returns 0.
        if (batch_size < 0) {
            throw std::invalid_argument("contrastive_loss: batch_size must not be negative, got " + std::to_string(batch_size));
        }
        if (batch_size == 0) {
            return 0.0f;
        }

        std::vector<float> similarities(static_cast<size_t>(batch_size));

        for (int b = 0; b < batch_size; ++b) {
            float dot = 0.0f;
            float norm1 = 0.0f;
            float norm2 = 0.0f;

            for (int i = 0; i < embedding_dim; ++i) {
                float a = embeddings1[b * embedding_dim + i];
                float b_emb = embeddings2[b * embedding_dim + i];
                dot += a * b_emb;
                norm1 += a * a;
                norm2 += b_emb * b_emb;
            }

            norm1 = sqrtf(norm1);
            norm2 = sqrtf(norm2);

            float cos_sim = (norm1 > 0.0f && norm2 > 0.0f) ? dot / (norm1 * norm2) : 0.0f;
            similarities[b] = cos_sim / config.temperature;
        }

        float sum_exp_pos = 0.0f;
        float sum_exp_neg = 0.0f;

        for (int b = 0; b < batch_size; ++b) {
            sum_exp_pos += expf(similarities[b]);

            float neg_sim = 0.0f;
            for (int j = 0; j < batch_size; ++j) {
                if (b != j) {
                    float dot = 0.0f;
                    float norm1 = 0.0f;
                    float norm2 = 0.0f;

                    for (int i = 0; i < embedding_dim; ++i) {
                        float a = embeddings1[b * embedding_dim + i];
                        float b_emb = embeddings1[j * embedding_dim + i];
                        dot += a * b_emb;
                        norm1 += a * a;
                        norm2 += b_emb * b_emb;
                    }

                    norm1 = sqrtf(norm1);
                    norm2 = sqrtf(norm2);

                    float cos_sim = (norm1 > 0.0f && norm2 > 0.0f) ? dot / (norm1 * norm2) : 0.0f;
                    neg_sim += expf(cos_sim / config.temperature);
                }
            }
            sum_exp_neg += neg_sim;
        }

        float loss = -logf(sum_exp_pos / (sum_exp_pos + sum_exp_neg));

        for (int b = 0; b < batch_size; ++b) {
            output[b] = loss;
        }

        return loss;
    }

    CrossEntropyLossFunction::CrossEntropyLossFunction(const CrossEntropyConfig& config)
        : config_(config) {}

    float CrossEntropyLossFunction::forward(const float* predictions, const void* targets, float* output, int batch_size, cudaStream_t stream) {
        return cross_entropy_loss(predictions, static_cast<const int*>(targets), output, batch_size, config_.num_classes, config_, stream);
    }

    FocalLossFunction::FocalLossFunction(const FocalLossConfig& config)
        : config_(config) {}

    float FocalLossFunction::forward(const float* predictions, const void* targets, float* output, int batch_size, cudaStream_t stream) {
        return focal_loss(predictions, static_cast<const int*>(targets), output, batch_size, config_.num_classes, config_, stream);
    }

    ContrastiveLossFunction::ContrastiveLossFunction(const ContrastiveLossConfig& config)
        : config_(config) {}

    float ContrastiveLossFunction::forward(const float* predictions, const void* targets, float* output, int batch_size, cudaStream_t stream) {
        return contrastive_loss(predictions, static_cast<const float*>(targets), output, batch_size, config_.embedding_dim, config_, stream);
    }

}  // namespace cuda::neural::loss
