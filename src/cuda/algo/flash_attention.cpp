#include "cuda/algo/flash_attention.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_bf16.h>

namespace cuda::algo {

    namespace {

        size_t checked_mul(size_t a, size_t b, const char* what) {
            if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
                throw std::invalid_argument(std::string("FlashAttention: ") + what + " overflows size_t");
            }
            return a * b;
        }

        size_t checked_product(std::initializer_list<size_t> factors, const char* what) {
            size_t result = 1;
            for (const size_t factor : factors) {
                result = checked_mul(result, factor, what);
            }
            return result;
        }

        void validate_geometry(const FlashAttentionConfig& config, const char* where) {
            if (config.batch_size <= 0 || config.num_heads <= 0 || config.seq_len <= 0 || config.head_dim <= 0) {
                throw std::invalid_argument(std::string(where) + ": batch_size, num_heads, seq_len and head_dim must all be positive");
            }
            if (config.num_kv_heads <= 0) {
                throw std::invalid_argument(std::string(where) + ": num_kv_heads must be positive, got " + std::to_string(config.num_kv_heads));
            }
            if (config.num_kv_heads > config.num_heads || config.num_heads % config.num_kv_heads != 0) {
                throw std::invalid_argument(std::string(where) + ": num_heads (" + std::to_string(config.num_heads) + ") must be a positive multiple of num_kv_heads ("
                                            + std::to_string(config.num_kv_heads) + ")");
            }
            if (!(config.dropout_rate >= 0.0f && config.dropout_rate <= 1.0f)) {
                throw std::invalid_argument(std::string(where) + ": dropout_rate must be in [0, 1], got " + std::to_string(config.dropout_rate));
            }
        }

        uint64_t initial_dropout_rng(const FlashAttentionConfig& config) {
            const uint64_t state = (config.dropout_seed != 0 ? config.dropout_seed : 1ULL) ^ config.dropout_offset;
            return state != 0 ? state : 1ULL;
        }

    }  // namespace

    std::unique_ptr<FlashAttention> create_flash_attention(const FlashAttentionConfig& config) {
        return std::make_unique<FlashAttention>(config);
    }

    FlashAttention::FlashAttention(const FlashAttentionConfig& config)
        : config_(config) {}

    FlashAttention::~FlashAttention() = default;

    size_t FlashAttention::get_workspace_size() const {
        // Per-(batch, head) SxS scores matrix in bytes; grows with batch/heads/seq.
        const size_t B = static_cast<size_t>(std::max(0, config_.batch_size));
        const size_t H = static_cast<size_t>(std::max(0, config_.num_heads));
        const size_t S = static_cast<size_t>(std::max(0, config_.seq_len));
        if (B == 0 || H == 0 || S == 0) {
            return 0;
        }
        return checked_mul(checked_product({B, H, S, S}, "workspace size"), sizeof(float), "workspace size");
    }

    void FlashAttention::ensure_workspace(size_t size) {
        // The reference implementation computes on the host; nothing is
        // preallocated on the device. Reported size is unchanged (API contract).
        (void)size;
    }

    void FlashAttention::set_dropout(float rate, uint64_t seed) {
        if (!(rate >= 0.0f && rate <= 1.0f)) {
            throw std::invalid_argument("FlashAttention::set_dropout: rate must be in [0, 1], got " + std::to_string(rate));
        }
        config_.dropout_rate = rate;
        config_.dropout_seed = seed;
    }

    namespace {

        // xorshift64 PRNG: deterministic so forward() calls with an identical config
        // (same dropout seed) produce byte-identical results across calls.
        inline uint64_t xorshift64(uint64_t& state) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            return state;
        }

        struct AttentionGeometry {
            int batch;
            int heads;
            int kv_heads;
            int seq;
            int dim;
            float scale;
            float drop;
            bool causal;
            uint64_t seed;
        };

        // Computes scores/probs for one (batch, head) into the provided S*S buffers.
        // `scores` holds raw logits (masked entries = -inf), `probs` the (possibly
        // dropout-masked) attention weights. Returns the last-row logsumexp.
        float attention_row_probs(const AttentionGeometry& g, const float* q, const float* k, const float* v, float* scores, float* probs, uint64_t& rng) {
            const int S = g.seq;
            const int D = g.dim;
            const int H = g.heads;
            const int KH = g.kv_heads;

            float lse = -std::numeric_limits<float>::infinity();

            for (int i = 0; i < S; ++i) {
                float row_max = -std::numeric_limits<float>::infinity();

                for (int j = 0; j < S; ++j) {
                    const size_t idx = static_cast<size_t>(i) * S + j;
                    if (g.causal && j > i) {
                        scores[idx] = -std::numeric_limits<float>::infinity();
                        probs[idx] = 0.0f;
                        continue;
                    }
                    float dot = 0.0f;
                    // Layout [S][H][D] for q; [S][KH][D] for k/v (kv_heads shared via
                    // per-head offset chosen by the caller).
                    const float* qi = q + (static_cast<size_t>(i) * H + 0) * D;
                    const float* kj = k + static_cast<size_t>(j) * KH * D;
                    for (int d = 0; d < D; ++d) {
                        dot += qi[d] * kj[d];
                    }
                    const float s = dot * g.scale;
                    scores[idx] = s;
                    probs[idx] = 0.0f;
                    if (s > row_max) {
                        row_max = s;
                    }
                }

                double sum_exp = 0.0;
                for (int j = 0; j < S; ++j) {
                    const size_t idx = static_cast<size_t>(i) * S + j;
                    if (scores[idx] == -std::numeric_limits<float>::infinity()) {
                        continue;
                    }
                    const float e = std::exp(scores[idx] - row_max);
                    probs[idx] = e;
                    sum_exp += e;
                }

                for (int j = 0; j < S; ++j) {
                    const size_t idx = static_cast<size_t>(i) * S + j;
                    if (scores[idx] == -std::numeric_limits<float>::infinity()) {
                        continue;
                    }
                    probs[idx] = static_cast<float>(probs[idx] / sum_exp);
                }

                if (i == S - 1) {
                    lse = static_cast<float>(row_max + std::log(sum_exp));
                }
            }

            // Deterministic dropout; the caller advances rng across heads/batches so the
            // mask is reproducible but not identical for every head.
            if (g.drop > 0.0f) {
                const float keep = (g.drop >= 1.0f) ? 0.0f : 1.0f / (1.0f - g.drop);
                const size_t nprobs = static_cast<size_t>(S) * S;
                for (size_t p = 0; p < nprobs; ++p) {
                    if ((xorshift64(rng) % 10000u) / 10000.0 < g.drop) {
                        probs[p] = 0.0f;
                    } else if (probs[p] > 0.0f) {
                        probs[p] *= keep;
                    }
                }
            }

            return lse;
        }

    }  // namespace

    void FlashAttention::forward(memory::Buffer<float>& output,
                                 memory::Buffer<float>& softmax_lse,
                                 const memory::Buffer<float>& query,
                                 const memory::Buffer<float>& key,
                                 const memory::Buffer<float>& value,
                                 const stream::Stream& stream) {
        (void)stream;

        const int B = config_.batch_size;
        const int H = config_.num_heads;
        const int S = config_.seq_len;
        const int D = config_.head_dim;
        validate_geometry(config_, "FlashAttention::forward");

        const int KH = config_.num_kv_heads;
        const size_t qe = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(H), static_cast<size_t>(D)}, "query element count");
        const size_t kve = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(KH), static_cast<size_t>(D)}, "key/value element count");

        // Buffers must cover the configured geometry; throw naming the buffer, the
        // requirement and what was supplied rather than leaving output untouched.
        const auto require = [](const char* what, size_t supplied, size_t needed) {
            if (supplied < needed) {
                throw std::invalid_argument(std::string("FlashAttention::forward: ") + what + " has " + std::to_string(supplied) + " elements but the configured geometry needs "
                                            + std::to_string(needed));
            }
        };
        require("query", query.size(), qe);
        require("key", key.size(), kve);
        require("value", value.size(), kve);
        require("output", output.size(), qe);
        require("softmax_lse", softmax_lse.size(), static_cast<size_t>(B) * H);

        AttentionGeometry g {.batch = B,
                             .heads = H,
                             .kv_heads = KH,
                             .seq = S,
                             .dim = D,
                             .scale = 1.0f / std::sqrt(static_cast<float>(D)),
                             .drop = config_.dropout_rate,
                             .causal = config_.causal,
                             .seed = config_.dropout_seed};

        std::vector<float> h_q(qe), h_k(kve), h_v(kve), h_o(qe), h_lse(static_cast<size_t>(B) * H);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        query.copy_to(h_q.data(), qe);
        key.copy_to(h_k.data(), kve);
        value.copy_to(h_v.data(), kve);

        std::vector<float> scores(static_cast<size_t>(S) * S);
        std::vector<float> probs(static_cast<size_t>(S) * S);
        uint64_t rng = initial_dropout_rng(config_);

        for (int b = 0; b < B; ++b) {
            const float* qb = h_q.data() + static_cast<size_t>(b) * S * H * D;
            const float* kb = h_k.data() + static_cast<size_t>(b) * S * KH * D;
            const float* vb = h_v.data() + static_cast<size_t>(b) * S * KH * D;

            for (int h = 0; h < H; ++h) {
                const int kv_h = static_cast<int>((static_cast<int64_t>(h) * KH) / H);
                const float* q = qb + h * D;
                const float* k = kb + kv_h * D;
                const float* v = vb + kv_h * D;
                float* o = h_o.data() + (static_cast<size_t>(b) * S * H + h) * D;

                const float lse = attention_row_probs(g, q, k, v, scores.data(), probs.data(), rng);
                h_lse[static_cast<size_t>(b) * H + h] = lse;

                // O = P V
                for (int i = 0; i < S; ++i) {
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int j = 0; j < S; ++j) {
                            acc += probs[static_cast<size_t>(i) * S + j] * v[static_cast<size_t>(j) * KH * D + d];
                        }
                        o[static_cast<size_t>(i) * H * D + d] = acc;
                    }
                }
            }
        }

        output.copy_from(h_o.data(), qe);
        softmax_lse.copy_from(h_lse.data(), h_lse.size());
    }

    void FlashAttention::forward_bf16(memory::Buffer<void>& output,
                                      memory::Buffer<float>& softmax_lse,
                                      const memory::Buffer<void>& query,
                                      const memory::Buffer<void>& key,
                                      const memory::Buffer<void>& value,
                                      const stream::Stream& stream) {
        // Upcast bf16 inputs, run the float path, downcast the result.
        const int B = config_.batch_size;
        const int H = config_.num_heads;
        const int S = config_.seq_len;
        const int D = config_.head_dim;
        validate_geometry(config_, "FlashAttention::forward_bf16");
        const int KH = config_.num_kv_heads;
        const size_t qe = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(H), static_cast<size_t>(D)}, "query element count");
        const size_t kve = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(KH), static_cast<size_t>(D)}, "key/value element count");
        // Throw rather than silently skipping; callers cannot tell a skip from a result.
        {
            const auto require = [](const char* what, size_t supplied, size_t needed) {
                if (supplied < needed) {
                    throw std::invalid_argument(std::string("FlashAttention::forward_bf16: ") + what + " has " + std::to_string(supplied)
                                                + " bytes but the configured geometry needs " + std::to_string(needed));
                }
            };
            require("query", query.size(), qe * sizeof(__nv_bfloat16));
            require("key", key.size(), kve * sizeof(__nv_bfloat16));
            require("value", value.size(), kve * sizeof(__nv_bfloat16));
            require("output", output.size(), qe * sizeof(__nv_bfloat16));
            require("softmax_lse", softmax_lse.size(), static_cast<size_t>(B) * H);
        }

        // Buffer<void> copy_to/copy_from take BYTES; Buffer<T> takes element counts.
        std::vector<__nv_bfloat16> h_qb(qe), h_kb(kve), h_vb(kve), h_ob(qe);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        query.copy_to(h_qb.data(), qe * sizeof(__nv_bfloat16));
        key.copy_to(h_kb.data(), kve * sizeof(__nv_bfloat16));
        value.copy_to(h_vb.data(), kve * sizeof(__nv_bfloat16));

        std::vector<float> h_q(qe), h_k(kve), h_v(kve), h_o(qe);
        for (size_t i = 0; i < qe; ++i) {
            h_q[i] = __bfloat162float(h_qb[i]);
        }
        for (size_t i = 0; i < kve; ++i) {
            h_k[i] = __bfloat162float(h_kb[i]);
            h_v[i] = __bfloat162float(h_vb[i]);
        }

        memory::Buffer<float> q_f(qe), k_f(kve), v_f(kve), o_f(qe);
        memory::Buffer<float> lse_f(static_cast<size_t>(B) * H);
        q_f.copy_from(h_q.data(), qe);
        k_f.copy_from(h_k.data(), kve);
        v_f.copy_from(h_v.data(), kve);
        forward(o_f, lse_f, q_f, k_f, v_f, stream);

        o_f.copy_to(h_o.data(), qe);
        for (size_t i = 0; i < qe; ++i) {
            h_ob[i] = __float2bfloat16(h_o[i]);
        }
        // output is Buffer<void>, so the copy length is in bytes.
        output.copy_from(h_ob.data(), qe * sizeof(__nv_bfloat16));
        // Buffer<float> copy takes an element count.
        lse_f.copy_to(softmax_lse.data(), lse_f.size());
    }

    void FlashAttention::backward(memory::Buffer<float>& dq,
                                  memory::Buffer<float>& dk,
                                  memory::Buffer<float>& dv,
                                  const memory::Buffer<float>& output,
                                  const memory::Buffer<float>& dout,
                                  const memory::Buffer<float>& query,
                                  const memory::Buffer<float>& key,
                                  const memory::Buffer<float>& value,
                                  const memory::Buffer<float>& softmax_lse,
                                  const stream::Stream& stream) {
        (void)output;
        (void)softmax_lse;
        (void)stream;

        const int B = config_.batch_size;
        const int H = config_.num_heads;
        const int S = config_.seq_len;
        const int D = config_.head_dim;
        validate_geometry(config_, "FlashAttention::backward");
        const int KH = config_.num_kv_heads;
        const size_t qe = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(H), static_cast<size_t>(D)}, "query element count");
        const size_t kve = checked_product({static_cast<size_t>(B), static_cast<size_t>(S), static_cast<size_t>(KH), static_cast<size_t>(D)}, "key/value element count");
        // Gradient buffers must cover the configured geometry; throw rather than
        // leaving them unchanged.
        {
            const auto require = [](const char* what, size_t supplied, size_t needed) {
                if (supplied < needed) {
                    throw std::invalid_argument(std::string("FlashAttention::backward: ") + what + " has " + std::to_string(supplied)
                                                + " elements but the configured geometry needs " + std::to_string(needed));
                }
            };
            require("query", query.size(), qe);
            require("key", key.size(), kve);
            require("value", value.size(), kve);
            require("output", output.size(), qe);
            require("dout", dout.size(), qe);
            require("softmax_lse", softmax_lse.size(), static_cast<size_t>(B) * H);
            require("dq", dq.size(), qe);
            require("dk", dk.size(), kve);
            require("dv", dv.size(), kve);
        }

        AttentionGeometry g {.batch = B,
                             .heads = H,
                             .kv_heads = KH,
                             .seq = S,
                             .dim = D,
                             .scale = 1.0f / std::sqrt(static_cast<float>(D)),
                             .drop = config_.dropout_rate,
                             .causal = config_.causal,
                             .seed = config_.dropout_seed};

        std::vector<float> h_q(qe), h_k(kve), h_v(kve), h_do(qe);
        std::vector<float> h_dq(qe, 0.0f), h_dk(kve, 0.0f), h_dv(kve, 0.0f);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        query.copy_to(h_q.data(), qe);
        key.copy_to(h_k.data(), kve);
        value.copy_to(h_v.data(), kve);
        dout.copy_to(h_do.data(), qe);

        std::vector<float> scores(static_cast<size_t>(S) * S);
        std::vector<float> probs(static_cast<size_t>(S) * S);
        std::vector<float> dP(static_cast<size_t>(S) * S, 0.0f);
        uint64_t rng = initial_dropout_rng(config_);

        for (int b = 0; b < B; ++b) {
            const float* qb = h_q.data() + static_cast<size_t>(b) * S * H * D;
            const float* kb = h_k.data() + static_cast<size_t>(b) * S * KH * D;
            const float* vb = h_v.data() + static_cast<size_t>(b) * S * KH * D;
            const float* dob = h_do.data() + static_cast<size_t>(b) * S * H * D;

            for (int h = 0; h < H; ++h) {
                const int kv_h = static_cast<int>((static_cast<int64_t>(h) * KH) / H);
                const float* q = qb + h * D;
                const float* k = kb + kv_h * D;
                const float* v = vb + kv_h * D;
                const float* doh = dob + static_cast<size_t>(h) * D;
                float* dqh = h_dq.data() + (static_cast<size_t>(b) * S * H + h) * D;
                const size_t kv_base = static_cast<size_t>(b) * S * KH * D + static_cast<size_t>(kv_h) * D;
                float* dkh = h_dk.data() + kv_base;
                float* dvh = h_dv.data() + kv_base;

                attention_row_probs(g, q, k, v, scores.data(), probs.data(), rng);

                // dP[i,j] = sum_d dout[i,d] * v[j,d]
                for (int i = 0; i < S; ++i) {
                    for (int j = 0; j < S; ++j) {
                        if (probs[static_cast<size_t>(i) * S + j] == 0.0f) {
                            continue;
                        }
                        float acc = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            acc += doh[static_cast<size_t>(i) * H * D + d] * v[static_cast<size_t>(j) * KH * D + d];
                        }
                        dP[static_cast<size_t>(i) * S + j] = acc;
                    }
                }

                // dA[i,j] = P[i,j] * (dP[i,j] - sum_k P[i,k]*dP[i,k])
                std::vector<float> dA(static_cast<size_t>(S) * S, 0.0f);
                for (int i = 0; i < S; ++i) {
                    float dot_P_dP = 0.0f;
                    for (int j = 0; j < S; ++j) {
                        dot_P_dP += probs[static_cast<size_t>(i) * S + j] * dP[static_cast<size_t>(i) * S + j];
                    }
                    for (int j = 0; j < S; ++j) {
                        const size_t ij = static_cast<size_t>(i) * S + j;
                        if (probs[ij] == 0.0f) {
                            continue;
                        }
                        dA[ij] = probs[ij] * (dP[ij] - dot_P_dP);
                    }
                }

                // dV[j,d] = sum_i P[i,j]*dout[i,d]
                for (int j = 0; j < S; ++j) {
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int i = 0; i < S; ++i) {
                            acc += probs[static_cast<size_t>(i) * S + j] * doh[static_cast<size_t>(i) * H * D + d];
                        }
                        dvh[static_cast<size_t>(j) * KH * D + d] += acc;
                    }
                }

                // dQ and dK from dA (scores = q.k^T * scale)
                for (int i = 0; i < S; ++i) {
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int j = 0; j < S; ++j) {
                            acc += dA[static_cast<size_t>(i) * S + j] * k[static_cast<size_t>(j) * KH * D + d];
                        }
                        dqh[static_cast<size_t>(i) * H * D + d] = acc * g.scale;
                    }
                }
                for (int j = 0; j < S; ++j) {
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int i = 0; i < S; ++i) {
                            acc += dA[static_cast<size_t>(i) * S + j] * q[static_cast<size_t>(i) * H * D + d];
                        }
                        dkh[static_cast<size_t>(j) * KH * D + d] += acc * g.scale;
                    }
                }
            }
        }

        dq.copy_from(h_dq.data(), qe);
        dk.copy_from(h_dk.data(), kve);
        dv.copy_from(h_dv.data(), kve);
    }

}  // namespace cuda::algo
