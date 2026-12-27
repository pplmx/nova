/**
 * @file tensor_parallel_attention.cpp
 * @brief Tensor-parallel Multi-Head Attention block
 *
 * Q/K/V are column-parallel (each rank owns complete local heads), output is
 * row-parallel with one AllReduce. SDPA runs in attention_kernels.cu; the
 * tensor-parallel layers also cover tp == 1.
 */

#include "cuda/neural/tensor_parallel_attention.h"

#include "cuda/device/error.h"
#include "cuda/memory/stream_buffer.h"
#include "cuda/neural/activations.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::neural {

    namespace {

        [[noreturn]] void throw_no_weight(const char* what) {
            throw std::runtime_error(
        std::string(what) +
        " called before set_weight: the block owns no weight shard yet "
        "(upload one via set_weight).");
        }

        /// Row count batch * seq, rejecting non-positive or int-overflowing shapes.
        int checked_row_count(const char* entry_point, int batch, int seq) {
            if (batch <= 0 || seq <= 0) {
                throw std::invalid_argument(std::string(entry_point) + " requires batch > 0 and seq > 0, got batch=" + std::to_string(batch) + " seq=" + std::to_string(seq));
            }
            const auto product = static_cast<long long>(batch) * static_cast<long long>(seq);
            if (product > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument(std::string(entry_point) + " is too large: batch * seq = " + std::to_string(batch) + " * " + std::to_string(seq)
                                            + " does not fit the int row count the buffers are sized with");
            }
            return static_cast<int>(product);
        }

        /// Element count rows * cols, rejecting products that overflow int.
        int checked_element_count(const char* entry_point, int rows, int cols) {
            const auto product = static_cast<long long>(rows) * static_cast<long long>(cols);
            if (product > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument(std::string(entry_point) + " is too large: rows * cols = " + std::to_string(rows) + " * " + std::to_string(cols)
                                            + " does not fit the int element count the kernels are sized with");
            }
            return static_cast<int>(product);
        }

        /// Projection width heads * head_dim, validated before member sublayers use it.
        int checked_attention_qkv_width(int num_heads, int head_dim, int hidden_dim) {
            if (num_heads <= 0 || head_dim <= 0 || hidden_dim <= 0) {
                throw std::invalid_argument("TensorParallelMultiHeadAttention requires positive dims, got num_heads=" + std::to_string(num_heads)
                                            + " head_dim=" + std::to_string(head_dim) + " hidden_dim=" + std::to_string(hidden_dim));
            }
            const auto product = static_cast<long long>(num_heads) * static_cast<long long>(head_dim);
            if (product > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("TensorParallelMultiHeadAttention: num_heads * head_dim = " + std::to_string(num_heads) + " * " + std::to_string(head_dim)
                                            + " does not fit the int projection width");
            }
            return static_cast<int>(product);
        }
    }  // namespace

    void sdpa_forward(const float* q, const float* k, const float* v, float* out, int m, int local_heads, int head_dim, cudaStream_t stream) {
        detail::sdpa_forward_device(q, k, v, out, m, local_heads, head_dim, stream);
    }

    void sdpa_backward(const float* q,
                       const float* k,
                       const float* v,
                       const float* out,
                       const float* dout,
                       float* dq,
                       float* dk,
                       float* dv,
                       int m,
                       int local_heads,
                       int head_dim,
                       cudaStream_t stream) {
        (void)out;
        detail::sdpa_backward_device(q, k, v, dout, dq, dk, dv, m, local_heads, head_dim, stream);
    }

    // ============================================================================
    // TensorParallelMultiHeadAttention
    // ============================================================================

    TensorParallelMultiHeadAttention::TensorParallelMultiHeadAttention(::cuda::nccl::NcclContext& ctx, int num_heads, int head_dim, int hidden_dim)
        : num_heads_(num_heads),
          head_dim_(head_dim),
          hidden_dim_(hidden_dim),
          q_proj_(std::make_unique<ColumnParallelLayer>(ctx, hidden_dim, checked_attention_qkv_width(num_heads, head_dim, hidden_dim))),
          k_proj_(std::make_unique<ColumnParallelLayer>(ctx, hidden_dim, checked_attention_qkv_width(num_heads, head_dim, hidden_dim))),
          v_proj_(std::make_unique<ColumnParallelLayer>(ctx, hidden_dim, checked_attention_qkv_width(num_heads, head_dim, hidden_dim))),
          out_proj_(std::make_unique<RowParallelLayer>(ctx, checked_attention_qkv_width(num_heads, head_dim, hidden_dim), hidden_dim)) {
        // The layer ctors bound num_heads * head_dim, but num_heads itself must
        // also divide by tp or local_heads truncates to 0 (e.g. 4 heads,
        // head_dim 2, tp 8).
        if (num_heads_ % tp_degree() != 0) {
            throw std::invalid_argument(
                "TensorParallelMultiHeadAttention: num_heads must divide evenly by "
                "the TP degree");
        }
    }

    TensorParallelMultiHeadAttention::~TensorParallelMultiHeadAttention() = default;

    void TensorParallelMultiHeadAttention::ensure_scratch(int m) {
        const int tp = tp_degree();
        if (num_heads_ % tp != 0) {
            throw std::runtime_error("TensorParallelMultiHeadAttention: the active TP degree " + std::to_string(tp) + " no longer divides num_heads " + std::to_string(num_heads_));
        }
        const size_t need = static_cast<size_t>(m) * static_cast<size_t>(num_heads_ / tp) * static_cast<size_t>(head_dim_);
        const bool has_capacity = q_buf_ != nullptr && k_buf_ != nullptr && v_buf_ != nullptr && qkv_out_ != nullptr && q_buf_->size() >= need && k_buf_->size() >= need
                                  && v_buf_->size() >= need && qkv_out_->size() >= need && static_cast<size_t>(scratch_m_) >= static_cast<size_t>(m);
        if (has_capacity) {
            return;
        }
        q_buf_ = std::make_unique<cuda::memory::Buffer<float>>(need);
        k_buf_ = std::make_unique<cuda::memory::Buffer<float>>(need);
        v_buf_ = std::make_unique<cuda::memory::Buffer<float>>(need);
        qkv_out_ = std::make_unique<cuda::memory::Buffer<float>>(need);
        scratch_m_ = m;
    }

    void TensorParallelMultiHeadAttention::set_weight(const float* wq, const float* wk, const float* wv, const float* wo) {
        q_proj_->set_weight(wq);
        k_proj_->set_weight(wk);
        v_proj_->set_weight(wv);
        out_proj_->set_weight(wo);
    }

    void TensorParallelMultiHeadAttention::set_weight_shards(const float* wq, const float* wk, const float* wv, const float* wo) {
        q_proj_->set_weight_shard(wq);
        k_proj_->set_weight_shard(wk);
        v_proj_->set_weight_shard(wv);
        out_proj_->set_weight_shard(wo);
    }

    void TensorParallelMultiHeadAttention::forward(const float* input, float* output, int batch, int seq) {
        const int m = checked_row_count("TensorParallelMultiHeadAttention::forward", batch, seq);
        (void)checked_element_count("TensorParallelMultiHeadAttention::forward", m, hidden_dim_);
        forward_m_ = 0;
        ensure_scratch(m);
        q_proj_->forward(input, q_buf_->data(), batch, seq);
        k_proj_->forward(input, k_buf_->data(), batch, seq);
        v_proj_->forward(input, v_buf_->data(), batch, seq);
        const int local_heads = num_heads_ / tp_degree();
        sdpa_forward(q_buf_->data(), k_buf_->data(), v_buf_->data(), qkv_out_->data(), m, local_heads, head_dim_, nullptr);
        out_proj_->forward(qkv_out_->data(), output, batch, seq);
        forward_m_ = m;
    }

    void TensorParallelMultiHeadAttention::backward(
        const float* input, const float* grad_output, float* grad_input, float* grad_wq, float* grad_wk, float* grad_wv, float* grad_wo, int batch, int seq) {
        const int m = checked_row_count("TensorParallelMultiHeadAttention::backward", batch, seq);
        const int hidden_elements = checked_element_count("TensorParallelMultiHeadAttention::backward", m, hidden_dim_);
        if (!q_buf_ || !k_buf_ || !v_buf_ || !qkv_out_) {
            throw std::runtime_error(
                "TensorParallelMultiHeadAttention::backward called before forward: the forward "
                "activations are required to compute the gradients");
        }
        if (m != forward_m_) {
            throw std::invalid_argument("TensorParallelMultiHeadAttention::backward: batch * seq = " + std::to_string(m) + " does not match the saved forward row count "
                                        + std::to_string(forward_m_));
        }
        const int local_heads = num_heads_ / tp_degree();
        const size_t head_block = static_cast<size_t>(m) * local_heads * head_dim_;

        // All backward kernels below execute on the legacy default stream (projection layers
        // synchronize their own blocking stream), so stream-ordered scratch frees stay ordered
        // with the final elementwise_add without forcing a host synchronization.
        cuda::memory::StreamBuffer<float> d_q(head_block, nullptr), d_k(head_block, nullptr), d_v(head_block, nullptr), d_qkv(head_block, nullptr);

        // Output row-layer backward: local head-grads (sharded), grad-wo slice.
        out_proj_->backward(qkv_out_->data(), grad_output, d_qkv.data(), grad_wo, batch, seq);
        // SDPA backward -> dQ/dK/dV (analytic scaled-dot-product chain).
        sdpa_backward(q_buf_->data(), k_buf_->data(), v_buf_->data(), qkv_out_->data(), d_qkv.data(), d_q.data(), d_k.data(), d_v.data(), m, local_heads, head_dim_, nullptr);
        // QKV column-layer backward: each writes its rank column-slice grad-weight
        // and AllReduces the full replicated grad-input; a temporary full-width
        // buffer holds each layer's [m x hidden] result, then they are summed.
        const size_t gi_elems = static_cast<size_t>(hidden_elements);
        cuda::memory::StreamBuffer<float> gi_q(gi_elems, nullptr), gi_k(gi_elems, nullptr), gi_v(gi_elems, nullptr);
        q_proj_->backward(input, d_q.data(), gi_q.data(), grad_wq, batch, seq);
        k_proj_->backward(input, d_k.data(), gi_k.data(), grad_wk, batch, seq);
        v_proj_->backward(input, d_v.data(), gi_v.data(), grad_wv, batch, seq);
        cuda::neural::elementwise_add(gi_q.data(), gi_k.data(), grad_input, hidden_elements);
        cuda::neural::elementwise_add(grad_input, gi_v.data(), grad_input, hidden_elements);
    }

    void TensorParallelMultiHeadAttention::step(optimizers::AdamWOptimizer& opt_q,
                                                optimizers::AdamWOptimizer& opt_k,
                                                optimizers::AdamWOptimizer& opt_v,
                                                optimizers::AdamWOptimizer& opt_o,
                                                const float* grad_wq,
                                                const float* grad_wk,
                                                const float* grad_wv,
                                                const float* grad_wo,
                                                int step_no,
                                                cudaStream_t stream) {
        // One AdamW per weight tensor.
        q_proj_->step(opt_q, grad_wq, step_no, stream);
        k_proj_->step(opt_k, grad_wk, step_no, stream);
        v_proj_->step(opt_v, grad_wv, step_no, stream);
        out_proj_->step(opt_o, grad_wo, step_no, stream);
    }

    void TensorParallelMultiHeadAttention::copy_weights(float* wq, float* wk, float* wv, float* wo) const {
        q_proj_->copy_weight_shard(wq);
        k_proj_->copy_weight_shard(wk);
        v_proj_->copy_weight_shard(wv);
        out_proj_->copy_weight_shard(wo);
    }

    int TensorParallelMultiHeadAttention::num_heads() const {
        return num_heads_;
    }

    int TensorParallelMultiHeadAttention::head_dim() const {
        return head_dim_;
    }

    int TensorParallelMultiHeadAttention::hidden_dim() const {
        return hidden_dim_;
    }

    int TensorParallelMultiHeadAttention::tp_degree() const {
        return std::max(1, q_proj_ ? q_proj_->tp_degree() : 1);
    }

}  // namespace cuda::neural
