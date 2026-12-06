#include "cuda/neural/tensor_parallel_block.h"

#include "cuda/neural/activations.h"

#include <limits>
#include <stdexcept>

namespace cuda::neural {

    // ============================================================================
    // v2.28 pre-LN residual transformer block. Composition of
    // the verified pieces — LayerNorm (v2.28), TensorParallelMultiHeadAttention
    // (v2.26) and TensorParallelMLP (v2.21) — with residual adds (elementwise_add):
    //
    //     forward: h1 = LN1(x); a = MHA(h1); h2 = x + a; h3 = LN2(h2);
    //              out = h2 + MLP(h3)
    //     backward: out = h2 + m_out -> dH2_res = dout; MLP gives dL/dLN2-out;
    //               dL/dh2 = dout + LN2-path; attention consumes dL/da = dL/dh2;
    //               dL/dx = dL/dh2 (residual) + LN1-path.
    //
    // All activations are replicated [m x hidden]; the only communicator in the
    // block is the MHA output projection's AllReduce (v2.26). One AdamW per weight
    // tensor (11 per block), stepped by the caller.
    // ============================================================================

    TransformerBlock::TransformerBlock(::cuda::nccl::NcclContext& ctx, int hidden, int heads, int head_dim, int intermediate_size, float ln_eps)
        : hidden_(hidden),
          heads_(heads),
          head_dim_(head_dim),
          intermediate_(intermediate_size) {
        if (hidden_ <= 0 || heads_ <= 0 || head_dim_ <= 0 || intermediate_ <= 0) {
            throw std::invalid_argument("TransformerBlock: dims must be positive");
        }
        ln1_ = std::make_unique<LayerNorm>(hidden_, ln_eps);
        attn_ = std::make_unique<TensorParallelMultiHeadAttention>(ctx, heads_, head_dim_, hidden_);
        ln2_ = std::make_unique<LayerNorm>(hidden_, ln_eps);
        mlp_ = std::make_unique<TensorParallelMLP>(ctx, hidden_, intermediate_);
    }

    TransformerBlock::~TransformerBlock() = default;

    void TransformerBlock::ensure_scratch(int m) {
        if (scratch_m_ >= m) {
            return;
        }
        const size_t n = static_cast<size_t>(m) * hidden_;
        h1_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        a_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        h2_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        h3_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        m_out_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        d_mlp_gi_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        d_r1ln_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        d_h2_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        d_attn_gi_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        d_xln_ = std::make_unique<cuda::memory::Buffer<float>>(n);
        scratch_m_ = m;
    }

    void TransformerBlock::set_weight(const float* ln1_gamma,
                                      const float* ln1_beta,
                                      const float* wq,
                                      const float* wk,
                                      const float* wv,
                                      const float* wo,
                                      const float* ln2_gamma,
                                      const float* ln2_beta,
                                      const float* wg,
                                      const float* wu,
                                      const float* wd) {
        ln1_->set_weight(ln1_gamma, ln1_beta);
        attn_->set_weight(wq, wk, wv, wo);
        ln2_->set_weight(ln2_gamma, ln2_beta);
        mlp_->set_weight(wg, wu, wd);
    }

    void TransformerBlock::set_weight_shards(const float* ln1_gamma,
                                             const float* ln1_beta,
                                             const float* wq,
                                             const float* wk,
                                             const float* wv,
                                             const float* wo,
                                             const float* ln2_gamma,
                                             const float* ln2_beta,
                                             const float* wg,
                                             const float* wu,
                                             const float* wd) {
        ln1_->set_weight(ln1_gamma, ln1_beta);
        attn_->set_weight_shards(wq, wk, wv, wo);
        ln2_->set_weight(ln2_gamma, ln2_beta);
        mlp_->set_weight_shards(wg, wu, wd);
    }

    namespace {

        /// Row count for a [batch x seq] activation, refusing anything that does not fit an int.
        ///
        /// forward() and backward() both open with `const int m = batch * seq;` and then use m as the
        /// row count for every buffer. Nothing rejected a negative argument or a wrapping product: with
        /// batch = seq = 65536 the product is 0, and 46341 * 46341 wraps to a negative. A negative m
        /// then passes ensure_scratch()'s `scratch_m_ >= m` early return, so no scratch is allocated at
        /// all and the kernels below are handed that negative number. Measured before this guard: the
        /// call dumped core instead of reporting the shape.
        int checked_row_count(int batch, int seq) {
            if (batch <= 0 || seq <= 0) {
                throw ::std::invalid_argument("TransformerBlock: batch and seq must be positive, got batch=" + ::std::to_string(batch) + " seq=" + ::std::to_string(seq));
            }
            const auto product = static_cast<long long>(batch) * static_cast<long long>(seq);
            if (product > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw ::std::invalid_argument("TransformerBlock: batch * seq = " + std::to_string(batch) + " * " + std::to_string(seq)
                                              + " does not fit the int row count the scratch buffers are sized with");
            }
            return static_cast<int>(product);
        }

        /// Element count for a [m x hidden] activation, refusing anything that does not fit an int.
        ///
        /// checked_row_count() above bounds `batch * seq`, but both callers then compute
        ///
        ///     const int total = m * hidden_;
        ///
        /// and pass it to elementwise_add() as the element count. That second product was unguarded,
        /// and it wraps for ordinary shapes: m = 1000000 with hidden = 4096 is 4.1e9, which comes back
        /// as -198967296. elementwise_add() sizes its grid from it and only skips a ZERO grid, so a
        /// negative one reaches the launch and the whole add is skipped while the call reports
        /// success -- the block then returns `output` untouched.
        ///
        /// The scratch buffers are sized in size_t by ensure_scratch(), so they are not the problem
        /// here; this bounds the count the kernels are actually handed.
        int checked_element_count(int m, int hidden) {
            const auto product = static_cast<long long>(m) * static_cast<long long>(hidden);
            if (product > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw ::std::invalid_argument("TransformerBlock: rows * hidden = " + std::to_string(m) + " * " + std::to_string(hidden)
                                              + " does not fit the int element count the kernels are sized with");
            }
            return static_cast<int>(product);
        }

    }  // namespace

    void TransformerBlock::forward(const float* input, float* output, int batch, int seq) {
        // All activations are [batch*seq x hidden]; LayerNorm normalizes per row
        // (sequence positions are independent rows), so the row count is m.
        const int m = checked_row_count(batch, seq);
        // Before ensure_scratch(): that allocates m * hidden_ floats, so a shape whose element count
        // overflows int would first be asked to allocate its way past the problem -- 2.1e9 elements
        // is 8.4 GB of scratch -- and fail there with an unrelated out-of-memory instead of naming
        // the shape. Ordering the guard first is what makes it reachable at all.
        const int total = checked_element_count(m, hidden_);
        ensure_scratch(m);
        ln1_->forward(input, h1_->data(), m);
        attn_->forward(h1_->data(), a_->data(), batch, seq);
        cuda::neural::elementwise_add(input, a_->data(), h2_->data(), total);
        ln2_->forward(h2_->data(), h3_->data(), m);
        mlp_->forward(h3_->data(), m_out_->data(), batch, seq);
        cuda::neural::elementwise_add(h2_->data(), m_out_->data(), output, total);
    }

    void TransformerBlock::backward(const float* input,
                                    const float* grad_output,
                                    float* grad_input,
                                    float* dln1_gamma,
                                    float* dln1_beta,
                                    float* dwq,
                                    float* dwk,
                                    float* dwv,
                                    float* dwo,
                                    float* dln2_gamma,
                                    float* dln2_beta,
                                    float* dwg,
                                    float* dwu,
                                    float* dwd,
                                    int batch,
                                    int seq) {
        // Same m = batch*seq row semantics as forward (LayerNorm is per-row).
        const int m = checked_row_count(batch, seq);
        // Before ensure_scratch(): that allocates m * hidden_ floats, so a shape whose element count
        // overflows int would first be asked to allocate its way past the problem -- 2.1e9 elements
        // is 8.4 GB of scratch -- and fail there with an unrelated out-of-memory instead of naming
        // the shape. Ordering the guard first is what makes it reachable at all.
        const int total = checked_element_count(m, hidden_);
        ensure_scratch(m);
        // out = h2 + m_out with m_out = MLP(h3), h3 = LN2(h2):
        //   MLP backward consumes dout (dL/dm_out), giving dL/dh3 (MLP grad-input)
        //   and the MLP weight grads.
        mlp_->backward(h3_->data(), grad_output, d_mlp_gi_->data(), dwg, dwu, dwd, batch, seq);
        // LN2 backward: input h2, grad dL/dh3 -> dL/dh2 via LN2 (d_r1ln_) + LN2
        // affine grads.
        ln2_->backward(h2_->data(), d_mlp_gi_->data(), d_r1ln_->data(), dln2_gamma, dln2_beta, m);
        // dL/dh2 = dout (residual path) + d_r1ln_.
        cuda::neural::elementwise_add(grad_output, d_r1ln_->data(), d_h2_->data(), total);
        // h2 = x + a with a = MHA(h1), h1 = LN1(x):
        //   attention backward consumes dL/da = d_h2_, giving dL/dh1 (attn
        //   grad-input) + the QKV/o weight grads.
        attn_->backward(h1_->data(), d_h2_->data(), d_attn_gi_->data(), dwq, dwk, dwv, dwo, batch, seq);
        // LN1 backward: input x, grad dL/dh1 -> dL/dx via LN1 (d_xln_) + LN1 affine
        // grads.
        ln1_->backward(input, d_attn_gi_->data(), d_xln_->data(), dln1_gamma, dln1_beta, m);
        // dL/dx = dL/dh2 (residual direct to x) + d_xln_.
        cuda::neural::elementwise_add(d_h2_->data(), d_xln_->data(), grad_input, total);
    }

    void TransformerBlock::step(optimizers::AdamWOptimizer& o_l1g,
                                optimizers::AdamWOptimizer& o_l1b,
                                optimizers::AdamWOptimizer& o_q,
                                optimizers::AdamWOptimizer& o_k,
                                optimizers::AdamWOptimizer& o_v,
                                optimizers::AdamWOptimizer& o_o,
                                optimizers::AdamWOptimizer& o_l2g,
                                optimizers::AdamWOptimizer& o_l2b,
                                optimizers::AdamWOptimizer& o_g,
                                optimizers::AdamWOptimizer& o_u,
                                optimizers::AdamWOptimizer& o_d,
                                const float* dln1_gamma,
                                const float* dln1_beta,
                                const float* dwq,
                                const float* dwk,
                                const float* dwv,
                                const float* dwo,
                                const float* dln2_gamma,
                                const float* dln2_beta,
                                const float* dwg,
                                const float* dwu,
                                const float* dwd,
                                int step_no,
                                cudaStream_t stream) {
        ln1_->step(o_l1g, o_l1b, dln1_gamma, dln1_beta, step_no, stream);
        attn_->step(o_q, o_k, o_v, o_o, dwq, dwk, dwv, dwo, step_no, stream);
        ln2_->step(o_l2g, o_l2b, dln2_gamma, dln2_beta, step_no, stream);
        mlp_->step(o_g, o_u, o_d, dwg, dwu, dwd, step_no, stream);
    }

    void TransformerBlock::copy_weights(
        float* ln1_gamma, float* ln1_beta, float* wq, float* wk, float* wv, float* wo, float* ln2_gamma, float* ln2_beta, float* wg, float* wu, float* wd) const {
        ln1_->copy_weights(ln1_gamma, ln1_beta);
        attn_->copy_weights(wq, wk, wv, wo);
        ln2_->copy_weights(ln2_gamma, ln2_beta);
        mlp_->copy_weights(wg, wu, wd);
    }

    int TransformerBlock::hidden() const {
        return hidden_;
    }
    int TransformerBlock::num_heads() const {
        return heads_;
    }
    int TransformerBlock::intermediate_size() const {
        return intermediate_;
    }
    int TransformerBlock::tp_degree() const {
        return attn_->tp_degree();
    }

}  // namespace cuda::neural
