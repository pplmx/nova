#pragma once

/**
 * @file training_transformer.h
 * @brief Deep multi-block transformer training driver on the parallel stack
 *
 * Owns N pre-LN residual blocks, a final LayerNorm (hidden == classes head),
 * and one AdamW per weight tensor (11 per block + 2 final-LN). train_step()
 * runs forward through the stack, backward, and per-tensor AdamW, returning the
 * mean CE loss.
 */

#include "cuda/neural/tensor_parallel_block.h"
#include "cuda/neural/layer_norm.h"
#include "cuda/neural/optimizers/optimizers.h"
#include "cuda/neural/loss/loss_functions.h"
#include "cuda/nccl/nccl_context.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <array>
#include <cstddef>
#include <iosfwd>
#include <memory>
#include <vector>

namespace cuda::neural::training {

    /**
     * @class TransformerTrainer
     * @brief Reusable deep N-block transformer training loop
     *
     * Owns N TransformerBlocks + one final LayerNorm, with one AdamW per weight
     * tensor (11N + 2). train_step() returns the host mean CE loss.
     */
    class TransformerTrainer {
    public:
        /**
         * @brief Construct the deep transformer trainer
         * @param ctx NCCL context (rank membership for the block shards; tp == 1
         *        when it reports <= 1 device)
         * @param num_blocks Number of TransformerBlocks in the stack (> 0)
         * @param hidden Hidden (input/output) dim == number of classes
         * @param heads Attention heads per block
         * @param head_dim Per-head dimension
         * @param intermediate_size FFN intermediate dim per block
         * @param opt_cfg AdamW config (one optimizer per weight tensor)
         * @throws std::invalid_argument on non-positive dims (sub-layer ctors
         *        reject non-divisible feature dims when tp > 1)
         */
        TransformerTrainer(::cuda::nccl::NcclContext& ctx,
                           int num_blocks,
                           int hidden,
                           int heads,
                           int head_dim,
                           int intermediate_size,
                           const optimizers::OptimizerConfig& opt_cfg = optimizers::OptimizerConfig {});

        // Non-copyable/non-movable (owns device buffers + the block stack).
        TransformerTrainer(const TransformerTrainer&) = delete;
        TransformerTrainer& operator=(const TransformerTrainer&) = delete;
        TransformerTrainer(TransformerTrainer&&) = delete;
        TransformerTrainer& operator=(TransformerTrainer&&) = delete;

        ~TransformerTrainer();

        /**
         * @brief Upload block b's 11 weights (LN1 g/b, Wq/Wk/Wv/Wo, LN2 g/b,
         *        Wg/Wu/Wd), 0-indexed
         */
        void set_block_weight(int block,
                              const float* ln1_gamma,
                              const float* ln1_beta,
                              const float* wq,
                              const float* wk,
                              const float* wv,
                              const float* wo,
                              const float* ln2_gamma,
                              const float* ln2_beta,
                              const float* wg,
                              const float* wu,
                              const float* wd);

        /**
         * @brief Upload the final LayerNorm gamma/beta (the classes head)
         */
        void set_final_ln_weight(const float* gamma, const float* beta);

        /**
         * @brief Run one gradient training step over a batch
         *
         * forward (N blocks + final LN) -> device cross_entropy_logits_backward
         * -> per-block backward -> per-tensor AdamW.
         *
         * @param input Device activations [batch*seq x hidden] (replicated)
         * @param targets Host labels [batch*seq] in [0, hidden)
         * @param batch Batch size
         * @param seq Sequence length
         * @param step_no Optimizer step counter (AdamW bias correction)
         * @return Mean cross-entropy loss over the batch (host scalar)
         */
        float train_step(const float* input, const int* targets, int batch, int seq, int step_no);

        /**
         * @brief Forward + loss (optionally top-1 accuracy), no weight update
         * @param input Device activations [batch*seq x hidden]
         * @param targets Host labels [batch*seq]
         * @param batch Batch size
         * @param seq Sequence length
         * @param accuracy Optional output for top-1 accuracy in [0,1]
         * @return Mean cross-entropy loss (host scalar)
         */
        float evaluate(const float* input, const int* targets, int batch, int seq, float* accuracy = nullptr);

        /**
         * @brief Copy block b's weights (per-rank shards) to host memory (parity)
         */
        void copy_block_weights(
            int block, float* ln1_gamma, float* ln1_beta, float* wq, float* wk, float* wv, float* wo, float* ln2_gamma, float* ln2_beta, float* wg, float* wu, float* wd) const;

        /**
         * @brief Copy the final LN gamma/beta to host memory (parity)
         */
        void copy_final_ln(float* gamma, float* beta) const;

        /**
         * @brief Serialize the full trainer state to a binary stream
         *
         * NSCK-v1 format: kind, dims, all 11N+2 weight tensors, and each
         * optimizer's m/v moment pair. The optimizer step counter is not stored;
         * the caller must resume step_no at the interrupted count.
         */
        void save_state(std::ostream& out) const;

        /**
         * @brief Restore trainer state from a save_state() stream
         *
         * Validates every record (kind, TP degree, dims, tensor and moment sizes,
         * writer rank) before applying anything; mismatch, corrupt magic, or
         * truncation throws std::runtime_error leaving this trainer untouched.
         * Records are this rank's shards, so load only this rank's own file from
         * the same topology.
         */
        void load_state(std::istream& in);

        /**
         * @brief Number of transformer blocks
         */
        [[nodiscard]] int num_blocks() const;

        /**
         * @brief Hidden (input/output) dim == number of classes
         */
        [[nodiscard]] int hidden() const;

        /**
         * @brief TP degree (max(1, NCCL context device count))
         */
        [[nodiscard]] int tp_degree() const;

    private:
        void ensure_scratch(int m);

        // Non-owning NCCL context used to resolve this trainer's shard rank.
        ::cuda::nccl::NcclContext& ctx_;
        int num_blocks_ = 0;
        int hidden_ = 0;
        int heads_ = 0;
        int head_dim_ = 0;
        int intermediate_ = 0;
        std::vector<std::unique_ptr<TransformerBlock>> blocks_;
        std::unique_ptr<LayerNorm> final_ln_;  // classes head (hidden == classes)
        // One AdamW per weight tensor: 11 per block + 2 final-LN gamma/beta.
        std::vector<std::array<std::unique_ptr<optimizers::AdamWOptimizer>, 11>> block_opts_;
        std::array<std::unique_ptr<optimizers::AdamWOptimizer>, 2> final_opts_;
        // Device scratch sized to the current batch.
        std::vector<std::unique_ptr<cuda::memory::Buffer<float>>> h_bufs_;                   // N block outputs
        std::unique_ptr<cuda::memory::Buffer<float>> d_logits_, d_dlogits_;                  // final-LN out + grad
        std::vector<std::unique_ptr<cuda::memory::Buffer<float>>> grad_bufs_;                // N+1 block grad-inputs
        std::vector<std::array<std::unique_ptr<cuda::memory::Buffer<float>>, 11>> b_grads_;  // per-block full weight grads
        std::array<std::unique_ptr<cuda::memory::Buffer<float>>, 2> f_grads_;                // final-LN affine grads
        std::unique_ptr<cuda::memory::Buffer<int>> d_targets_;
        // Device scalar for the reported loss and accuracy count.
        std::unique_ptr<cuda::memory::Buffer<float>> d_loss_;
        loss::CrossEntropyConfig ce_cfg_;
        int scratch_m_ = 0;
    };

}  // namespace cuda::neural::training
