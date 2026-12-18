#pragma once

/**
 * @file training.h
 * @brief End-to-end gradient training driver on the tensor-parallel stack
 *
 * MicroTrainer runs forward -> device cross_entropy_logits_backward -> MLP
 * backward -> per-shard AdamW step. The MLP is used as a classifier: its
 * replicated output [batch*seq x hidden] is the logits tensor and labels index
 * into [0, hidden).
 */

#include "cuda/neural/tensor_parallel_layers.h"
#include "cuda/neural/optimizers/optimizers.h"
#include "cuda/neural/loss/loss_functions.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <cstddef>
#include <iosfwd>
#include <memory>

namespace cuda::neural::training {

    /**
     * @class MicroTrainer
     * @brief Reusable training loop over a TensorParallelMLP
     *
     * Owns the MLP, one AdamW per weight tensor, and device scratch. train_step()
     * runs forward, cross-entropy-logits backward (dlogits = (softmax - onehot)/B),
     * MLP backward, and per-shard AdamW, returning the mean CE loss as a host scalar.
     */
    class MicroTrainer {
    public:
        /**
         * @brief Construct the trainer over a tensor-parallel MLP classifier
         * @param ctx NCCL context (rank membership for shards; tp == 1 when it
         *        reports <= 1 device)
         * @param hidden_dim Hidden (input/output) dim == number of classes
         * @param intermediate_size FFN intermediate dim
         * @param opt_cfg AdamW config (one optimizer per weight tensor)
         * @throws std::invalid_argument on non-positive dims (layer ctors reject
         *        non-divisible feature dims when tp > 1)
         */
        MicroTrainer(::cuda::nccl::NcclContext& ctx, int hidden_dim, int intermediate_size, const optimizers::OptimizerConfig& opt_cfg = optimizers::OptimizerConfig {});

        // Non-copyable/non-movable (owns device buffers + the layer stack).
        MicroTrainer(const MicroTrainer&) = delete;
        MicroTrainer& operator=(const MicroTrainer&) = delete;
        MicroTrainer(MicroTrainer&&) = delete;
        MicroTrainer& operator=(MicroTrainer&&) = delete;

        ~MicroTrainer();

        /**
         * @brief Upload the full gate/up/down weights
         */
        void set_weight(const float* gate, const float* up, const float* down);

        /**
         * @brief Run one gradient training step over a batch
         *
         * forward -> device cross_entropy_logits_backward (dlogits) -> MLP
         * backward (full grad-weight buffers) -> per-shard AdamW step.
         *
         * @param input Device activations [batch*seq x hidden_dim] (replicated)
         * @param targets Host labels [batch*seq] in [0, hidden_dim)
         * @param batch Batch size
         * @param seq Sequence length
         * @param step_no Optimizer step counter (AdamW bias correction)
         * @return Mean cross-entropy loss over the batch (host scalar)
         */
        float train_step(const float* input, const int* targets, int batch, int seq, int step_no);

        /**
         * @brief Forward + loss (optionally top-1 accuracy), no weight update
         * @param input Device activations [batch*seq x hidden_dim]
         * @param targets Host labels [batch*seq]
         * @param batch Batch size
         * @param seq Sequence length
         * @param accuracy Optional output for top-1 accuracy in [0,1]
         * @return Mean cross-entropy loss (host scalar)
         */
        float evaluate(const float* input, const int* targets, int batch, int seq, float* accuracy = nullptr);

        /**
         * @brief Copy this rank's gate/up/down weight shards to host memory
         *        (parity verification)
         */
        void copy_weights(float* gate, float* up, float* down) const;

        /**
         * @brief Serialize the full trainer state to a binary stream
         *
         * NSCK-v1 format: kind, dims, the three weight tensors, and each
         * optimizer's m/v moment pair. The step counter is not stored; the caller
         * must resume step_no at the interrupted count.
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
         * @brief Hidden (input/output) dim == number of classes
         */
        [[nodiscard]] int hidden_dim() const;

        /**
         * @brief FFN intermediate dim
         */
        [[nodiscard]] int intermediate_size() const;

        /**
         * @brief TP degree (max(1, NCCL context device count))
         */
        [[nodiscard]] int tp_degree() const;

    private:
        void ensure_scratch(int m);

        // Non-owning NCCL context used to resolve this trainer's shard rank.
        ::cuda::nccl::NcclContext& ctx_;
        int hidden_dim_ = 0;
        int intermediate_size_ = 0;
        std::unique_ptr<TensorParallelMLP> mlp_;
        std::unique_ptr<optimizers::AdamWOptimizer> opt_gate_;
        std::unique_ptr<optimizers::AdamWOptimizer> opt_up_;
        std::unique_ptr<optimizers::AdamWOptimizer> opt_down_;
        loss::CrossEntropyConfig ce_cfg_;
        // Scratch grows to the current batch.
        std::unique_ptr<cuda::memory::Buffer<float>> logits_;
        std::unique_ptr<cuda::memory::Buffer<float>> dlogits_;
        std::unique_ptr<cuda::memory::Buffer<float>> dX_;
        std::unique_ptr<cuda::memory::Buffer<float>> dWg_;
        std::unique_ptr<cuda::memory::Buffer<float>> dWu_;
        std::unique_ptr<cuda::memory::Buffer<float>> dWd_;
        std::unique_ptr<cuda::memory::Buffer<int>> d_targets_;
        // Device scalar for the reported loss and accuracy count.
        std::unique_ptr<cuda::memory::Buffer<float>> d_loss_;
        int scratch_m_ = 0;
    };

}  // namespace cuda::neural::training
