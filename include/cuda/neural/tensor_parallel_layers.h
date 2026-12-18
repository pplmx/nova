#pragma once

/**
 * @file tensor_parallel_layers.h
 * @brief Weight-managed tensor-parallel layer patterns for transformers
 *
 * Each layer owns its rank's weight shard on device; set_weight() uploads and
 * slices the full weight. ColumnParallelLayer splits W along the output dim
 * (replicated input, sharded output); RowParallelLayer splits W along the input
 * dim (sharded input, replicated output via one AllReduce). TensorParallelMLP
 * is a SiLU-gated FFN using these layers. Rank membership comes from
 * NcclContext::rank_of_device; with <= 1 device the layers run as a plain
 * single-shard matmul without NCCL.
 */

#include "cuda/neural/matmul.h"
#include "cuda/neural/optimizers/optimizers.h"
#include "cuda/nccl/nccl_all_reduce.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <cublas_v2.h>

#include <cstddef>
#include <memory>

namespace cuda::neural {

    /**
     * @class ColumnParallelLayer
     * @brief Column-parallel linear layer (weight sharded along the output dim)
     *
     * Rank r owns columns [r*out/tp, (r+1)*out/tp) of the weight. The input is
     * replicated; the output is sharded (rank r writes only its column block,
     * no communication) — used for the gated projections in the FFN block.
     *
     * Input:  [batch * seq x in_features]  (replicated)
     * Output: [batch * seq x out_features / tp_degree]  (sharded)
     */
    class ColumnParallelLayer {
    public:
        /**
         * @brief Construct a column-parallel layer
         * @param ctx NCCL context; when it reports > 1 device, rank membership is
         *        resolved via rank_of_device for weight slicing and the output
         *        dimension must divide evenly by the TP degree
         * @param in_features Input dimension
         * @param out_features Output dimension
         * @throws std::invalid_argument if out_features % tp_degree != 0
         */
        ColumnParallelLayer(::cuda::nccl::NcclContext& ctx, int in_features, int out_features);

        // Non-copyable/non-movable: owns a lazy stream-bound cuBLAS handle and
        // references the NcclContext (same rationale as TensorParallelMatmul).
        ColumnParallelLayer(const ColumnParallelLayer&) = delete;
        ColumnParallelLayer& operator=(const ColumnParallelLayer&) = delete;
        ColumnParallelLayer(ColumnParallelLayer&&) = delete;
        ColumnParallelLayer& operator=(ColumnParallelLayer&&) = delete;

        ~ColumnParallelLayer();

        /**
         * @brief Upload the full weight and store this rank's column shard
         * @param weight Full weight [in_features x out_features], row-major
         * @throws NcclException when the active device is not in the NCCL group
         *        (tp > 1 requires an initialized context to resolve the rank)
         */
        void set_weight(const float* weight);

        /**
         * @brief Upload this rank's column shard directly
         *
         * The no-slice dual of copy_weight_shard: stores shard
         * [in_features x out_features/tp] (== the full weight at tp == 1) exactly
         * as given, so a rank-local checkpoint restores onto the same topology.
         */
        void set_weight_shard(const float* shard);

        /**
         * @brief Forward pass (synchronous)
         * @param input Input tensor [batch * seq x in_features]
         * @param output Output tensor [batch * seq x out_features / tp_degree]
         * @param batch Batch size
         * @param seq Sequence length
         */
        void forward(const float* input, float* output, int batch, int seq);

        /**
         * @brief Backward pass (synchronous)
         *
         * The replicated input requires AllReducing per-rank grad-inputs across
         * ranks. The grad-weight is the rank's column shard slice.
         *
         * @param input Forward input [batch*seq x in_features] (replicated)
         * @param grad_output Upstream gradient [batch*seq x out_features/tp]
         * @param grad_input Full grad-input [batch*seq x in_features] (replicated,
         *        AllReduced across ranks)
         * @param grad_weight Full grad-weight [in_features x out_features] row-major;
         *        this rank writes its column-shard slice [.., rank*out/tp ..)
         * @param batch Batch size
         * @param seq Sequence length
         * @throws std::invalid_argument when tp > 1 without an initialized NCCL
         *        context; throws NcclException when the grad-input AllReduce fails
         */
        void backward(const float* input, const float* grad_output, float* grad_input, float* grad_weight, int batch, int seq);

        /**
         * @brief Apply one optimizer step to this rank's weight shard
         *
         * Extracts this rank's column slice of the caller's full grad_weight
         * buffer and runs one AdamW step in place on the private rank shard.
         *
         * @param optimizer AdamW optimizer (per-rank instance; moments are local)
         * @param grad_weight Full grad-weight [in_features x out_features]
         *        row-major, as produced by backward()
         * @param step_no Optimizer step counter (AdamW bias correction uses it)
         * @param stream CUDA stream
         */
        void step(::cuda::neural::optimizers::AdamWOptimizer& optimizer, const float* grad_weight, int step_no, cudaStream_t stream = nullptr);

        /**
         * @brief Copy this rank's weight shard to host memory
         *
         * Returns the rank's column slice of [in_features x out_features] in its
         * storage layout (the full weight when tp is 1).
         *
         * @param host_out Host buffer of in_features * (out_features / tp)
         *        elements
         */
        void copy_weight_shard(float* host_out) const;

        /**
         * @brief Input dimension
         */
        [[nodiscard]] int in_features() const;

        /**
         * @brief Full output dimension (each rank's shard is out_features / tp)
         */
        [[nodiscard]] int out_features() const;

        /**
         * @brief TP degree (max(1, NCCL context device count))
         */
        [[nodiscard]] int tp_degree() const;

    private:
        cublasHandle_t ensure_handle();
        cublasHandle_t handle_ = nullptr;
        ::cuda::nccl::NcclContext& ctx_;
        int in_features_ = 0;
        int out_features_ = 0;
        // Rank-local column shard [in_features x out_features/tp]; equals the full
        // weight when tp == 1.
        std::unique_ptr<cuda::memory::Buffer<float>> weight_;
        // Used by backward to AllReduce the grad-input (replicated input => summed
        // per-rank dY W^T contributions).
        ::cuda::nccl::NcclAllReduce reducer_;
    };

    /**
     * @class RowParallelLayer
     * @brief Row-parallel linear layer (weight sharded along the input dim)
     *
     * Rank r owns rows [r*in/tp, (r+1)*in/tp) of the weight. The input is the
     * sharded activation from the upstream column-parallel ops; each rank computes
     * its partial [m x out] locally then one block-wise AllReduce yields the
     * replicated full-width output. Used for the FFN output projection.
     *
     * Input:  [batch * seq x in_features / tp_degree]  (sharded)
     * Output: [batch * seq x out_features]  (replicated)
     */
    class RowParallelLayer {
    public:
        /**
         * @brief Construct a row-parallel layer
         * @param ctx NCCL context; when it reports > 1 device, rank membership is
         *        resolved via rank_of_device for weight slicing and the input
         *        dimension must divide evenly by the TP degree
         * @param in_features Input dimension
         * @param out_features Output dimension
         * @throws std::invalid_argument if in_features % tp_degree != 0
         */
        RowParallelLayer(::cuda::nccl::NcclContext& ctx, int in_features, int out_features);

        // Non-copyable/non-movable (own cuBLAS handle + NcclContext reference).
        RowParallelLayer(const RowParallelLayer&) = delete;
        RowParallelLayer& operator=(const RowParallelLayer&) = delete;
        RowParallelLayer(RowParallelLayer&&) = delete;
        RowParallelLayer& operator=(RowParallelLayer&&) = delete;

        ~RowParallelLayer();

        /**
         * @brief Upload the full weight and store this rank's row shard
         * @param weight Full weight [in_features x out_features], row-major
         * @throws NcclException when the active device is not in the NCCL group
         *        (tp > 1 requires an initialized context to resolve the rank)
         */
        void set_weight(const float* weight);

        /**
         * @brief Upload this rank's row shard directly
         *
         * Stores shard [in_features/tp x out_features] (== the full weight at
         * tp == 1) as given.
         */
        void set_weight_shard(const float* shard);

        /**
         * @brief Forward pass (synchronous; AllReduce on the op stream)
         * @param input Input tensor [batch * seq x in_features / tp_degree]
         * @param output Output tensor [batch * seq x out_features]
         * @param batch Batch size
         * @param seq Sequence length
         * @throws std::invalid_argument when tp > 1 without an initialized NCCL
         *        context (the replicated output cannot be reconstructed); throws
         *        NcclException when the multi-GPU AllReduce itself fails
         */
        void forward(const float* input, float* output, int batch, int seq);

        /**
         * @brief Backward pass (synchronous)
         *
         * The input is sharded (matches the upstream column-parallel layout), so
         * the grad-input is local (each rank's dY W_r^T is exactly its block of
         * the full grad). The grad-weight is the rank's row shard slice.
         *
         * @param input Forward input [batch*seq x in_features/tp] (sharded)
         * @param grad_output Upstream gradient [batch*seq x out_features]
         * @param grad_input Grad-input shard [batch*seq x in_features/tp] (local)
         * @param grad_weight Full grad-weight [in_features x out_features] row-major;
         *        this rank writes its row-shard slice [rank*in/tp .., ..)
         * @param batch Batch size
         * @param seq Sequence length
         */
        void backward(const float* input, const float* grad_output, float* grad_input, float* grad_weight, int batch, int seq);

        /**
         * @brief Apply one optimizer step to this rank's weight shard
         *
         * Extracts this rank's contiguous row block of the caller's full
         * grad_weight buffer and runs one AdamW step in place on the private shard.
         *
         * @param optimizer AdamW optimizer (per-rank instance)
         * @param grad_weight Full grad-weight [in_features x out_features]
         *        row-major, as produced by backward()
         * @param step_no Optimizer step counter
         * @param stream CUDA stream
         */
        void step(::cuda::neural::optimizers::AdamWOptimizer& optimizer, const float* grad_weight, int step_no, cudaStream_t stream = nullptr);

        /**
         * @brief Copy this rank's weight shard to host memory
         *
         * Returns the rank's row block of [in_features x out_features] in its
         * storage layout (the full weight when tp is 1).
         *
         * @param host_out Host buffer of (in_features / tp) * out_features
         *        elements
         */
        void copy_weight_shard(float* host_out) const;

        /**
         * @brief Input dimension
         */
        [[nodiscard]] int in_features() const;

        /**
         * @brief Output dimension (replicated)
         */
        [[nodiscard]] int out_features() const;

        /**
         * @brief TP degree (max(1, NCCL context device count))
         */
        [[nodiscard]] int tp_degree() const;

    private:
        cublasHandle_t ensure_handle();
        cublasHandle_t handle_ = nullptr;
        ::cuda::nccl::NcclContext& ctx_;
        int in_features_ = 0;
        int out_features_ = 0;
        // Rank-local row shard [in_features/tp x out_features]; equals the full
        // weight when tp == 1.
        std::unique_ptr<cuda::memory::Buffer<float>> weight_;
        ::cuda::nccl::NcclAllReduce reducer_;
    };

    /**
     * @class TensorParallelMLP
     * @brief SiLU-gated tensor-parallel MLP (FFN) block
     *
     * out = down( silu(gate(x)) .* up(x) ), with gate/up as column-parallel
     * projections (sharded intermediate) and down as a row-parallel projection
     * (replicated hidden-width output) — the standard transformer FFN layout.
     */
    class TensorParallelMLP {
    public:
        /**
         * @brief Construct a tensor-parallel MLP block
         * @param ctx NCCL context
         * @param hidden_dim Hidden (input/output) dimension
         * @param intermediate_size FFN intermediate dimension (must divide evenly
         *        by the TP degree for the sharded gate/up projections)
         */
        TensorParallelMLP(::cuda::nccl::NcclContext& ctx, int hidden_dim, int intermediate_size);

        // Non-copyable/non-movable (owns the layer sub-stack).
        TensorParallelMLP(const TensorParallelMLP&) = delete;
        TensorParallelMLP& operator=(const TensorParallelMLP&) = delete;
        TensorParallelMLP(TensorParallelMLP&&) = delete;
        TensorParallelMLP& operator=(TensorParallelMLP&&) = delete;

        ~TensorParallelMLP();

        /**
         * @brief Upload the full gate/up/down weights
         * @param gate_weight [hidden_dim x intermediate_size] row-major
         * @param up_weight [hidden_dim x intermediate_size] row-major
         * @param down_weight [intermediate_size x hidden_dim] row-major
         */
        void set_weight(const float* gate_weight, const float* up_weight, const float* down_weight);

        /**
         * @brief Upload this rank's gate/up/down weight shards directly
         *
         * gate/up shards [hidden x intermediate/tp], down shard
         * [(intermediate/tp) x hidden] (== full weights at tp == 1).
         */
        void set_weight_shards(const float* gate_shard, const float* up_shard, const float* down_shard);

        /**
         * @brief Forward pass (synchronous)
         * @param input Input tensor [batch * seq x hidden_dim]
         * @param output Output tensor [batch * seq x hidden_dim]
         * @param batch Batch size
         * @param seq Sequence length
         */
        void forward(const float* input, float* output, int batch, int seq);

        /**
         * @brief Backward pass (synchronous)
         *
         * Chains down row-parallel backward, silu_and_mul backward, then gate/up
         * column-parallel backward; grad-inputs are summed and AllReduced.
         *
         * @param input Forward input [batch*seq x hidden_dim] (replicated)
         * @param grad_output Upstream gradient [batch*seq x hidden_dim]
         * @param grad_input Full grad-input [batch*seq x hidden_dim] (replicated)
         * @param grad_gate_weight Full grad-weight [hidden x intermediate] (rank
         *        writes its column shard slice)
         * @param grad_up_weight Full grad-weight [hidden x intermediate]
         * @param grad_down_weight Full grad-weight [intermediate x hidden] (rank
         *        writes its row shard slice)
         * @param batch Batch size
         * @param seq Sequence length
         */
        void backward(const float* input, const float* grad_output, float* grad_input, float* grad_gate_weight, float* grad_up_weight, float* grad_down_weight, int batch, int seq);

        /**
         * @brief Apply one optimizer step to gate/up/down weight shards
         *
         * Steps the three projections in place from their slices of the full
         * grad-weight buffers. Each weight tensor must get its own AdamW instance:
         * moments are keyed per element of a single weight.
         *
         * @param gate_optimizer AdamW for the gate shard [hidden x inter/tp]
         * @param up_optimizer AdamW for the up shard [hidden x inter/tp]
         * @param down_optimizer AdamW for the down shard [inter/tp x hidden]
         * @param grad_gate Full gate grad [hidden x intermediate]
         * @param grad_up Full up grad [hidden x intermediate]
         * @param grad_down Full down grad [intermediate x hidden]
         * @param step_no Optimizer step counter (same for all three)
         * @param stream CUDA stream
         */
        void step(::cuda::neural::optimizers::AdamWOptimizer& gate_optimizer,
                  ::cuda::neural::optimizers::AdamWOptimizer& up_optimizer,
                  ::cuda::neural::optimizers::AdamWOptimizer& down_optimizer,
                  const float* grad_gate,
                  const float* grad_up,
                  const float* grad_down,
                  int step_no,
                  cudaStream_t stream = nullptr);

        /**
         * @brief Copy this rank's gate/up/down weight shards to host memory
         *
         * Returns each shard in its storage layout (gate/up column slices, down
         * row block).
         *
         * @param host_gate Host buffer of hidden * (intermediate / tp)
         * @param host_up Host buffer of hidden * (intermediate / tp)
         * @param host_down Host buffer of (intermediate / tp) * hidden
         */
        void copy_weights(float* host_gate, float* host_up, float* host_down) const;

        /**
         * @brief Hidden (input/output) dimension
         */
        [[nodiscard]] int hidden_dim() const;

        /**
         * @brief FFN intermediate dimension
         */
        [[nodiscard]] int intermediate_size() const;

        /**
         * @brief TP degree (max(1, NCCL context device count))
         */
        [[nodiscard]] int tp_degree() const;

    private:
        void ensure_scratch(int m);

        int hidden_dim_ = 0;
        int intermediate_size_ = 0;
        std::unique_ptr<ColumnParallelLayer> gate_proj_;  // hidden -> intermediate
        std::unique_ptr<ColumnParallelLayer> up_proj_;    // hidden -> intermediate
        std::unique_ptr<RowParallelLayer> down_proj_;     // intermediate -> hidden
        // Grows to hold the sharded intermediate activations for the current batch.
        std::unique_ptr<cuda::memory::Buffer<float>> gate_buf_;
        std::unique_ptr<cuda::memory::Buffer<float>> up_buf_;
        std::unique_ptr<cuda::memory::Buffer<float>> sub_buf_;
        int scratch_m_ = 0;
        int forward_m_ = 0;
    };

}  // namespace cuda::neural
