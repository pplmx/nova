#pragma once

#include "cuda/distributed/common.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/memory/stream_buffer.h"
#include "cuda/stream/stream.h"
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "cuda/device/error.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#include "cuda/nccl/nccl_recovery.h"
#endif

namespace cuda::distributed {

    using cuda::stream::Stream;

    // Device-kernel host entry points for the ring attention (defined in
    // src/cuda/distributed/ring_attention.cu; the header only orchestrates).
    void ring_attn_init(float* out, float* running_max, float* running_l, int local_seq, int hidden, cudaStream_t stream);
    void ring_attn_block(
        const float* q, const float* k, const float* v, float* out, float* running_max, float* running_l, int local_seq, int keys, int hidden, float inv_sqrt, cudaStream_t stream);
    void ring_attn_finalize(float* out, const float* running_l, int local_seq, int hidden, cudaStream_t stream);

    struct SequenceParallelConfig {
        int num_model_parallel_gpus = 1;
        int sequence_parallel_size = 1;
        bool reduce_scatter_output = true;
        int rank = 0;
        int world_size = 1;
        void* comm = nullptr;
        /** Opaque NcclContext* owning `comm`, or null. When set, failed collectives
         *  abort the comm and flip the context's has_nccl() false so it can be
         *  re-initialized. May stay null when `comm` is null. */
        void* nccl_context = nullptr;
        /** Feature dim of the Q/K/V rows. Required by the multi-GPU ring attention
         *  (RingSequenceParallelism) to compute the per-token dot products; the
         *  all-gather / scatter ops do not need it. */
        int hidden_dim = 0;
    };

    class SequenceParallelAttention {
    public:
        explicit SequenceParallelAttention(const SequenceParallelConfig& config);
        ~SequenceParallelAttention();

        SequenceParallelAttention(const SequenceParallelAttention&) = delete;
        SequenceParallelAttention& operator=(const SequenceParallelAttention&) = delete;
        SequenceParallelAttention(SequenceParallelAttention&&) = default;
        SequenceParallelAttention& operator=(SequenceParallelAttention&&) = default;

        void gather_kv(
            memory::Buffer<float>& gathered_k, memory::Buffer<float>& gathered_v, const memory::Buffer<float>& local_k, const memory::Buffer<float>& local_v, const Stream& stream);

        void scatter_output(memory::Buffer<float>& local_output, const memory::Buffer<float>& full_output, const Stream& stream);

        void all_reduce_sequence(memory::Buffer<float>& data, const Stream& stream);

        bool has_sequence_parallelism() const { return config_.sequence_parallel_size > 1; }

        int get_sequence_parallel_size() const { return config_.sequence_parallel_size; }

        int get_rank() const { return config_.rank; }

        SequenceParallelConfig config() const { return config_; }

    private:
        SequenceParallelConfig config_;
    };

    class RingSequenceParallelism {
    public:
        explicit RingSequenceParallelism(const SequenceParallelConfig& config);
        ~RingSequenceParallelism();

        RingSequenceParallelism(const RingSequenceParallelism&) = delete;
        RingSequenceParallelism& operator=(const RingSequenceParallelism&) = delete;
        RingSequenceParallelism(RingSequenceParallelism&&) = default;
        RingSequenceParallelism& operator=(RingSequenceParallelism&&) = default;

        void ring_attention(memory::Buffer<float>& query, memory::Buffer<float>& key, memory::Buffer<float>& value, memory::Buffer<float>& output, const Stream& stream);

        bool has_ring_parallelism() const { return config_.sequence_parallel_size > 1; }

    private:
        void send_recv_kv(float* send_k, float* send_v, float* recv_k, float* recv_v, size_t count, const Stream& stream);

        SequenceParallelConfig config_;
        int prev_rank_;
        int next_rank_;
    };

#if NOVA_NCCL_ENABLED

    namespace detail {

        inline ncclDataType_t to_nccl_dtype(float) {
            return ncclFloat32;
        }
        inline ncclDataType_t to_nccl_dtype(__half) {
            return ncclHalf;
        }

        template <typename T>
        ncclResult_t nccl_all_gather(const void* sendbuf, void* recvbuf, size_t count, ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream) {
            return ncclAllGather(sendbuf, recvbuf, count, datatype, comm, stream);
        }

        template <typename T>
        ncclResult_t nccl_reduce_scatter(const void* sendbuf, void* recvbuf, size_t count, ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
            return ncclReduceScatter(sendbuf, recvbuf, count, datatype, op, comm, stream);
        }

        template <typename T>
        ncclResult_t nccl_all_reduce(const void* sendbuf, void* recvbuf, size_t count, ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
            return ncclAllReduce(sendbuf, recvbuf, count, datatype, op, comm, stream);
        }

        // Throw a raw NCCL collective failure. `poison` follows safe_nccl_call's
        // policy: false for a synchronous caller error (comm stays usable), true
        // for a broken communicator (abort and poison the owning context).
        [[noreturn]] inline void collect_failed(const char* where, const char* op, ncclResult_t code, void* comm, void* nccl_context, bool poison) {
            if (poison) {
                cuda::nccl::poison_failed_comm(comm, nccl_context);
            }
            throw std::runtime_error(std::string(where) + ": NCCL " + op + " failed (" + std::to_string(static_cast<int>(code)) + ": " + ncclGetErrorString(code) + ")");
        }

        // Run one raw NCCL collective with comm-error-layer-compatible handling.
        // Never returns on failure; errors after a successful enqueue are poisoned.
        template <typename Fn>
        inline void checked_collective(const char* where, const char* op, Fn&& fn, void* comm, void* nccl_context) {
            const ncclResult_t rc = fn();
            if (rc != ncclSuccess) {
                collect_failed(where, op, rc, comm, nccl_context, /*poison=*/false);
            }
            // Enqueue succeeded; one-shot async poll for a comm-level failure.
            // ncclInProgress means the op is still in flight, not failed.
            ncclResult_t async_err = ncclSuccess;
            if (ncclCommGetAsyncError(static_cast<ncclComm_t>(comm), &async_err) != ncclSuccess) {
                collect_failed(where,
                               op,
                               ncclInternalError,
                               comm,
                               nccl_context,
                               /*poison=*/true);
            }
            if (async_err != ncclSuccess && async_err != ncclInProgress) {
                collect_failed(where, op, async_err, comm, nccl_context, /*poison=*/true);
            }
        }

        inline void require_comm_size(const char* where, void* comm, int expected_size, void* nccl_context) {
            int actual_size = 0;
            const ncclResult_t rc = ncclCommCount(static_cast<ncclComm_t>(comm), &actual_size);
            if (rc != ncclSuccess) {
                collect_failed(where, "CommCount", rc, comm, nccl_context, /*poison=*/false);
            }
            if (actual_size != expected_size) {
                throw std::invalid_argument(std::string(where) + ": communicator size " + std::to_string(actual_size) + " does not match requested sequence_parallel_size "
                                            + std::to_string(expected_size));
            }
        }

        // Fail-fast gate: if the owning NcclContext is broken (has_nccl() false),
        // config.comm points at a dead communicator. Throw before any NCCL call;
        // recovery is re-initializing the NcclContext and rebuilding the config.
        inline void check_comm_healthy(const char* where, const void* comm, const void* nccl_context) {
            if (comm != nullptr && !cuda::nccl::comm_context_healthy(const_cast<void*>(nccl_context))) {
                throw std::runtime_error(
            std::string(where) + ": the owning NcclContext is broken "
            "(has_nccl() false) — config.comm points at a communicator a prior "
            "collective aborted; re-initialize the NcclContext and rebuild the "
            "config before issuing more sequence-parallel collectives");
            }
        }

    }  // namespace detail

#endif

    inline SequenceParallelAttention::SequenceParallelAttention(const SequenceParallelConfig& config)
        : config_(config) {}

    inline SequenceParallelAttention::~SequenceParallelAttention() = default;

    inline void SequenceParallelAttention::gather_kv(
        memory::Buffer<float>& gathered_k, memory::Buffer<float>& gathered_v, const memory::Buffer<float>& local_k, const memory::Buffer<float>& local_v, const Stream& stream) {
        if (local_k.size() != local_v.size()) {
            throw std::invalid_argument("SequenceParallelAttention::gather_kv: local_k and local_v must have the same element count");
        }
        if (!has_sequence_parallelism()) {
            if (gathered_k.size() < local_k.size()) {
                gathered_k = memory::Buffer<float>(local_k.size());
            }
            if (gathered_v.size() < local_v.size()) {
                gathered_v = memory::Buffer<float>(local_v.size());
            }
            if (local_k.size() > 0) {
                CUDA_CHECK(cudaMemcpyAsync(gathered_k.data(), local_k.data(), local_k.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(gathered_v.data(), local_v.data(), local_v.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
            }
            return;
        }

        if (config_.comm == nullptr) {
            throw std::invalid_argument("SequenceParallelAttention::gather_kv: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                        + " requires a non-null communicator in config.comm");
        }
#if NOVA_NCCL_ENABLED
        detail::check_comm_healthy("SequenceParallelAttention::gather_kv", config_.comm, config_.nccl_context);
        detail::require_comm_size("SequenceParallelAttention::gather_kv", config_.comm, config_.sequence_parallel_size, config_.nccl_context);

        const size_t local_count = local_k.size();
        const size_t total_count = local_count * config_.sequence_parallel_size;

        if (gathered_k.size() < total_count) {
            gathered_k = memory::Buffer<float>(total_count);
        }
        if (gathered_v.size() < total_count) {
            gathered_v = memory::Buffer<float>(total_count);
        }

        auto dtype = detail::to_nccl_dtype(float {});
        // Route through checked_collective so a broken comm is aborted and poisons
        // has_nccl() for recovery.
        detail::checked_collective(
            "SequenceParallelAttention::gather_kv",
            "AllGather(K)",
            [&]() { return detail::nccl_all_gather<float>(local_k.data(), gathered_k.data(), local_count, dtype, static_cast<ncclComm_t>(config_.comm), stream.get()); },
            config_.comm,
            config_.nccl_context);
        CUDA_CHECK(cudaGetLastError());

        detail::checked_collective(
            "SequenceParallelAttention::gather_kv",
            "AllGather(V)",
            [&]() { return detail::nccl_all_gather<float>(local_v.data(), gathered_v.data(), local_count, dtype, static_cast<ncclComm_t>(config_.comm), stream.get()); },
            config_.comm,
            config_.nccl_context);
        CUDA_CHECK(cudaGetLastError());
#else
        throw std::runtime_error("SequenceParallelAttention::gather_kv: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                 + " requires NCCL, but this build has NOVA_NCCL_ENABLED=0");
#endif
    }

    inline void SequenceParallelAttention::scatter_output(memory::Buffer<float>& local_output, const memory::Buffer<float>& full_output, const Stream& stream) {
        if (!has_sequence_parallelism()) {
            if (local_output.size() < full_output.size()) {
                local_output = memory::Buffer<float>(full_output.size());
            }
            if (full_output.size() > 0) {
                CUDA_CHECK(cudaMemcpyAsync(local_output.data(), full_output.data(), full_output.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
            }
            return;
        }

        if (config_.comm == nullptr) {
            throw std::invalid_argument("SequenceParallelAttention::scatter_output: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                        + " requires a non-null communicator in config.comm");
        }
#if NOVA_NCCL_ENABLED
        detail::check_comm_healthy("SequenceParallelAttention::scatter_output", config_.comm, config_.nccl_context);
        detail::require_comm_size("SequenceParallelAttention::scatter_output", config_.comm, config_.sequence_parallel_size, config_.nccl_context);

        const size_t local_count = local_output.size();
        const size_t total_count = full_output.size();

        if (total_count != local_count * static_cast<size_t>(config_.sequence_parallel_size)) {
            throw std::invalid_argument("SequenceParallelAttention::scatter_output: full_output size (" + std::to_string(total_count) + ") must equal local_output size ("
                                        + std::to_string(local_count) + ") * sequence_parallel_size (" + std::to_string(config_.sequence_parallel_size) + ")");
        }

        if (config_.reduce_scatter_output) {
            auto dtype = detail::to_nccl_dtype(float {});
            // Comm-error layer routing (see gather_kv).
            detail::checked_collective(
                "SequenceParallelAttention::scatter_output",
                "ReduceScatter",
                [&]() {
                    return detail::nccl_reduce_scatter<float>(
                        full_output.data(), local_output.data(), local_count, dtype, ncclSum, static_cast<ncclComm_t>(config_.comm), stream.get());
                },
                config_.comm,
                config_.nccl_context);
            CUDA_CHECK(cudaGetLastError());
        } else {
            if (config_.rank < 0 || config_.rank >= config_.sequence_parallel_size) {
                throw std::out_of_range("SequenceParallelAttention::scatter_output: config.rank " + std::to_string(config_.rank) + " is outside [0, "
                                        + std::to_string(config_.sequence_parallel_size) + ")");
            }
            const size_t offset = static_cast<size_t>(config_.rank) * local_count;
            CUDA_CHECK(
                cudaMemcpyAsync(local_output.data(), static_cast<const float*>(full_output.data()) + offset, local_count * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
        }
#else
        (void)local_output;
        (void)full_output;
        (void)stream;
        throw std::runtime_error("SequenceParallelAttention::scatter_output: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                 + " requires NCCL, but this build has NOVA_NCCL_ENABLED=0");
#endif
    }

    inline void SequenceParallelAttention::all_reduce_sequence(memory::Buffer<float>& data, const Stream& stream) {
        if (!has_sequence_parallelism()) {
            return;
        }

        if (config_.comm == nullptr) {
            throw std::invalid_argument("SequenceParallelAttention::all_reduce_sequence: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                        + " requires a non-null communicator in config.comm");
        }
#if NOVA_NCCL_ENABLED
        detail::check_comm_healthy("SequenceParallelAttention::all_reduce_sequence", config_.comm, config_.nccl_context);
        detail::require_comm_size("SequenceParallelAttention::all_reduce_sequence", config_.comm, config_.sequence_parallel_size, config_.nccl_context);

        auto dtype = detail::to_nccl_dtype(float {});
        // Comm-error layer routing (see gather_kv for the rationale).
        detail::checked_collective(
            "SequenceParallelAttention::all_reduce_sequence",
            "AllReduce",
            [&]() { return detail::nccl_all_reduce<float>(data.data(), data.data(), data.size(), dtype, ncclSum, static_cast<ncclComm_t>(config_.comm), stream.get()); },
            config_.comm,
            config_.nccl_context);
        CUDA_CHECK(cudaGetLastError());
#else
        (void)data;
        (void)stream;
        throw std::runtime_error("SequenceParallelAttention::all_reduce_sequence: sequence_parallel_size=" + std::to_string(config_.sequence_parallel_size)
                                 + " requires NCCL, but this build has NOVA_NCCL_ENABLED=0");
#endif
    }

    inline RingSequenceParallelism::RingSequenceParallelism(const SequenceParallelConfig& config)
        : config_(config) {
        if (config_.world_size < 1 || config_.rank < 0 || config_.rank >= config_.world_size) {
            throw std::invalid_argument("RingSequenceParallelism: rank " + std::to_string(config_.rank) + " is outside world_size " + std::to_string(config_.world_size));
        }
        // A ring needs at least 2 ranks; smaller world_size leaves ranks at -1
        // (never used on the single-GPU fallback).
        prev_rank_ = -1;
        next_rank_ = -1;
        if (config_.world_size >= 2) {
            prev_rank_ = (config_.rank - 1 + config_.world_size) % config_.world_size;
            next_rank_ = (config_.rank + 1) % config_.world_size;
        }
    }

    inline RingSequenceParallelism::~RingSequenceParallelism() = default;

    inline void RingSequenceParallelism::send_recv_kv(float* send_k, float* send_v, float* recv_k, float* recv_v, size_t count, const Stream& stream) {
#if NOVA_NCCL_ENABLED
        // Send this rank's block to next_rank_ while receiving prev_rank_'s block.
        // The four P2P ops must be in one ncclGroupStart/End group; without group
        // semantics NCCL serializes them and the ring deadlocks.
        auto dtype = detail::to_nccl_dtype(float {});
        ncclComm_t comm = static_cast<ncclComm_t>(config_.comm);
        ncclGroupStart();
        const ncclResult_t r = ncclSend(send_k, count, dtype, next_rank_, comm, stream.get());
        const ncclResult_t r2 = ncclRecv(recv_k, count, dtype, prev_rank_, comm, stream.get());
        const ncclResult_t r3 = ncclSend(send_v, count, dtype, next_rank_, comm, stream.get());
        const ncclResult_t r4 = ncclRecv(recv_v, count, dtype, prev_rank_, comm, stream.get());
        // Per-op calls inside a group only validate and enqueue; transport errors
        // surface at ncclGroupEnd.
        const ncclResult_t group = ncclGroupEnd();
        if (r != ncclSuccess || r2 != ncclSuccess || r3 != ncclSuccess || r4 != ncclSuccess) {
            // Immediately rejected op = caller error; preserve per-op codes for
            // diagnosis but do not poison the context.
            throw std::runtime_error(
                "RingSequenceParallelism::send_recv_kv: NCCL send/recv rejected "
                "(ring KV exchange; send-K="
                + std::to_string(r) + " recv-K=" + std::to_string(r2) + " send-V=" + std::to_string(r3) + " recv-V=" + std::to_string(r4) + " group=" + std::to_string(group)
                + ")");
        }
        if (group != ncclSuccess) {
            // Enqueued exchange failed en-route: abort the comm and poison the
            // owning context so later collectives fail fast.
            cuda::nccl::poison_failed_comm(config_.comm, config_.nccl_context);
            throw std::runtime_error(
                "RingSequenceParallelism::send_recv_kv: NCCL ring KV group failed "
                "(comm aborted; group="
                + std::to_string(group) + ")");
        }
        CUDA_CHECK(cudaGetLastError());
#else
        (void)send_k;
        (void)send_v;
        (void)recv_k;
        (void)recv_v;
        (void)count;
        (void)stream;
        throw std::runtime_error("RingSequenceParallelism::send_recv_kv: NCCL is not enabled in this build (NOVA_NCCL_ENABLED=0)");
#endif
    }

    inline void RingSequenceParallelism::ring_attention(
        memory::Buffer<float>& query, memory::Buffer<float>& key, memory::Buffer<float>& value, memory::Buffer<float>& output, const Stream& stream) {
        const int hidden = config_.hidden_dim;
        if (hidden <= 0) {
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: config.hidden_dim must be "
                "> 0 to compute attention");
        }
        const size_t elems = query.size();
        if (elems % static_cast<size_t>(hidden) != 0 || key.size() != elems || value.size() != elems) {
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: query/key/value must have "
                "equal sizes divisible by config.hidden_dim");
        }
        // The ring must walk the full parallelism degree; a mismatch would silently
        // attend only a prefix of the sequence.
        const int sp = config_.world_size;
        if (sp < 1 || sp != config_.sequence_parallel_size) {
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: world_size and "
                "sequence_parallel_size must be equal and >= 1");
        }
        if (elems == 0) {
            if (sp == 1) {
                return;
            }
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: query/key/value must be "
                "non-empty for multi-GPU ring attention");
        }
        if (output.data() == query.data() || output.data() == key.data() || output.data() == value.data()) {
            throw std::invalid_argument("RingSequenceParallelism::ring_attention: output must not alias query, key or value");
        }
        const size_t local_seq_sz = elems / static_cast<size_t>(hidden);
        if (local_seq_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: local sequence size "
                "exceeds the supported int range");
        }
        const int local_seq = static_cast<int>(local_seq_sz);
        if (output.size() < elems) {
            output = memory::Buffer<float>(elems);
        }

        if (sp == 1) {
            memory::StreamBuffer<float> running_max(local_seq, stream.get());
            memory::StreamBuffer<float> running_l(local_seq, stream.get());
            const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(hidden));
            ring_attn_init(output.data(), running_max.data(), running_l.data(), local_seq, hidden, stream.get());
            ring_attn_block(query.data(), key.data(), value.data(), output.data(), running_max.data(), running_l.data(), local_seq, local_seq, hidden, inv_sqrt, stream.get());
            ring_attn_finalize(output.data(), running_l.data(), local_seq, hidden, stream.get());
            return;
        }

        if (config_.comm == nullptr) {
            throw std::invalid_argument(
                "RingSequenceParallelism::ring_attention: multi-GPU ring requires "
                "a live communicator (config.comm)");
        }
#if NOVA_NCCL_ENABLED
        // detail::check_comm_healthy exists only when NCCL is enabled.
        detail::check_comm_healthy("RingSequenceParallelism::ring_attention", config_.comm, config_.nccl_context);
        detail::require_comm_size("RingSequenceParallelism::ring_attention", config_.comm, sp, config_.nccl_context);
#else
        throw std::runtime_error("RingSequenceParallelism::ring_attention: multi-GPU ring requires NCCL, but this build has NOVA_NCCL_ENABLED=0");
#endif

        // Buffer geometry in size_t to avoid int overflow.
        const size_t block_elems = static_cast<size_t>(local_seq) * hidden;
        memory::StreamBuffer<float> running_max(local_seq, stream.get());
        memory::StreamBuffer<float> running_l(local_seq, stream.get());
        memory::StreamBuffer<float> cur_k(block_elems, stream.get());
        memory::StreamBuffer<float> cur_v(block_elems, stream.get());
        memory::StreamBuffer<float> nx_k(block_elems, stream.get());
        memory::StreamBuffer<float> nx_v(block_elems, stream.get());
        if (elems > 0) {
            CUDA_CHECK(cudaMemcpyAsync(cur_k.data(), key.data(), elems * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(cur_v.data(), value.data(), elems * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
        }

        const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(hidden));
        ring_attn_init(output.data(), running_max.data(), running_l.data(), local_seq, hidden, stream.get());

        for (int step = 0; step < sp; ++step) {
            ring_attn_block(query.data(), cur_k.data(), cur_v.data(), output.data(), running_max.data(), running_l.data(), local_seq, local_seq, hidden, inv_sqrt, stream.get());
            if (step < sp - 1) {
                send_recv_kv(cur_k.data(), cur_v.data(), nx_k.data(), nx_v.data(), elems, stream);
                std::swap(cur_k, nx_k);
                std::swap(cur_v, nx_v);
            }
        }
        ring_attn_finalize(output.data(), running_l.data(), local_seq, hidden, stream.get());
    }

}  // namespace cuda::distributed
