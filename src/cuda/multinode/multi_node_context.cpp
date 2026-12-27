#include "cuda/multinode/multi_node_context.h"
#include "cuda/device/error.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace cuda::multinode {

    namespace {

#if NOVA_NCCL_ENABLED
        [[noreturn]] void throw_inter_node_unavailable(int num_nodes, int world_size, int local_size) {
            throw ::std::runtime_error("MultiNodeContext::initialize: inter-node NCCL communicator cannot be created for " + ::std::to_string(num_nodes)
                                       + " nodes (world_size=" + ::std::to_string(world_size) + ", local_size=" + ::std::to_string(local_size)
                                       + "); multi-node bootstrap requires an MPI environment, which is not available");
        }
#endif

        // Byte size of one element for ncclDataType_t, used by the null-comms
        // fallback. Switches on the names so values cannot drift apart.
        size_t nccl_type_size(int dtype) {
            switch (dtype) {
                case ::ncclInt8:   // 0
                case ::ncclUint8:  // 1
                    return 1;
                case ::ncclFloat16:   // 6
                case ::ncclBfloat16:  // 9
                    return 2;
                case ::ncclInt32:    // 2
                case ::ncclUint32:   // 3
                case ::ncclFloat32:  // 7
                    return 4;
                case ::ncclInt64:    // 4
                case ::ncclUint64:   // 5
                case ::ncclFloat64:  // 8
                    return 8;
                default:
                    // Unknown dtypes have no safe width to guess.
                    throw ::std::invalid_argument("all_reduce: unknown ncclDataType_t value " + ::std::to_string(dtype));
            }
        }

        /// Copies send into recv for the null-comms fallback, using memcpy for
        /// host or unregistered pointers and a D2D copy for device pointers.
        void copy_for_identity(void* recv_buf, const void* send_buf, size_t bytes) {
            cudaPointerAttributes recv_attr {};
            const bool recv_known = cudaPointerGetAttributes(&recv_attr, recv_buf) == cudaSuccess;
            if (!recv_known || recv_attr.type == cudaMemoryTypeUnregistered || recv_attr.type == cudaMemoryTypeHost) {
                (void)cudaGetLastError();  // cudaPointerGetAttributes sets an error for unknown pointers
                std::memcpy(recv_buf, send_buf, bytes);
                return;
            }
            CUDA_CHECK(cudaMemcpy(recv_buf, send_buf, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }

        void identity_all_reduce(const void* send_buf, void* recv_buf, size_t count, int dtype) {
            if (count == 0 || send_buf == recv_buf) {
                return;
            }
            const size_t element_size = nccl_type_size(dtype);
            if (element_size == 0 || count > std::numeric_limits<size_t>::max() / element_size) {
                throw std::invalid_argument("HierarchicalAllReduce::all_reduce: count " + std::to_string(count) + " overflows the byte count for dtype " + std::to_string(dtype));
            }
            if (send_buf == nullptr || recv_buf == nullptr) {
                throw std::invalid_argument("HierarchicalAllReduce::all_reduce: send and receive buffers must not be null");
            }
            copy_for_identity(recv_buf, send_buf, count * element_size);
        }

    }  // namespace

    MultiNodeContext& MultiNodeContext::get_instance() {
        static MultiNodeContext* instance = new MultiNodeContext();
        return *instance;
    }

    MultiNodeContext::~MultiNodeContext() {
        shutdown();
    }

    void MultiNodeContext::initialize(const NodeConfig& config) {
        if (initialized_) {
            return;
        }

        // local_size divides world_size, so zero would cause integer division by
        // zero (SIGFPE); validate here.
        if (config.local_size <= 0) {
            throw std::invalid_argument("MultiNodeContext::initialize: local_size must be positive (it divides world_size to yield the node count)");
        }
        if (config.world_size <= 0) {
            throw std::invalid_argument("MultiNodeContext::initialize: world_size must be positive");
        }
        if (config.local_size > config.world_size) {
            // num_nodes_ would truncate to 0, which reads as "no nodes" while the context is
            // initialized and claiming a world size.
            throw std::invalid_argument("MultiNodeContext::initialize: local_size (" + std::to_string(config.local_size) + ") exceeds world_size ("
                                        + std::to_string(config.world_size) + ")");
        }
        if (config.world_size % config.local_size != 0) {
            throw std::invalid_argument("MultiNodeContext::initialize: world_size (" + std::to_string(config.world_size) + ") must be divisible by local_size ("
                                        + std::to_string(config.local_size) + ")");
        }
        if (config.world_rank < 0 || config.world_rank >= config.world_size) {
            throw std::invalid_argument("MultiNodeContext::initialize: world_rank " + std::to_string(config.world_rank) + " is outside [0, " + std::to_string(config.world_size)
                                        + ")");
        }
        if (config.local_rank < 0 || config.local_rank >= config.local_size) {
            throw std::invalid_argument("MultiNodeContext::initialize: local_rank " + std::to_string(config.local_rank) + " is outside [0, " + std::to_string(config.local_size)
                                        + ")");
        }

        const int requested_nodes = config.world_size / config.local_size;
#if NOVA_NCCL_ENABLED
        if (requested_nodes > 1) {
            throw_inter_node_unavailable(requested_nodes, config.world_size, config.local_size);
        }
#endif

        global_rank_ = config.world_rank;
        global_size_ = config.world_size;
        local_rank_ = config.local_rank;
        local_size_ = config.local_size;
        node_id_ = config.node_id;
        num_nodes_ = requested_nodes;

#if !NOVA_NCCL_ENABLED
        // Without NCCL a multi-node request degrades to single-node mode; do not
        // fail just because local_rank names a device absent from this host.
        if (requested_nodes > 1) {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
                (void)cudaGetLastError();
                device_count = 0;
            }
            if (device_count > 0 && local_rank_ >= device_count) {
                local_rank_ = 0;
            }
        }
#endif

        CUDA_CHECK(cudaSetDevice(local_rank_));

        // shutdown() returns early unless initialized_, so release partial
        // acquisitions on a failed initialize().
        auto release_streams = [this] {
            if (local_stream_) {
                cudaStreamDestroy(local_stream_);
                local_stream_ = nullptr;
            }
            if (global_stream_) {
                cudaStreamDestroy(global_stream_);
                global_stream_ = nullptr;
            }
        };

        cudaError_t stream_err = cudaStreamCreate(&global_stream_);
        if (stream_err == cudaSuccess) {
            stream_err = cudaStreamCreate(&local_stream_);
        }
        if (stream_err != cudaSuccess) {
            release_streams();
            CUDA_CHECK(stream_err);
        }

#if NOVA_NCCL_ENABLED
        try {
            initialize_intra_node_comm();
            initialize_inter_node_comm();
        } catch (...) {
            release_streams();
            if (owns_global_comm_ && global_comm_ != nullptr) {
                (void)ncclCommDestroy(global_comm_);
            }
            global_comm_ = nullptr;
            local_comm_ = nullptr;
            owns_global_comm_ = false;
            global_rank_ = 0;
            global_size_ = 1;
            local_rank_ = 0;
            local_size_ = 1;
            num_nodes_ = 1;
            node_id_ = 0;
            throw;
        }
#else
        if (config.world_size > 1) {
            std::fprintf(stderr,
                         "Warning: Multi-node requested but NCCL not available. "
                         "Falling back to single-node mode.\n");
            global_size_ = 1;
            num_nodes_ = 1;
        }
#endif

        initialized_ = true;
    }

    void MultiNodeContext::initialize_intra_node_comm() {
#if NOVA_NCCL_ENABLED
        auto& nccl = cuda::nccl::NcclContext::instance();
        if (!nccl.initialized()) {
            nccl.initialize();
        }
        local_comm_ = nccl.get_comm(local_rank_);
#endif
    }

    void MultiNodeContext::initialize_inter_node_comm() {
#if NOVA_NCCL_ENABLED
        if (num_nodes_ > 1) {
            throw_inter_node_unavailable(num_nodes_, global_size_, local_size_);
        }
        if (global_size_ > 1) {
            if (local_comm_ == nullptr) {
                throw std::runtime_error("MultiNodeContext::initialize: single-node global communicator requires an initialized local NCCL communicator");
            }
            // Every rank is on this node, so the intra-node communicator spans the whole group.
            global_comm_ = local_comm_;
            owns_global_comm_ = false;
        }
#else
        (void)global_rank_;
#endif
    }

    void MultiNodeContext::shutdown() {
        if (!initialized_) {
            return;
        }

#if NOVA_NCCL_ENABLED
        if (global_comm_ != nullptr && owns_global_comm_) {
            ncclCommDestroy(global_comm_);
        }
#endif
        global_comm_ = nullptr;
        local_comm_ = nullptr;
        owns_global_comm_ = false;

        if (global_stream_) {
            cudaStreamDestroy(global_stream_);
            global_stream_ = nullptr;
        }
        if (local_stream_) {
            cudaStreamDestroy(local_stream_);
            local_stream_ = nullptr;
        }

        global_rank_ = 0;
        global_size_ = 1;
        local_rank_ = 0;
        local_size_ = 1;
        num_nodes_ = 1;
        node_id_ = 0;
        initialized_ = false;
    }

    HierarchicalAllReduce::HierarchicalAllReduce(void* local_comm, void* global_comm, cudaStream_t local_stream, cudaStream_t global_stream)
        : local_comm_(local_comm),
          global_comm_(global_comm),
          local_stream_(local_stream),
          global_stream_(global_stream) {}

    void HierarchicalAllReduce::all_reduce(const void* send_buf, void* recv_buf, size_t count, int dtype, int op) {
        if (count == 0) {
            return;
        }
        const size_t element_size = nccl_type_size(dtype);
        if (count > std::numeric_limits<size_t>::max() / element_size) {
            throw std::invalid_argument("HierarchicalAllReduce::all_reduce: count " + std::to_string(count) + " overflows the byte count for dtype " + std::to_string(dtype));
        }
        if (send_buf == nullptr || recv_buf == nullptr) {
            throw std::invalid_argument("HierarchicalAllReduce::all_reduce: send and receive buffers must not be null");
        }
#if NOVA_NCCL_ENABLED
        if (local_comm_ || global_comm_) {
            // Distinct comms contract: local_comm reduces within a node, then global_comm
            // reduces the same local-rank slots across nodes. This requires every rank to
            // participate in both collectives; see the header contract.
            const bool has_both_distinct = local_comm_ && global_comm_ && local_comm_ != global_comm_;
            void* first_comm = local_comm_ ? local_comm_ : global_comm_;
            cudaStream_t first_stream = local_comm_ ? local_stream_ : global_stream_;
            NCCL_CHECK(
                ncclAllReduce(send_buf, recv_buf, count, static_cast<ncclDataType_t>(dtype), static_cast<ncclRedOp_t>(op), static_cast<ncclComm_t>(first_comm), first_stream));
            CUDA_CHECK(cudaStreamSynchronize(first_stream));
            if (has_both_distinct) {
                NCCL_CHECK(ncclAllReduce(
                    recv_buf, recv_buf, count, static_cast<ncclDataType_t>(dtype), static_cast<ncclRedOp_t>(op), static_cast<ncclComm_t>(global_comm_), global_stream_));
                CUDA_CHECK(cudaStreamSynchronize(global_stream_));
            }
            return;
        }
        // Null comms (e.g. single-rank or test stubs): all_reduce is the identity,
        // so fall back to a local copy of the correct element count.
        identity_all_reduce(send_buf, recv_buf, count, dtype);
#else
        identity_all_reduce(send_buf, recv_buf, count, dtype);
        (void)op;
#endif
    }

    void HierarchicalAllReduce::synchronize() {
#if NOVA_NCCL_ENABLED
        if (local_stream_) {
            CUDA_CHECK(cudaStreamSynchronize(local_stream_));
        }
        if (global_stream_ && global_stream_ != local_stream_) {
            CUDA_CHECK(cudaStreamSynchronize(global_stream_));
        }
#endif
    }

    HierarchicalBarrier::HierarchicalBarrier(void* local_comm, void* global_comm, cudaStream_t stream)
        : local_comm_(local_comm),
          global_comm_(global_comm),
          stream_(stream) {}

    void HierarchicalBarrier::wait() {
#if NOVA_NCCL_ENABLED
        if (stream_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        if (local_comm_ == nullptr && global_comm_ == nullptr) {
            return;
        }

        int previous_device = -1;
        CUDA_CHECK(cudaGetDevice(&previous_device));
        int stream_device = previous_device;
        if (stream_ != nullptr) {
            CUDA_CHECK(cudaStreamGetDevice(stream_, &stream_device));
        }
        struct DeviceRestore {
            int previous;
            bool active;
            ~DeviceRestore() {
                if (active && cudaSetDevice(previous) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        } restore {previous_device, stream_device != previous_device};
        if (stream_device != previous_device) {
            CUDA_CHECK(cudaSetDevice(stream_device));
        }

        // NCCL requires device memory; a host stack int is invalid here. Allocate on the
        // stream's device so a non-default stream cannot receive a cross-device pointer.
        void* dummy = nullptr;
        CUDA_CHECK(cudaMalloc(&dummy, sizeof(int)));
        struct FreeGuard {
            void* ptr;
            ~FreeGuard() {
                if (ptr != nullptr) {
                    (void)cudaFree(ptr);
                }
            }
        } guard {dummy};
        CUDA_CHECK(cudaMemsetAsync(dummy, 0, sizeof(int), stream_));
        if (local_comm_ != nullptr) {
            NCCL_CHECK(ncclAllReduce(dummy, dummy, 1, ncclInt, ncclMin, static_cast<ncclComm_t>(local_comm_), stream_));
        }
        if (global_comm_ != nullptr && global_comm_ != local_comm_) {
            NCCL_CHECK(ncclAllReduce(dummy, dummy, 1, ncclInt, ncclMin, static_cast<ncclComm_t>(global_comm_), stream_));
        }
        if (stream_ != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
#else
        if (stream_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
#endif
    }

    void HierarchicalBarrier::synchronize() {
#if NOVA_NCCL_ENABLED
        if (stream_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
#endif
    }

}  // namespace cuda::multinode
