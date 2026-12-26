/**
 * @file nccl_context.cpp
 * @brief NcclContext implementation
 *
 * Provides NCCL communicator management with dependency injection; per-device
 * communicators are cached and reused.
 */

#include "cuda/nccl/nccl_context.h"
#include <iterator>
#include "cuda/nccl/nccl_recovery.h"
#include "cuda/testing/test_isolation.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

namespace cuda::nccl {

    // ============================================================================
    // NcclException Implementation
    // ============================================================================

    std::string NcclException::format_message(const char* msg, const char* expr, const char* file, int line) {
        return std::string(file) + ":" + std::to_string(line) + " - NCCL error: " + msg + "\n  Expression: " + expr;
    }

    // ============================================================================
    // NcclContext Implementation
    // ============================================================================

    NcclContext& NcclContext::instance() {
        // Intentionally leaked: a static destructor would tear down CUDA streams
        // and NCCL communicators during process shutdown, which can fault inside
        // the driver. Callers release resources explicitly via destroy().
        static NcclContext* ctx = new NcclContext();
        return *ctx;
    }

    NcclContext::NcclContext(const NcclContextConfig& config) {
        initialize(config);
    }

    NcclContext::NcclContext(NcclContext&& other) noexcept
        : device_count_(other.device_count_),
          communicators_(std::move(other.communicators_)),
          streams_(std::move(other.streams_)),
          device_ids_(std::move(other.device_ids_)),
          initialized_(other.initialized_),
          broken_(other.broken_.load(std::memory_order_acquire)),
          timeout_ms_(other.timeout_ms_.load(std::memory_order_relaxed)),
          debug_(other.debug_.load(std::memory_order_relaxed)) {
        other.initialized_ = false;
        other.device_count_ = 0;
        other.broken_.store(false, std::memory_order_release);
        other.timeout_ms_.store(30000, std::memory_order_relaxed);
        other.debug_.store(false, std::memory_order_relaxed);
    }

    NcclContext& NcclContext::operator=(NcclContext&& other) noexcept {
        if (this != &other) {
            destroy();
            device_count_ = other.device_count_;
            communicators_ = std::move(other.communicators_);
            streams_ = std::move(other.streams_);
            device_ids_ = std::move(other.device_ids_);
            initialized_ = other.initialized_;
            broken_.store(other.broken_.load(std::memory_order_acquire), std::memory_order_release);
            timeout_ms_.store(other.timeout_ms_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            debug_.store(other.debug_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            other.initialized_ = false;
            other.device_count_ = 0;
            other.broken_.store(false, std::memory_order_release);
            other.timeout_ms_.store(30000, std::memory_order_relaxed);
            other.debug_.store(false, std::memory_order_relaxed);
        }
        return *this;
    }

    NcclContext::~NcclContext() {
        destroy();
    }

    namespace {

        /// Restores the caller's device on scope exit, including exceptional exits.
        class DeviceRestore {
        public:
            DeviceRestore()
                : had_previous_(cudaGetDevice(&previous_) == cudaSuccess) {}

            ~DeviceRestore() {
                if (had_previous_) {
                    (void)cudaSetDevice(previous_);
                }
            }

            DeviceRestore(const DeviceRestore&) = delete;
            DeviceRestore& operator=(const DeviceRestore&) = delete;

        private:
            int previous_ = -1;
            bool had_previous_ = false;
        };

        /// Resets the singleton when the test harness resets the CUDA context so
        /// initialize() rebuilds streams and communicators on the new context.
        struct NcclContextRegistration {
            NcclContextRegistration() {
                cuda::testing::register_singleton_resetter("NcclContext", [] { NcclContext::instance().destroy(); });
            }
        } g_nccl_context_registration;

    }  // namespace

    void NcclContext::initialize() {
        initialize(NcclContextConfig {});
    }

    void NcclContext::initialize(const NcclContextConfig& config) {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (initialized_) {
            return;  // Idempotent
        }
        if (config.timeout_ms <= 0) {
            throw std::invalid_argument("NcclContextConfig::timeout_ms must be positive");
        }

        timeout_ms_.store(config.timeout_ms, std::memory_order_relaxed);
        debug_.store(config.debug, std::memory_order_relaxed);

        try {
            // Use provided device IDs or detect from mesh.
            if (!config.device_ids.empty()) {
                device_ids_ = config.device_ids;
                device_count_ = static_cast<int>(device_ids_.size());
            } else {
                initialize_from_mesh();
            }

            create_streams_and_comms();
        } catch (...) {
            cleanup();
            throw;
        }

        initialized_ = true;
        if (debug_.load(std::memory_order_relaxed)) {
            std::fprintf(stderr, "NcclContext: initialized %d device(s), timeout_ms=%d\n", device_count_, timeout_ms_.load(std::memory_order_relaxed));
        }
    }

    void NcclContext::initialize_from_mesh() {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();

        device_count_ = mesh.device_count();
        device_ids_.resize(device_count_);
        for (int i = 0; i < device_count_; ++i) {
            device_ids_[i] = i;
        }
    }

    void NcclContext::create_streams_and_comms() {
        DeviceRestore restore;
        int available_devices = 0;
        CUDA_CHECK(cudaGetDeviceCount(&available_devices));
        if (device_count_ <= 0 || device_ids_.size() != static_cast<size_t>(device_count_)) {
            throw std::invalid_argument("NcclContext: at least one device is required");
        }
        for (int i = 0; i < device_count_; ++i) {
            const int device = device_ids_[i];
            if (device < 0 || device >= available_devices) {
                throw std::invalid_argument("NcclContext: device id " + std::to_string(device) + " is outside visible device range [0, " + std::to_string(available_devices) + ")");
            }
            if (std::find(device_ids_.begin(), device_ids_.begin() + i, device) != device_ids_.begin() + i) {
                throw std::invalid_argument("NcclContext: duplicate device id " + std::to_string(device) + " in device_ids");
            }
        }
        streams_.resize(device_count_);
        communicators_.resize(device_count_);

        // One stream per device (sequential; cudaStreamCreate is thread-hostile).
        for (int i = 0; i < device_count_; ++i) {
            const int device = device_ids_[i];
            CUDA_CHECK(cudaSetDevice(device));
            CUDA_CHECK(cudaStreamCreate(&streams_[i]));
        }

#if NOVA_NCCL_ENABLED
        // Single-process multi-device initialization is the supported collective
        // bootstrap: it posts every rank's communicator init internally instead of
        // leaving this class joining rank threads that may be blocked behind another
        // rank's failed init.
        NCCL_CHECK(ncclCommInitAll(communicators_.data(), device_count_, device_ids_.data()));
#else
        // Without NCCL, communicators_ stays nullptr and NCCL paths are guarded out.
#endif
    }

    ncclComm_t NcclContext::current_comm() const {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (!initialized_) {
#if NOVA_NCCL_ENABLED
            throw NcclException("NcclContext not initialized", ncclInvalidArgument, "current_comm", __FILE__, __LINE__);
#else
            throw std::runtime_error("NcclContext not initialized");
#endif
        }

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));

        auto it = std::find(device_ids_.begin(), device_ids_.end(), device);
        if (it == device_ids_.end()) {
#if NOVA_NCCL_ENABLED
            throw NcclException("Device not in NCCL group", ncclInvalidArgument, "current_comm", __FILE__, __LINE__);
#else
            throw std::runtime_error("Device not in NCCL group");
#endif
        }

        return communicators_[std::distance(device_ids_.begin(), it)];
    }

    ncclComm_t NcclContext::get_comm(int device) const {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (!initialized_) {
#if NOVA_NCCL_ENABLED
            throw NcclException("NcclContext not initialized", ncclInvalidArgument, "get_comm", __FILE__, __LINE__);
#else
            throw std::runtime_error("NcclContext not initialized");
#endif
        }

        auto it = std::find(device_ids_.begin(), device_ids_.end(), device);
        if (it == device_ids_.end()) {
#if NOVA_NCCL_ENABLED
            throw NcclException("Device not in NCCL group", ncclInvalidArgument, "get_comm", __FILE__, __LINE__);
#else
            throw std::runtime_error("Device not in NCCL group");
#endif
        }

        return communicators_[std::distance(device_ids_.begin(), it)];
    }

    cudaStream_t NcclContext::get_stream(int device) const {
        std::lock_guard<std::mutex> lock(init_mutex_);

        auto it = std::find(device_ids_.begin(), device_ids_.end(), device);
        if (it == device_ids_.end()) {
#if NOVA_NCCL_ENABLED
            throw NcclException("Device not in NCCL group", ncclInvalidArgument, "get_stream", __FILE__, __LINE__);
#else
            throw std::runtime_error("Device not in NCCL group");
#endif
        }

        return streams_[std::distance(device_ids_.begin(), it)];
    }

    int NcclContext::rank_of_device(int device) const {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (!initialized_) {
#if NOVA_NCCL_ENABLED
            throw NcclException("NcclContext not initialized", ncclInvalidArgument, "rank_of_device", __FILE__, __LINE__);
#else
            throw std::runtime_error("NcclContext not initialized");
#endif
        }

        auto it = std::find(device_ids_.begin(), device_ids_.end(), device);
        if (it == device_ids_.end()) {
#if NOVA_NCCL_ENABLED
            throw NcclException("Device not in NCCL group", ncclInvalidArgument, "rank_of_device", __FILE__, __LINE__);
#else
            throw std::runtime_error("Device not in NCCL group");
#endif
        }

        return static_cast<int>(std::distance(device_ids_.begin(), it));
    }

    bool NcclContext::mark_comm_aborted(ncclComm_t comm) noexcept {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (comm == nullptr) {
            return false;
        }

        // Null the aborted communicator so destroy() never calls
        // ncclCommDestroy on it (UB) and mark the context broken.
        bool found = false;
        for (auto& c : communicators_) {
            if (c == comm) {
                c = nullptr;
                found = true;
            }
        }
        if (found) {
            broken_.store(true, std::memory_order_release);
        }
        return found;
    }

    bool comm_context_healthy(void* nccl_context) noexcept {
        // No wired owner: nothing to consult; the caller owns the comm lifecycle.
        if (nccl_context == nullptr) {
            return true;
        }
#if NOVA_NCCL_ENABLED
        return static_cast<NcclContext*>(nccl_context)->has_nccl();
#else
        // No-NCCL builds cannot run NCCL; report healthy so the caller's own
        // NCCL call fails fast.
        return true;
#endif
    }

    void poison_failed_comm(void* comm, void* nccl_context) noexcept {
        if (comm == nullptr) {
            return;
        }
#if NOVA_NCCL_ENABLED
        // Abort the comm first, then flag it dead on the owning context so
        // has_nccl() goes false. The abort is attempted even with a null owner.
        ncclCommAbort(static_cast<ncclComm_t>(comm));
        if (nccl_context != nullptr) {
            static_cast<NcclContext*>(nccl_context)->mark_comm_aborted(static_cast<ncclComm_t>(comm));
        }
#else
        (void)nccl_context;
#endif
    }

    void NcclContext::cleanup() {
        DeviceRestore restore;
        for (auto& stream : streams_) {
            if (stream != nullptr && stream != cudaStreamDefault) {
                (void)cudaStreamDestroy(stream);
            }
        }
        streams_.clear();

#if NOVA_NCCL_ENABLED
        // Aborted communicators were nulled by the error layer via mark_comm_aborted.
        for (auto& comm : communicators_) {
            if (comm != nullptr) {
                (void)ncclCommDestroy(comm);
            }
        }
#endif

        communicators_.clear();
        device_count_ = 0;
        device_ids_.clear();
        initialized_ = false;
        broken_.store(false, std::memory_order_release);
        timeout_ms_.store(30000, std::memory_order_relaxed);
        debug_.store(false, std::memory_order_relaxed);
    }

    void NcclContext::destroy() {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (!initialized_) {
            return;
        }
        cleanup();
    }

}  // namespace cuda::nccl
