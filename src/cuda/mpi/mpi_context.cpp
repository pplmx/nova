#include "cuda/mpi/mpi_context.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace cuda::mpi {

    namespace {
        std::mutex init_mutex;
    }

    namespace {

        /// MPI error string when MPI is enabled; otherwise a short message and code.
        std::string mpi_error_text(int error_code) {
#if NOVA_MPI_ENABLED
            char buffer[MPI_MAX_ERROR_STRING] = {};
            int length = 0;
            if (MPI_Error_string(error_code, buffer, &length) == MPI_SUCCESS && length > 0) {
                return std::string(buffer, static_cast<size_t>(length));
            }
            return "unknown MPI error";
#else
            (void)error_code;
            return "MPI support is not enabled in this build";
#endif
        }

    }  // namespace

    MpiException::MpiException(int error_code, const char* expr, const char* file, int line)
        : std::runtime_error("MPI error " + mpi_error_text(error_code) + " (" + std::to_string(error_code) + ") in " + std::string(expr) + " at " + std::string(file) + ":"
                             + std::to_string(line)),
          error_code_(error_code) {}

    MpiContext& MpiContext::instance() {
        static MpiContext ctx;
        return ctx;
    }

    MpiContext::~MpiContext() {
        if (initialized_) {
            finalize();
        }
    }

    void MpiContext::initialize(const MpiConfig& config) {
        std::lock_guard<std::mutex> lock(init_mutex);

        if (initialized_) {
            return;
        }

#if NOVA_MPI_ENABLED
        int provided;
        const int required = config.thread_level;

        MPI_CHECK(MPI_Init_thread(nullptr, nullptr, required, &provided));

        if (provided < required && config.debug) {
            std::fprintf(stderr, "MPI: Thread level %d not available, got %d\n", required, provided);
        }

        MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank_));
        MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size_));

        config_ = config;
        gather_hostnames();
#else
        (void)config;
        world_rank_ = 0;
        world_size_ = 1;
        local_rank_ = 0;
        local_size_ = 1;
        node_id_ = 0;
#endif

        initialized_ = true;
    }

    void MpiContext::initialize(int* argc, char*** argv, const MpiConfig& config) {
        std::lock_guard<std::mutex> lock(init_mutex);

        if (initialized_) {
            return;
        }

#if NOVA_MPI_ENABLED
        int provided;
        const int required = config.thread_level;

        MPI_CHECK(MPI_Init_thread(argc, argv, required, &provided));

        if (provided < required && config.debug) {
            std::fprintf(stderr, "MPI: Thread level %d not available, got %d\n", required, provided);
        }

        MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank_));
        MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size_));

        config_ = config;
        gather_hostnames();
#else
        (void)argc;
        (void)argv;
        (void)config;
        world_rank_ = 0;
        world_size_ = 1;
        local_rank_ = 0;
        local_size_ = 1;
        node_id_ = 0;
#endif

        initialized_ = true;
    }

    void MpiContext::finalize() {
        std::lock_guard<std::mutex> lock(init_mutex);

        if (!initialized_) {
            return;
        }

#if NOVA_MPI_ENABLED
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_CHECK(MPI_Finalize());
        }
#endif

        initialized_ = false;
        world_rank_ = 0;
        world_size_ = 1;
        local_rank_ = 0;
        local_size_ = 1;
        node_id_ = 0;
        hostname_.clear();
    }

    void MpiContext::gather_hostnames() {
#if NOVA_MPI_ENABLED
        char my_name[MPI_MAX_PROCESSOR_NAME] = {};
        int my_len = 0;
        MPI_CHECK(MPI_Get_processor_name(my_name, &my_len));
        if (my_len < 0) {
            my_len = 0;
        } else if (my_len > MPI_MAX_PROCESSOR_NAME) {
            my_len = MPI_MAX_PROCESSOR_NAME;
        }
        hostname_.assign(my_name, static_cast<size_t>(my_len));

        std::vector<int> recvcounts(static_cast<size_t>(world_size_), 0);
        MPI_CHECK(MPI_Allgather(&my_len, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, MPI_COMM_WORLD));

        std::vector<int> displs(static_cast<size_t>(world_size_), 0);
        int total = 0;
        for (int i = 0; i < world_size_; ++i) {
            displs[static_cast<size_t>(i)] = total;
            total += recvcounts[static_cast<size_t>(i)];
        }

        std::vector<char> all_names(static_cast<size_t>(total > 0 ? total : 1));
        MPI_CHECK(MPI_Allgatherv(my_name, my_len, MPI_CHAR, all_names.data(), recvcounts.data(), displs.data(), MPI_CHAR, MPI_COMM_WORLD));

        std::vector<std::string> names;
        names.reserve(static_cast<size_t>(world_size_));
        for (int i = 0; i < world_size_; ++i) {
            const int count = recvcounts[static_cast<size_t>(i)];
            if (count > 0) {
                names.emplace_back(all_names.data() + displs[static_cast<size_t>(i)], static_cast<size_t>(count));
            } else {
                names.emplace_back();
            }
        }

        std::map<std::string, int> node_ids;
        local_rank_ = 0;
        local_size_ = 0;
        node_id_ = 0;
        for (int i = 0; i < world_size_; ++i) {
            const std::string& name = names[static_cast<size_t>(i)];
            const auto it = node_ids.emplace(name, static_cast<int>(node_ids.size())).first;
            if (name == hostname_) {
                ++local_size_;
                if (i < world_rank_) {
                    ++local_rank_;
                }
                node_id_ = it->second;
            }
        }
        if (local_size_ == 0) {
            // Defensive: the local rank must appear in its own gathered table.
            local_size_ = 1;
            local_rank_ = 0;
        }
#endif
    }

    int MpiContext::get_local_device_id() const {
        // Always query visible device count: CUDA_VISIBLE_DEVICES may expose fewer
        // devices than the host has local ranks (or the variable may be empty).
        int device_count = 0;
        const cudaError_t status = cudaGetDeviceCount(&device_count);
        if (status != cudaSuccess || device_count <= 0) {
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
            }
            // Cannot determine device count: fall back to device 0 instead of
            // returning an out-of-range local_rank_ or dividing by zero.
            return 0;
        }
        return local_rank_ % device_count;
    }

    void validate_mpi_environment() {
#if NOVA_MPI_ENABLED
        int initialized = 0;
        int finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);

        if (finalized) {
            throw std::runtime_error("MPI already finalized before context creation");
        }

        if (!initialized) {
            throw std::runtime_error("MPI not initialized. Call MpiContext::initialize() first");
        }
#endif
    }

}  // namespace cuda::mpi
