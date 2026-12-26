/**
 * @file pipeline_comm.cpp
 * @brief Pipeline communicator implementation
 */

#include "cuda/pipeline/pipeline_comm.h"
#include "cuda/device/error.h"

#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::pipeline {

#if NOVA_NCCL_ENABLED
    namespace {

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

        void destroy_comm_list(std::vector<ncclComm_t>& comms) noexcept {
            DeviceRestore restore;
            for (auto& comm : comms) {
                if (comm != nullptr) {
                    (void)ncclCommDestroy(comm);
                    comm = nullptr;
                }
            }
        }

        // Split every rank of the parent communicator so all ranks participate in the
        // collective split call. Context devices beyond the requested tp*dp lattice use
        // NCCL_SPLIT_NOCOLOR and are left out of the child lattice.
        void split_lattice_comms(const std::vector<int>& all_devices,
                                 const std::vector<ncclComm_t>& parents,
                                 size_t lattice_count,
                                 int tp_degree,
                                 int dp_degree,
                                 bool tp_pass,
                                 std::vector<ncclComm_t>& output) {
            output.assign(lattice_count, nullptr);
            std::vector<ncclComm_t> created(all_devices.size(), nullptr);
            std::vector<std::thread> threads;
            threads.reserve(all_devices.size());
            std::exception_ptr first_error;
            std::mutex error_mutex;

            for (size_t i = 0; i < all_devices.size(); ++i) {
                threads.emplace_back([&, i]() {
                    try {
                        CUDA_CHECK(cudaSetDevice(all_devices[i]));
                        int color = NCCL_SPLIT_NOCOLOR;
                        int key = 0;
                        if (i < lattice_count) {
                            const int position = static_cast<int>(i);
                            const int dp_rank = position / tp_degree;
                            const int tp_rank = position % tp_degree;
                            if (tp_pass) {
                                color = dp_rank;
                                key = tp_rank;
                            } else {
                                color = tp_rank;
                                key = dp_rank;
                            }
                        }
                        NCCL_CHECK(ncclCommSplit(parents[i], color, key, &created[i], nullptr));
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!first_error) {
                            first_error = std::current_exception();
                        }
                    }
                });
            }
            for (auto& thread : threads) {
                thread.join();
            }

            if (first_error) {
                destroy_comm_list(created);
                std::rethrow_exception(first_error);
            }

            std::vector<ncclComm_t> extra_comms;
            for (size_t i = 0; i < all_devices.size(); ++i) {
                if (i < lattice_count && created[i] == nullptr) {
                    destroy_comm_list(created);
                    destroy_comm_list(extra_comms);
                    throw std::runtime_error("PipelineCommunicators: ncclCommSplit returned null for lattice rank " + std::to_string(i));
                }
                if (i >= lattice_count && created[i] != nullptr) {
                    extra_comms.push_back(created[i]);
                }
            }
            destroy_comm_list(extra_comms);
            for (size_t i = 0; i < lattice_count; ++i) {
                output[i] = created[i];
            }
        }

    }  // namespace
#endif

    PipelineCommunicators::PipelineCommunicators(::cuda::nccl::NcclContext& ctx, int tp_degree, int dp_degree)
        : tp_degree_(tp_degree),
          dp_degree_(dp_degree),
          supports_split_(false) {
        // Reject non-positive degrees with a clear message.
        if (tp_degree_ <= 0 || dp_degree_ <= 0) {
            throw std::invalid_argument("PipelineCommunicators: tp_degree and dp_degree must be positive, got tp=" + std::to_string(tp_degree_)
                                        + " dp=" + std::to_string(dp_degree_));
        }
        const long long lattice_size = static_cast<long long>(tp_degree_) * static_cast<long long>(dp_degree_);
        if (lattice_size > static_cast<long long>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("PipelineCommunicators: tp_degree * dp_degree exceeds the supported int range");
        }

#if NOVA_NCCL_ENABLED
        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));

        if (lattice_size > device_count) {
            throw std::invalid_argument("PipelineCommunicators: tp*dp (" + std::to_string(lattice_size) + ") exceeds the " + std::to_string(device_count) + " available devices");
        }
        if (!ctx.has_nccl()) {
            throw std::runtime_error("PipelineCommunicators: NcclContext must be initialized with live NCCL communicators");
        }

        const std::vector<int> all_devices = ctx.device_ids();
        if (all_devices.size() < static_cast<size_t>(lattice_size)) {
            throw std::invalid_argument("PipelineCommunicators: NcclContext exposes " + std::to_string(all_devices.size()) + " devices, fewer than tp*dp ("
                                        + std::to_string(lattice_size) + ")");
        }

        std::vector<ncclComm_t> parents(all_devices.size(), nullptr);
        for (size_t i = 0; i < all_devices.size(); ++i) {
            parents[i] = ctx.get_comm(all_devices[i]);
        }

        const size_t lattice_count = static_cast<size_t>(lattice_size);
        device_ids_.assign(all_devices.begin(), all_devices.begin() + static_cast<std::ptrdiff_t>(lattice_count));
        try {
            split_lattice_comms(all_devices, parents, lattice_count, tp_degree_, dp_degree_, true, tp_comms_);
            split_lattice_comms(all_devices, parents, lattice_count, tp_degree_, dp_degree_, false, dp_comms_);
        } catch (...) {
            destroy_comm_list(tp_comms_);
            destroy_comm_list(dp_comms_);
            throw;
        }
        supports_split_ = true;
#else
        // No NCCL: report that splitting is unsupported.
        (void)ctx;
        supports_split_ = false;
#endif
    }

    PipelineCommunicators::~PipelineCommunicators() {
#if NOVA_NCCL_ENABLED
        destroy_comm_list(tp_comms_);
        destroy_comm_list(dp_comms_);
#endif
    }

    ncclComm_t PipelineCommunicators::get_tp_comm(int tp_rank) const {
        // Compatibility accessor: DP group 0's TP ranks.
        if (tp_rank >= 0 && tp_rank < tp_degree_ && static_cast<size_t>(tp_rank) < tp_comms_.size()) {
            return tp_comms_[static_cast<size_t>(tp_rank)];
        }
        return nullptr;
    }

    ncclComm_t PipelineCommunicators::get_dp_comm(int dp_rank) const {
        // Compatibility accessor: TP column 0's DP ranks.
        if (dp_rank >= 0 && dp_rank < dp_degree_) {
            const size_t index = static_cast<size_t>(dp_rank) * static_cast<size_t>(tp_degree_);
            if (index < dp_comms_.size()) {
                return dp_comms_[index];
            }
        }
        return nullptr;
    }

    ncclComm_t PipelineCommunicators::get_tp_comm_for_device(int device) const {
        for (size_t i = 0; i < device_ids_.size(); ++i) {
            if (device_ids_[i] == device && i < tp_comms_.size()) {
                return tp_comms_[i];
            }
        }
        return nullptr;
    }

    ncclComm_t PipelineCommunicators::get_dp_comm_for_device(int device) const {
        for (size_t i = 0; i < device_ids_.size(); ++i) {
            if (device_ids_[i] == device && i < dp_comms_.size()) {
                return dp_comms_[i];
            }
        }
        return nullptr;
    }

    int PipelineCommunicators::total_devices() const {
        return tp_degree_ * dp_degree_;
    }

    int PipelineCommunicators::tp_degree() const {
        return tp_degree_;
    }

    int PipelineCommunicators::dp_degree() const {
        return dp_degree_;
    }

    bool PipelineCommunicators::supports_split() const {
        return supports_split_;
    }

}  // namespace cuda::pipeline
