/**
 * @file p2p_primitives.cpp
 * @brief P2P primitives implementation
 */

#include "cuda/pipeline/p2p_primitives.h"

#include "cuda/device/error.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuda::pipeline {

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

    }  // namespace

    P2PSendRecv::P2PSendRecv(int src_device, int dst_device)
        : src_device_(src_device),
          dst_device_(dst_device),
          peer_access_(false) {
        // Event creation and peer enabling act on the current device, so select
        // src_device_ first and restore the caller's device at the end.
        int previous_device = -1;
        const bool had_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        CUDA_CHECK(cudaSetDevice(src_device_));

        // Release acquired events if a later constructor step fails; the
        // destructor does not run when the constructor throws.
        CUDA_CHECK(cudaEventCreate(&send_event_));

        // send_event_ belongs to src_device_ and recv_event_ to dst_device_;
        // a cudaEvent_t must be used on the device that created it.
        auto release_events_and_rethrow = [this](cudaError_t err) {
            // send_event_ belongs to src_device_, the current device here.
            if (recv_event_) {
                cudaEventDestroy(recv_event_);
                recv_event_ = nullptr;
            }
            if (send_event_) {
                cudaEventDestroy(send_event_);
                send_event_ = nullptr;
            }
            // Thrown directly: CUDA_CHECK declares an inner `err` that shadows
            // this parameter.
            throw ::cuda::device::CudaException(err, __FILE__, __LINE__);
        };

        cudaError_t err = cudaSetDevice(dst_device_);
        if (err == cudaSuccess) {
            err = cudaEventCreate(&recv_event_);
        }
        if (err != cudaSuccess) {
            release_events_and_rethrow(err);
        }

        err = cudaSetDevice(src_device_);
        if (err != cudaSuccess) {
            release_events_and_rethrow(err);
        }

        int can_access = 0;
        const cudaError_t can_err = cudaDeviceCanAccessPeer(&can_access, src_device_, dst_device_);
        if (can_err != cudaSuccess) {
            // Unsupported pair: leave peer_access_ false rather than throwing.
            can_access = 0;
            (void)cudaGetLastError();
        }
        peer_access_ = (can_access != 0);

        if (peer_access_) {
            const cudaError_t enable_err = cudaDeviceEnablePeerAccess(dst_device_, 0);
            if (enable_err == cudaErrorPeerAccessAlreadyEnabled) {
                // Peer access already enabled is the desired state, not an error.
                (void)cudaGetLastError();
            } else if (enable_err != cudaSuccess) {
                peer_access_ = false;
                (void)cudaGetLastError();
            }
        }

        if (had_previous) {
            cudaSetDevice(previous_device);
        }
    }

    P2PSendRecv::~P2PSendRecv() {
        // Not using CUDA_CHECK: throwing from a noexcept destructor terminates.
        // Destroy each event on the device that created it, then restore the
        // caller's device.
        int previous_device = -1;
        const bool had_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        cudaSetDevice(src_device_);
        cudaEventDestroy(send_event_);
        cudaSetDevice(dst_device_);
        cudaEventDestroy(recv_event_);
        if (had_previous) {
            cudaSetDevice(previous_device);
        }
    }

    void P2PSendRecv::send_async(const void* data, size_t bytes, cudaStream_t stream) {
        // A send with no registered destination is a caller error.
        if (!peer_access_) {
            throw std::runtime_error("P2PSendRecv::send_async: no peer access between device " + std::to_string(src_device_) + " and " + std::to_string(dst_device_));
        }
        if (!recv_registered_) {
            throw std::runtime_error(
                "P2PSendRecv::send_async: no destination registered; call "
                "recv_async() with the destination buffer before sending");
        }
        // Enforce the receive buffer size recorded by recv_async(), including zero.
        if (bytes > bytes_) {
            throw std::runtime_error("P2PSendRecv::send_async: send size " + std::to_string(bytes) + " exceeds the registered receive buffer of " + std::to_string(bytes_)
                                     + " bytes");
        }
        if (bytes > 0 && dst_ptr_ == nullptr) {
            throw std::runtime_error("P2PSendRecv::send_async: registered destination is null");
        }

        DeviceRestore restore;
        CUDA_CHECK(cudaSetDevice(src_device_));
        if (bytes > 0) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst_ptr_, dst_device_, data, src_device_, bytes, stream));
        }
        CUDA_CHECK(cudaEventRecord(send_event_, stream));

        // Chain the destination stream to the source copy so recv_event_ completes
        // only after the peer copy issued by this send has completed.
        CUDA_CHECK(cudaSetDevice(dst_device_));
        CUDA_CHECK(cudaStreamWaitEvent(recv_stream_, send_event_, 0));
        CUDA_CHECK(cudaEventRecord(recv_event_, recv_stream_));
    }

    void P2PSendRecv::recv_async(void* data, size_t bytes, cudaStream_t stream) {
        if (!peer_access_) {
            throw std::runtime_error("P2PSendRecv::recv_async: no peer access between device " + std::to_string(src_device_) + " and " + std::to_string(dst_device_));
        }
        if (data == nullptr && bytes > 0) {
            throw std::runtime_error("P2PSendRecv::recv_async: null destination with non-zero size");
        }

        DeviceRestore restore;
        CUDA_CHECK(cudaSetDevice(dst_device_));
        CUDA_CHECK(cudaEventRecord(recv_event_, stream));

        dst_ptr_ = data;
        bytes_ = bytes;
        recv_stream_ = stream;
        recv_registered_ = true;
    }

    void P2PSendRecv::wait_send() {
        if (!peer_access_) {
            return;
        }
        DeviceRestore restore;
        CUDA_CHECK(cudaSetDevice(src_device_));
        CUDA_CHECK(cudaEventSynchronize(send_event_));
    }

    void P2PSendRecv::wait_recv() {
        if (!peer_access_) {
            return;
        }
        DeviceRestore restore;
        CUDA_CHECK(cudaSetDevice(dst_device_));
        CUDA_CHECK(cudaEventSynchronize(recv_event_));
    }

    bool P2PSendRecv::has_peer_access() const {
        return peer_access_;
    }

    int P2PSendRecv::src_device() const {
        return src_device_;
    }

    int P2PSendRecv::dst_device() const {
        return dst_device_;
    }

    std::vector<std::unique_ptr<P2PSendRecv>> create_p2p_connections(const ::cuda::mesh::DeviceMesh& mesh) {
        std::vector<std::unique_ptr<P2PSendRecv>> connections;

        int device_count = mesh.device_count();
        for (int i = 0; i < device_count; ++i) {
            for (int j = i + 1; j < device_count; ++j) {
                if (mesh.can_access_peer(i, j)) {
                    connections.push_back(std::make_unique<P2PSendRecv>(i, j));
                }
            }
        }

        return connections;
    }

}  // namespace cuda::pipeline
