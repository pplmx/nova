/**
 * @file device_mesh.cu
 * @brief DeviceMesh and PeerCapabilityMap implementation
 */

#include "cuda/mesh/device_mesh.h"
#include "cuda/device/error.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace cuda::mesh {

// Helper macro for CUDA error checking (without context overhead)
#define CUDA_CHECK_MESH(call)                                             \
    do {                                                                  \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess) {                                         \
            throw ::cuda::device::CudaException(err, __FILE__, __LINE__); \
        }                                                                 \
    } while (0)

    // ============================================================================
    // PeerCapabilityMap Implementation
    // ============================================================================

    void PeerCapabilityMap::initialize(int device_count) {
        if (device_count < 0) {
            throw std::invalid_argument("Device count must be non-negative");
        }

        matrix_.clear();
        matrix_.resize(device_count);

        for (int i = 0; i < device_count; ++i) {
            matrix_[i].resize(device_count, false);
            matrix_[i][i] = true;  // Self-access is always true
        }

        // Query peer access capabilities for all pairs
        for (int i = 0; i < device_count; ++i) {
            for (int j = 0; j < device_count; ++j) {
                if (i != j) {
                    int can_access = 0;
                    cudaError_t err = cudaDeviceCanAccessPeer(&can_access, i, j);
                    if (err == cudaSuccess) {
                        matrix_[i][j] = (can_access != 0);
                    } else {
                        // If query fails, assume no access and clear the sticky error.
                        matrix_[i][j] = false;
                        (void)cudaGetLastError();
                    }
                }
            }
        }
    }

    bool PeerCapabilityMap::can_access(int src, int dst) const {
        if (src < 0 || dst < 0 || src >= device_count() || dst >= device_count()) {
            return false;
        }
        return matrix_[src][dst];
    }

    // ===========================================================================
    // DeviceMesh Implementation
    // ===========================================================================

    DeviceMesh& DeviceMesh::instance() {
        static DeviceMesh instance;
        return instance;
    }

    DeviceMesh::DeviceMesh() = default;

    void DeviceMesh::ensure_initialized() const {
        std::call_once(init_flag_, [this]() {
            DeviceMesh* self = const_cast<DeviceMesh*>(this);
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                count = 0;
            }
            // Single-GPU or no-GPU setups still expose one logical entry so callers
            // get a real CUDA error downstream instead of an empty mesh.
            self->device_count_ = count > 0 ? count : 1;
            self->peer_capabilities_.initialize(self->device_count_);
        });
    }

    void DeviceMesh::initialize() {
        ensure_initialized();
    }

    std::vector<PeerInfo> DeviceMesh::get_mesh_devices() const {
        ensure_initialized();
        std::vector<PeerInfo> devices;
        devices.reserve(static_cast<size_t>(device_count_));

        for (int i = 0; i < device_count_; ++i) {
            PeerInfo info;
            info.device_id = i;

            cudaDeviceProp prop;
            cudaError_t err = cudaGetDeviceProperties(&prop, i);
            if (err == cudaSuccess) {
                info.global_memory_bytes = prop.totalGlobalMem;
                info.compute_capability_major = prop.major;
                info.compute_capability_minor = prop.minor;
                // snprintf avoids GCC truncation warnings that strncpy would trigger.
                std::snprintf(info.name, sizeof(info.name), "%s", prop.name);
            } else {
                // Fallback for failed queries
                info.global_memory_bytes = 0;
                info.compute_capability_major = 0;
                info.compute_capability_minor = 0;
                info.name[0] = '\0';
            }

            devices.push_back(info);
        }

        return devices;
    }

    bool DeviceMesh::can_access_peer(int src, int dst) const {
        ensure_initialized();
        if (src < 0 || dst < 0 || src >= device_count_ || dst >= device_count_) {
            return false;
        }
        if (src == dst) {
            return true;
        }

        // Use cached peer capability map
        return peer_capabilities_.can_access(src, dst);
    }

    // ============================================================================
    // ScopedDevice Implementation
    // ============================================================================

    ScopedDevice::ScopedDevice(int device)
        : saved_device_(-1),
          target_device_(device),
          valid_(false) {
        cudaError_t err = cudaGetDevice(&saved_device_);
        if (err != cudaSuccess) {
            saved_device_ = 0;  // Fallback
        }

        err = cudaSetDevice(device);
        if (err != cudaSuccess) {
            // Restore and throw
            cudaSetDevice(saved_device_);
            throw cuda::device::CudaException(err, __FILE__, __LINE__);
        }

        valid_ = true;
    }

    ScopedDevice::~ScopedDevice() {
        if (valid_ && saved_device_ >= 0) {
            cudaSetDevice(saved_device_);
        }
    }

}  // namespace cuda::mesh
