#include "cuda/observability/bandwidth_tracker.h"

#include <cuda_runtime.h>
#include <cmath>
#include "cuda/device/error.h"

namespace cuda::observability {

    namespace {

        /// Releases whatever measure_transfer() acquired, on any exit including throws.
        /// Each handle is assigned as soon as acquisition succeeds.
        struct TransferResources {
            void* device = nullptr;
            void* host = nullptr;
            cudaEvent_t start = nullptr;
            cudaEvent_t end = nullptr;

            TransferResources() = default;
            TransferResources(const TransferResources&) = delete;
            TransferResources& operator=(const TransferResources&) = delete;

            ~TransferResources() {
                if (start != nullptr) {
                    cudaEventDestroy(start);
                }
                if (end != nullptr) {
                    cudaEventDestroy(end);
                }
                if (device != nullptr) {
                    cudaFree(device);
                }
                if (host != nullptr) {
                    cudaFreeHost(host);
                }
            }
        };

    }  // namespace

    BandwidthResult BandwidthTracker::measure_transfer(MemoryTransferType type, uint64_t size_bytes, cudaStream_t stream) {
        BandwidthResult result {};
        result.type = type;
        result.bytes_transferred = size_bytes;
        if (size_bytes == 0) {
            return result;
        }

        TransferResources owned;
        void*& d_ptr = owned.device;
        void*& h_ptr = owned.host;

        if (type == MemoryTransferType::DeviceToDevice) {
            if (cudaMalloc(&d_ptr, size_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return result;
            }
        } else {
            if (cudaMallocHost(&h_ptr, size_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return result;
            }
            // Both directions need a device-side buffer as source or destination.
            if (cudaMalloc(&d_ptr, size_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return result;
            }
        }

        CUDA_CHECK(cudaEventCreate(&owned.start));
        CUDA_CHECK(cudaEventCreate(&owned.end));

        // Keep the optional D2D second buffer alive until after the end event and stream
        // synchronization, rather than relying on cudaFree's implicit synchronization.
        TransferResources second;
        CUDA_CHECK(cudaEventRecord(owned.start, stream));

        if (type == MemoryTransferType::HostToDevice) {
            CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_ptr, size_bytes, cudaMemcpyHostToDevice, stream));
        } else if (type == MemoryTransferType::DeviceToHost) {
            CUDA_CHECK(cudaMemcpyAsync(h_ptr, d_ptr, size_bytes, cudaMemcpyDeviceToHost, stream));
        } else {
            if (cudaMalloc(&second.device, size_bytes) != cudaSuccess) {
                // Clear the sticky error and return the default result without touching totals.
                (void)cudaGetLastError();
                return result;
            }
            CUDA_CHECK(cudaMemcpyAsync(second.device, d_ptr, size_bytes, cudaMemcpyDeviceToDevice, stream));
        }

        CUDA_CHECK(cudaEventRecord(owned.end, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        float elapsed_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, owned.start, owned.end));

        result.elapsed_ms = elapsed_ms;
        if (elapsed_ms > 0.0f && std::isfinite(elapsed_ms)) {
            result.bandwidth_gbps = (size_bytes * 1000.0) / (elapsed_ms * 1e9);
            total_time_ns_ += static_cast<uint64_t>(elapsed_ms * 1e6);
        } else {
            result.elapsed_ms = 0.0;
            result.bandwidth_gbps = 0.0;
        }

        total_bytes_transferred_ += size_bytes;

        return result;
    }

    BandwidthResult BandwidthTracker::measure_host_to_device(uint64_t size_bytes, cudaStream_t stream) {
        return measure_transfer(MemoryTransferType::HostToDevice, size_bytes, stream);
    }

    BandwidthResult BandwidthTracker::measure_device_to_host(uint64_t size_bytes, cudaStream_t stream) {
        return measure_transfer(MemoryTransferType::DeviceToHost, size_bytes, stream);
    }

    BandwidthResult BandwidthTracker::measure_device_to_device(uint64_t size_bytes, cudaStream_t stream) {
        return measure_transfer(MemoryTransferType::DeviceToDevice, size_bytes, stream);
    }

    DeviceMemoryBandwidth DeviceMemoryBandwidth::query(int device) {
        DeviceMemoryBandwidth result {};
        result.h2d_gbps = 0;
        result.d2h_gbps = 0;
        result.d2d_gbps = 0;

        int old_device = 0;
        CUDA_CHECK(cudaGetDevice(&old_device));
        if (cudaSetDevice(device) != cudaSuccess) {
            (void)cudaGetLastError();
            return result;
        }

        struct DeviceRestore {
            int previous;
            ~DeviceRestore() {
                if (cudaSetDevice(previous) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        } restore {old_device};

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return result;
        }
        int memory_clock_khz = 0;
        int memory_bus_width = 0;
        if (cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess
            || cudaDeviceGetAttribute(&memory_bus_width, cudaDevAttrGlobalMemoryBusWidth, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return result;
        }

        // Peak bandwidth = clock * bus width * 2 / 8; the factor of two is DDR.
        const double memory_clock_ghz = memory_clock_khz / 1e6;
        const double bus_width_bytes = memory_bus_width / 8.0;

        // Retain the hardware figures for the accessors below.
        result.memory_clock_ghz = memory_clock_ghz;
        result.memory_bus_width_bits_value = static_cast<double>(memory_bus_width);

        const double peak_bandwidth = memory_clock_ghz * bus_width_bytes * 2.0;

        // Achieving a fixed fraction of peak differs by direction: device-to-device
        // copies avoid the PCIe link entirely.
        result.h2d_gbps = peak_bandwidth * 0.9;
        result.d2h_gbps = peak_bandwidth * 0.9;
        result.d2d_gbps = peak_bandwidth * 0.95;

        return result;
    }

    double DeviceMemoryBandwidth::peak_memory_clock_gbps() const {
        return memory_clock_ghz;
    }

    double DeviceMemoryBandwidth::memory_bus_width_bits() const {
        return memory_bus_width_bits_value;
    }

    double DeviceMemoryBandwidth::theoretical_bandwidth_gbps() const {
        return d2d_gbps;
    }

}  // namespace cuda::observability
