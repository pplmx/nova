// Observation point for PROP-DEVICE-MESH-NO-TSAN-INIT-RACE.
// Eight threads call initialize() at a barrier; TSan reports races on device_count_/peer_capabilities_.
#include <cuda/mesh/device_mesh.h>

#include <barrier>
#include <thread>

namespace {

    constexpr int kInitializerThreads = 8;

}  // namespace

int main() {
    std::barrier rendezvous(kInitializerThreads);
    std::thread initializers[kInitializerThreads];
    for (auto& initializer : initializers) {
        initializer = std::thread([&rendezvous] {
            rendezvous.arrive_and_wait();
            cuda::mesh::DeviceMesh::instance().initialize();
        });
    }
    for (auto& initializer : initializers) {
        initializer.join();
    }

    // The mesh has to come out initialized, not merely survive: a no-op initialize() also produces
    // no race. Every machine this project runs on reports at least one device (the no-device case
    // is clamped to 1), so a non-positive count means the initialization did not happen.
    if (cuda::mesh::DeviceMesh::instance().device_count() <= 0) {
        return 1;
    }
    return 0;
}
