// Observation point for PROP-DEVICE-MESH-NO-TSAN-INIT-RACE.
//
// a02ac90906 made DeviceMesh::initialize() thread-safe. Before it, initialized_ was a plain bool:
// two threads calling initialize() concurrently both read false, both proceeded, and both wrote
// device_count_ and peer_capabilities_ with no synchronisation. The ordinary build shows nothing --
// every initializer computes the same topology and the last write wins with a plausible value, so
// the mesh still looks correct -- and property_fixes is not instrumented for it. The observation
// point is this ThreadSanitizer executable, which compiles src/cuda/mesh/device_mesh.cu's host side
// into itself (the translation unit has no kernels; the racing accesses are host memory). Linking
// the ordinary library would leave those accesses uninstrumented and report nothing. Eight threads
// call DeviceMesh::instance().initialize() from the same barrier so their checks overlap; on the
// pre-fix code ThreadSanitizer reports the races on device_count_ and peer_capabilities_ and the
// process exits 66, while the atomic check-and-set lets one thread initialize and the rest return.
// The property execs this probe and requires a clean exit.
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
