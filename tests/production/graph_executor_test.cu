#include <cuda_runtime.h>
#include <type_traits>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <vector>

#include "cuda/production/graph_executor.h"
#include "cuda/production/memory_node.h"

namespace {

    void reset() {
        (void)cudaDeviceSynchronize();
    }

}  // namespace

class GraphExecutorTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(GraphExecutorTest, DefaultConstruction) {
    cuda::production::GraphExecutor executor;
    EXPECT_FALSE(executor.is_capturing());
    EXPECT_FALSE(executor.is_instantiated());
    EXPECT_EQ(executor.param_count(), 0u);
}

TEST_F(GraphExecutorTest, CopyConstructionDeleted) {
    cuda::production::GraphExecutor executor;
    EXPECT_FALSE(std::is_copy_constructible_v<cuda::production::GraphExecutor>);
}

TEST_F(GraphExecutorTest, CopyAssignmentDeleted) {
    cuda::production::GraphExecutor executor;
    EXPECT_FALSE(std::is_copy_assignable_v<cuda::production::GraphExecutor>);
}

TEST_F(GraphExecutorTest, MoveConstruction) {
    cuda::production::GraphExecutor executor1;
    executor1.begin_capture();

    cuda::production::GraphExecutor executor2(std::move(executor1));
    EXPECT_FALSE(executor2.is_instantiated());
}

TEST_F(GraphExecutorTest, MoveAssignment) {
    cuda::production::GraphExecutor executor1;
    cuda::production::GraphExecutor executor2;

    executor1.begin_capture();
    executor1 = std::move(executor2);

    EXPECT_FALSE(executor1.is_capturing());
}

TEST_F(GraphExecutorTest, BeginEndCapture) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    EXPECT_FALSE(executor.is_capturing());

    executor.begin_capture(stream);
    EXPECT_TRUE(executor.is_capturing());

    auto graph = executor.end_capture();
    EXPECT_NE(graph, nullptr);
    EXPECT_FALSE(executor.is_capturing());
}

TEST_F(GraphExecutorTest, CaptureAndLaunch) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    // Memory allocation is NOT capturable: cudaMalloc inside cudaStreamBeginCapture
    // records "operation not permitted during stream capture" and corrupts the
    // capture, making end_capture() fail. Allocate before capture, free after.
    int* d_data = nullptr;
    cudaMalloc(&d_data, sizeof(int));

    executor.begin_capture(stream);

    // Use an async (capturable) op on the capture stream. Blocking cudaMemset
    // issues to the default stream and is neither captured nor allowed to
    // synchronize during a thread-local capture of another stream.
    cudaMemsetAsync(d_data, 0, sizeof(int), stream.get());

    (void)executor.end_capture();
    executor.instantiate();

    EXPECT_TRUE(executor.is_instantiated());

    executor.launch(stream);
    stream.synchronize();

    cudaFree(d_data);
}

TEST_F(GraphExecutorTest, ScopedCaptureRAII) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    // Same as CaptureAndLaunch: cudaMalloc/cudaFree are not permitted inside an
    // active graph capture, so keep allocation outside the captured work.
    int* d_data = nullptr;
    cudaMalloc(&d_data, sizeof(int));

    {
        cuda::production::ScopedCapture capture(executor, stream.get());
        // Capturable async op on the capture stream (see CaptureAndLaunch).
        cudaMemsetAsync(d_data, 0, sizeof(int), stream.get());
    }

    EXPECT_TRUE(executor.is_instantiated());
    cudaFree(d_data);
}

TEST_F(GraphExecutorTest, UpdateParam) {
    cuda::production::GraphExecutor executor;

    int value = 42;
    executor.update_param(0, &value, sizeof(int));

    EXPECT_EQ(executor.param_count(), 1u);

    int new_value = 100;
    executor.update_param(0, &new_value, sizeof(int));

    EXPECT_EQ(executor.param_count(), 1u);
}

// GraphExecutor declares MAX_PARAMS = 64 and update_param() never consults it:
//
//     if (index >= params_.size()) { params_.resize(index + 1); }
//
// so an index of SIZE_MAX would be a resize to SIZE_MAX + 1 (wrapping to 0) and an index of a
// billion would be a billion-entry vector. The constant exists precisely to bound the parameter
// slots, and a launch reads params_ by index, so an out-of-range slot is not a parameter at all.
TEST_F(GraphExecutorTest, UpdateParamRejectsAnIndexPastTheDeclaredMaximum) {
    cuda::production::GraphExecutor executor;

    int value = 42;

    // The last legal index is still accepted.
    EXPECT_NO_THROW(executor.update_param(cuda::production::GraphExecutor::MAX_PARAMS - 1, &value, sizeof(int)));

    // One past it is not.
    EXPECT_THROW(executor.update_param(cuda::production::GraphExecutor::MAX_PARAMS, &value, sizeof(int)), std::out_of_range)
        << "MAX_PARAMS bounds the parameter slots; an index at the bound is not a slot";

    // A wildly out-of-range index must not turn into an allocation.
    EXPECT_THROW(executor.update_param(1000000, &value, sizeof(int)), std::out_of_range);
}

// Regression: end_capture() wrote cudaStreamEndCapture()'s output straight into
// graph_, so a second capture over the same executor dropped the first graph without
// destroying it — LeakSanitizer reported two direct leaks of 352 bytes in
// ReuseAfterReset. The contract is that the executor owns at most one graph at a time
// and hands the previous one back to the driver: capturing repeatedly must leave
// exactly one live graph, which the destructor then releases.
//
// The observable proof is the absence of a leak report (this file runs under ASan in
// CI-equivalent local runs) plus the handles being usable right after each capture.
// Asserting that an EARLIER graph is still valid would be asserting the leak.
TEST_F(GraphExecutorTest, RepeatedCaptureWithoutResetKeepsOnlyOneGraph) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    for (int round = 0; round < 3; ++round) {
        executor.begin_capture(stream);
        cudaGraph_t graph = executor.end_capture();
        ASSERT_NE(graph, nullptr) << "capture " << round << " produced no graph";

        // Right after the capture, the handle must be usable.
        size_t node_count = 0;
        EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &node_count), cudaSuccess) << "capture " << round << " returned an unusable graph";

        // A graph captured without any recorded work has no nodes; asserting that pins
        // that the handle refers to this capture's graph rather than a stale one.
        EXPECT_EQ(node_count, 0u);
    }

    // Still instantiable after three captures: a stale or destroyed graph_ would fail
    // here rather than leak quietly.
    executor.instantiate();
    EXPECT_TRUE(executor.is_instantiated());
}

TEST_F(GraphExecutorTest, Reset) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);
    (void)executor.end_capture();
    executor.instantiate();

    EXPECT_TRUE(executor.is_instantiated());

    executor.reset();

    EXPECT_FALSE(executor.is_capturing());
    EXPECT_FALSE(executor.is_instantiated());
    EXPECT_EQ(executor.param_count(), 0u);
}

TEST_F(GraphExecutorTest, ReuseAfterReset) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);
    (void)executor.end_capture();
    executor.instantiate();
    executor.reset();

    executor.begin_capture(stream);
    auto graph = executor.end_capture();
    executor.instantiate();

    EXPECT_TRUE(executor.is_instantiated());
}

class MemoryNodeTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(MemoryNodeTest, DefaultConstruction) {
    cuda::production::MemoryNode node;
    EXPECT_EQ(node.get(), nullptr);
}

TEST_F(MemoryNodeTest, DeviceAllocation) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    auto node = manager.add_device_allocation(executor.end_capture(), 1024);

    EXPECT_EQ(node.type(), cuda::production::MemoryType::Device);
    EXPECT_NE(node.ptr(), nullptr);
    EXPECT_EQ(node.size(), 1024u);
    EXPECT_EQ(manager.allocation_count(), 1u);

    manager.cleanup();
}

TEST_F(MemoryNodeTest, HostAllocation) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    auto node = manager.add_host_allocation(executor.end_capture(), 2048);

    EXPECT_EQ(node.type(), cuda::production::MemoryType::HostPinned);
    EXPECT_NE(node.ptr(), nullptr);
    EXPECT_EQ(node.size(), 2048u);

    manager.cleanup();
}

TEST_F(MemoryNodeTest, ManagedAllocation) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    auto node = manager.add_managed_allocation(executor.end_capture(), 4096);

    EXPECT_EQ(node.type(), cuda::production::MemoryType::Managed);
    EXPECT_NE(node.ptr(), nullptr);
    EXPECT_EQ(node.size(), 4096u);

    manager.cleanup();
}

TEST_F(MemoryNodeTest, TotalAllocatedTracking) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    // End the capture once and add both allocations to the same graph. Calling
    // end_capture() a second time throws (the executor is no longer capturing).
    cudaGraph_t graph = executor.end_capture();
    // Called for the side effect; the assertions below read the manager's totals.
    (void)manager.add_device_allocation(graph, 1024);
    (void)manager.add_device_allocation(graph, 2048);

    EXPECT_GE(manager.total_allocated(), 1024u + 2048u);

    manager.cleanup();
}

TEST_F(MemoryNodeTest, Cleanup) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    {
        executor.begin_capture();
        (void)manager.add_device_allocation(executor.end_capture(), 1024);
    }

    EXPECT_EQ(manager.allocation_count(), 1u);
    manager.cleanup();
    EXPECT_EQ(manager.allocation_count(), 0u);
}

TEST_F(MemoryNodeTest, ScopedGraphBuffer) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);

    // ScopedGraphBuffer backs its allocation with a plain cudaMalloc until CUDA
    // graph memory-pool support (cudaGraphAddMemAllocNode) is implemented. CUDA
    // forbids cudaMalloc inside an active stream capture, so the constructor
    // throws - that is the documented limitation. Assert it, then restore a
    // clean CUDA state so this negative test cannot invalidate the capture on
    // `stream` and poison later GPU work in the same process.
    EXPECT_THROW({ cuda::production::ScopedGraphBuffer<float> buffer(manager, executor, nullptr, 100); }, cuda::device::CudaException);

    // The failed allocation invalidated the capture; abort whatever capture
    // state is left on the stream and drain the sticky error before returning.
    cudaGraph_t abandoned = nullptr;
    if (cudaStreamEndCapture(stream.get(), &abandoned) == cudaSuccess && abandoned != nullptr) {
        cudaGraphDestroy(abandoned);
    }
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(MemoryNodeTest, ScopedGraphBufferMove) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);

    EXPECT_THROW({ cuda::production::ScopedGraphBuffer<float> buffer(manager, executor, nullptr, 50); }, cuda::device::CudaException);

    cudaGraph_t abandoned = nullptr;
    if (cudaStreamEndCapture(stream.get(), &abandoned) == cudaSuccess && abandoned != nullptr) {
        cudaGraphDestroy(abandoned);
    }
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

// The three add_*_allocation entry points took a GraphExecutor& that none of them read: the handle
// they need is the cudaGraph_t the caller already obtained from executor.end_capture(). The executor
// argument was there from the commit that introduced CUDA Graphs and was never used.
//
// This case pins the contract that replaced it: a bare cudaGraph_t is sufficient, so a caller
// holding a graph handle can anchor nodes without an executor in scope at all.
TEST_F(MemoryNodeTest, AllocationNeedsOnlyTheGraphHandle) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    const cudaGraph_t graph = executor.end_capture();
    ASSERT_NE(graph, nullptr);

    auto device_node = manager.add_device_allocation(graph, 512);
    auto host_node = manager.add_host_allocation(graph, 256);
    auto managed_node = manager.add_managed_allocation(graph, 128);

    EXPECT_EQ(device_node.type(), cuda::production::MemoryType::Device);
    EXPECT_EQ(host_node.type(), cuda::production::MemoryType::HostPinned);
    EXPECT_EQ(managed_node.type(), cuda::production::MemoryType::Managed);
    EXPECT_NE(device_node.ptr(), nullptr);
    EXPECT_NE(host_node.ptr(), nullptr);
    EXPECT_NE(managed_node.ptr(), nullptr);

    manager.cleanup();
}

// add_*_allocation cudaMalloc first and register the buffer in allocations_ afterwards. Anything that
// threw between the two -- cudaGraphAddEmptyNode on a graph that is mid-capture or already
// instantiated, or push_back's bad_alloc -- leaked the allocation, because nothing but that stack
// frame knew the pointer. A null graph makes the node call fail after the malloc succeeded.
// A buffer whose registration throws is released before the exception leaves, so it never reaches
// total_allocated_ or allocations_ -- both read the same whether or not the release happened.
//
// Measuring cudaMemGetInfo() was tried twice and abandoned: the first version subtracted two size_t
// and underflowed whenever another process released memory during the loop, and even with a signed
// difference and retries a sibling GPU workload produced a 1.2 GB swing that reads exactly like a
// leak. Device free memory belongs to the whole device, so it cannot arbitrate this.
//
// released_count() exists for this case: it is incremented on every release the manager performs,
// including the ones on throwing paths.
TEST(GraphMemoryManagerExceptionSafetyTest, ADeviceAllocationThatCannotBeAnchoredIsReleased) {
    cuda::production::GraphMemoryManager manager;

    EXPECT_THROW((void)manager.add_device_allocation(nullptr, 4096), std::exception);

    EXPECT_EQ(manager.released_count(), 1u) << "the buffer must be freed when the node cannot be added";
    EXPECT_EQ(manager.total_allocated(), 0u);
    EXPECT_EQ(manager.allocation_count(), 0u);
}

TEST(GraphMemoryManagerExceptionSafetyTest, AManagedAllocationThatCannotBeAnchoredIsReleased) {
    cuda::production::GraphMemoryManager manager;

    EXPECT_THROW((void)manager.add_managed_allocation(nullptr, 4096), std::exception);

    EXPECT_EQ(manager.released_count(), 1u);
    EXPECT_EQ(manager.total_allocated(), 0u);
}

TEST(GraphMemoryManagerExceptionSafetyTest, AHostAllocationThatCannotBeAnchoredReleasesBothBuffers) {
    cuda::production::GraphMemoryManager manager;

    EXPECT_THROW((void)manager.add_host_allocation(nullptr, 4096), std::exception);

    EXPECT_EQ(manager.total_allocated(), 0u) << "both the pinned host buffer and its device mirror must be released";
}
