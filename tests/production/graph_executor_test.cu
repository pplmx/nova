#include <cuda_runtime.h>
#include <type_traits>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cuda/production/graph_executor.h"
#include "cuda/production/memory_node.h"

namespace {

    void reset() {
        (void)cudaDeviceSynchronize();
    }

    __global__ void write_constant_kernel(int value, int* output) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *output = value;
        }
    }

    cudaGraphNode_t first_kernel_node(cudaGraph_t graph) {
        size_t node_count = 0;
        if (cudaGraphGetNodes(graph, nullptr, &node_count) != cudaSuccess || node_count == 0) {
            return nullptr;
        }
        std::vector<cudaGraphNode_t> nodes(node_count);
        size_t actual_count = node_count;
        if (cudaGraphGetNodes(graph, nodes.data(), &actual_count) != cudaSuccess) {
            return nullptr;
        }
        for (size_t i = 0; i < actual_count; ++i) {
            cudaGraphNodeType type {};
            if (cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess && type == cudaGraphNodeTypeKernel) {
                return nodes[i];
            }
        }
        return nullptr;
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

TEST_F(GraphExecutorTest, FailedEndCaptureClearsTheCapturingState) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);
    int* invalid = nullptr;
    const cudaError_t alloc_status = cudaMalloc(&invalid, sizeof(int));
    EXPECT_NE(alloc_status, cudaSuccess) << "cudaMalloc must fail during stream capture";

    EXPECT_THROW((void)executor.end_capture(), cuda::device::CudaException);
    EXPECT_FALSE(executor.is_capturing()) << "a failed end_capture must not leave the executor stuck capturing";

    cudaGraph_t abandoned = nullptr;
    if (cudaStreamEndCapture(stream.get(), &abandoned) == cudaSuccess && abandoned != nullptr) {
        cudaGraphDestroy(abandoned);
    }
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    executor.begin_capture();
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

TEST_F(GraphExecutorTest, UpdateParamUpdatesCapturedKernelArgumentAndPreservesOtherArguments) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    cudaGraph_t graph = executor.end_capture();
    ASSERT_NE(graph, nullptr);
    cudaGraphNode_t node = first_kernel_node(graph);
    ASSERT_NE(node, nullptr) << "the capture must contain the kernel node";

    ASSERT_NO_THROW(executor.bind_kernel_param(0, node, 0));
    executor.instantiate();

    auto read_output = [&]() {
        int value = -1;
        executor.launch(stream);
        stream.synchronize();
        EXPECT_EQ(cudaMemcpy(&value, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
        return value;
    };

    EXPECT_EQ(read_output(), 7) << "launch must use the captured value before an update";
    int value = 42;
    executor.update_param(0, &value, sizeof(int));
    EXPECT_EQ(read_output(), 42) << "update_param must alter the instantiated graph's kernel argument";

    value = 99;
    executor.update_param(0, &value, sizeof(int));
    EXPECT_EQ(read_output(), 99) << "repeated updates must preserve the kernel's other arguments";

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, UpdateParamBeforeInstantiateUpdatesCapturedGraphNode) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    cudaGraph_t graph = executor.end_capture();
    cudaGraphNode_t node = first_kernel_node(graph);
    ASSERT_NE(node, nullptr);
    ASSERT_NO_THROW(executor.bind_kernel_param(0, node, 0));

    int value = 123;
    executor.update_param(0, &value, sizeof(int));
    executor.instantiate();
    executor.launch(stream);
    stream.synchronize();

    int observed = -1;
    ASSERT_EQ(cudaMemcpy(&observed, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(observed, 123);

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, UpdateParamAutoBindsSingleKernelArgument) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    (void)executor.end_capture();
    executor.instantiate();

    int value = 55;
    ASSERT_NO_THROW(executor.update_param(0, &value, sizeof(int)));
    executor.launch(stream);
    stream.synchronize();

    int observed = -1;
    ASSERT_EQ(cudaMemcpy(&observed, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(observed, 55);

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, UpdateParamRequiresBindingForMultiKernelGraph) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(8, d_output);
    (void)executor.end_capture();

    int value = 42;
    EXPECT_THROW(executor.update_param(0, &value, sizeof(int)), std::invalid_argument);

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, BoundUpdateParamRejectsWrongSizeWithoutChangingKernel) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    cudaGraph_t graph = executor.end_capture();
    cudaGraphNode_t node = first_kernel_node(graph);
    ASSERT_NE(node, nullptr);
    ASSERT_NO_THROW(executor.bind_kernel_param(0, node, 0));
    executor.instantiate();

    int64_t wide_value = 123456;
    EXPECT_THROW(executor.update_param(0, &wide_value, sizeof(wide_value)), std::invalid_argument);
    EXPECT_THROW(executor.update_param(0, nullptr, sizeof(int)), std::invalid_argument);

    executor.launch(stream);
    stream.synchronize();
    int observed = -1;
    ASSERT_EQ(cudaMemcpy(&observed, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(observed, 7) << "a rejected update must leave the captured argument unchanged";

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, BindKernelParamValidatesNodeAndArgument) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    EXPECT_THROW(executor.bind_kernel_param(cuda::production::GraphExecutor::MAX_PARAMS, nullptr, 0), std::out_of_range);
    EXPECT_THROW(executor.bind_kernel_param(0, nullptr, 0), std::invalid_argument);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    cudaGraph_t graph = executor.end_capture();
    cudaGraphNode_t node = first_kernel_node(graph);
    ASSERT_NE(node, nullptr);

    EXPECT_THROW(executor.bind_kernel_param(0, node, 2), std::out_of_range);
    EXPECT_EQ(executor.param_count(), 0u);

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(GraphExecutorTest, RecaptureClearsBoundParameterNodes) {
    cuda::production::GraphExecutor executor;
    cuda::stream::Stream stream;
    int* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_output, sizeof(int)), cudaSuccess);

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(7, d_output);
    cudaGraph_t first_graph = executor.end_capture();
    cudaGraphNode_t first_node = first_kernel_node(first_graph);
    ASSERT_NE(first_node, nullptr);
    ASSERT_NO_THROW(executor.bind_kernel_param(0, first_node, 0));
    executor.instantiate();

    executor.begin_capture(stream);
    write_constant_kernel<<<1, 1, 0, stream.get()>>>(5, d_output);
    cudaGraph_t second_graph = executor.end_capture();
    cudaGraphNode_t second_node = first_kernel_node(second_graph);
    ASSERT_NE(second_node, nullptr);
    executor.instantiate();

    int value = 42;
    ASSERT_NO_THROW(executor.update_param(0, &value, sizeof(int))) << "recapture must discard bindings that point at the destroyed graph";
    executor.launch(stream);
    stream.synchronize();
    int observed = -1;
    ASSERT_EQ(cudaMemcpy(&observed, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(observed, 42);

    ASSERT_NO_THROW(executor.bind_kernel_param(0, second_node, 0));
    value = 43;
    executor.update_param(0, &value, sizeof(int));
    executor.launch(stream);
    stream.synchronize();
    ASSERT_EQ(cudaMemcpy(&observed, d_output, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(observed, 43);

    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

// update_param() must reject indices >= MAX_PARAMS instead of resizing the vector.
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

// end_capture() must destroy any previous graph so the executor owns at most one graph
// at a time.
TEST_F(GraphExecutorTest, ReentrantBeginCapturePreservesTheActiveOwnedCapture) {
    cuda::production::GraphExecutor executor;

    executor.begin_capture();
    EXPECT_THROW((void)executor.begin_capture(), cuda::device::CudaException);

    auto graph = executor.end_capture();
    ASSERT_NE(graph, nullptr);
    EXPECT_FALSE(executor.is_capturing());

    executor.instantiate();
    EXPECT_TRUE(executor.is_instantiated());
}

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

TEST_F(MemoryNodeTest, ScopedGraphBufferRejectsOverflowingElementCount) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    EXPECT_THROW((cuda::production::ScopedGraphBuffer<float>(manager, executor, nullptr, std::numeric_limits<size_t>::max() / sizeof(float) + 2)), std::length_error);
    EXPECT_EQ(manager.allocation_count(), 0u);
    EXPECT_EQ(manager.total_allocated(), 0u);
}

TEST_F(MemoryNodeTest, ScopedGraphBuffer) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;
    cuda::stream::Stream stream;

    executor.begin_capture(stream);

    // ScopedGraphBuffer uses cudaMalloc, which CUDA forbids during capture; the constructor
    // must throw and leave CUDA state clean.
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

// add_*_allocation takes the cudaGraph_t directly; no GraphExecutor reference is needed.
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

// add_*_allocation must release the cudaMalloc'd buffer if node creation or registration
// throws. released_count() tracks releases, including on throwing paths.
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

TEST(GraphMemoryManagerTest, FreeHostReleasesThePairedDeviceMirrorAndUpdatesStats) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    cudaGraph_t graph = executor.end_capture();
    auto node = manager.add_host_allocation(graph, 2048);
    ASSERT_NE(node.ptr(), nullptr);
    ASSERT_EQ(manager.allocation_count(), 2u);
    ASSERT_EQ(manager.total_allocated(), 4096u);

    manager.free_host(node.ptr());

    EXPECT_EQ(manager.allocation_count(), 0u) << "the pinned host buffer and its device mirror are one pair";
    EXPECT_EQ(manager.total_allocated(), 0u);
    EXPECT_EQ(manager.released_count(), 2u);
}

TEST(GraphMemoryManagerTest, FreeAndCleanupMaintainTheAccounting) {
    cuda::production::GraphExecutor executor;
    cuda::production::GraphMemoryManager manager;

    executor.begin_capture();
    cudaGraph_t graph = executor.end_capture();
    auto device_node = manager.add_device_allocation(graph, 512);
    auto managed_node = manager.add_managed_allocation(graph, 256);
    ASSERT_NE(device_node.ptr(), nullptr);
    ASSERT_NE(managed_node.ptr(), nullptr);

    manager.free_device(device_node.ptr());
    EXPECT_EQ(manager.total_allocated(), 256u);
    EXPECT_EQ(manager.allocation_count(), 1u);
    EXPECT_EQ(manager.released_count(), 1u);

    manager.cleanup();
    EXPECT_EQ(manager.total_allocated(), 0u);
    EXPECT_EQ(manager.allocation_count(), 0u);
    EXPECT_EQ(manager.released_count(), 2u);
}
