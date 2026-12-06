#include <gtest/gtest.h>
#include <stdexcept>
#include <new>
#include "cuda_alloc_injection.h"
#include <type_traits>
#include <utility>
#include <vector>
#include "cuda/graph/csr_graph.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

using cuda::memory::Buffer;
using namespace cuda::graph;

namespace {

    // Directed graph that distinguishes forward SpMV from its transpose:
    //   0 -> {1},  1 -> {2},  2 -> {},  3 -> {0, 1}
    // Forward  A*x:  y0=x1, y1=x2, y2=0, y3=x0+x1
    // Transpose:     y0=x3, y1=x0+x3, y2=x1, y3=0
    std::vector<std::vector<int>> directed_graph() {
        return {{1}, {2}, {}, {0, 1}};
    }

}  // namespace

class CSRGraphTest : public ::testing::Test {
protected:
    void SetUp() override {
        cudaError_t err = cudaSetDevice(0);
        if (err != cudaSuccess && err != cudaErrorNoDevice) {
            GTEST_SKIP() << "No CUDA device available";
        }
    }

    void TearDown() override {
        cudaDeviceSynchronize();
        cudaGetLastError();
    }

    std::vector<std::vector<int>> create_simple_graph() { return {{1, 2}, {0, 2}, {0, 1}, {}}; }
};

TEST_F(CSRGraphTest, CreateFromAdjacency) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    EXPECT_EQ(graph->vertices(), 4);
    EXPECT_GE(graph->edges(), 5);
}

TEST_F(CSRGraphTest, CreateFromEdges) {
    // Edges: 0->1, 0->2, 1->2, 3->0 (out of order, repeated source).
    std::vector<int> src = {3, 0, 1, 0};
    std::vector<int> dst = {0, 2, 2, 1};
    std::vector<float> w = {7.0f, 5.0f, 3.0f, 2.0f};

    auto graph = create_csr_from_edges(src.data(), dst.data(), w.data(), 4, 4);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(graph->vertices(), 4);
    EXPECT_EQ(graph->edges(), 4);

    // Rows hold each source's out-neighbors (in insertion order per source).
    EXPECT_EQ(graph->degree(0), 2);
    EXPECT_EQ(graph->degree(1), 1);
    EXPECT_EQ(graph->degree(2), 0);
    EXPECT_EQ(graph->degree(3), 1);
    EXPECT_EQ(graph->row_offsets[0], 0);
    EXPECT_EQ(graph->row_offsets[4], 4);
    EXPECT_TRUE(validate_csr(*graph));
}

TEST_F(CSRGraphTest, CreateFromWeightedAdjacency) {
    // Same shape as the adjacency: per-edge weights honored in row-major CSR
    // position. This is the path the old `bool weighted` flag silently no-op'd.
    std::vector<std::vector<int>> adj = {{1, 2}, {0}, {}};
    std::vector<std::vector<float>> w = {{7.0f, 3.5f}, {1.25f}, {}};

    auto graph = create_csr_from_adjacency(adj, w);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(graph->vertices(), 3);
    EXPECT_EQ(graph->edges(), 3);
    EXPECT_TRUE(validate_csr(*graph));

    EXPECT_EQ(graph->row_offsets[0], 0);
    EXPECT_EQ(graph->row_offsets[1], 2);
    EXPECT_EQ(graph->row_offsets[2], 3);
    EXPECT_FLOAT_EQ(graph->weights[0], 7.0f);
    EXPECT_FLOAT_EQ(graph->weights[1], 3.5f);
    EXPECT_FLOAT_EQ(graph->weights[2], 1.25f);
}

TEST_F(CSRGraphTest, WeightedAdjacencyShapeMismatchThrows) {
    std::vector<std::vector<int>> adj = {{1}, {0}};

    // Outer-size mismatch: fewer weight rows than adjacency rows.
    std::vector<std::vector<float>> w_fewer_rows = {{7.0f}};
    EXPECT_THROW(create_csr_from_adjacency(adj, w_fewer_rows), std::invalid_argument);

    // Row-length mismatch in a single row.
    std::vector<std::vector<float>> w_bad_row = {{7.0f, 8.0f}, {1.25f}};
    EXPECT_THROW(create_csr_from_adjacency(adj, w_bad_row), std::invalid_argument);
}

TEST_F(CSRGraphTest, RowOffsetsAreValid) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    EXPECT_EQ(graph->row_offsets[0], 0);
    EXPECT_LT(graph->row_offsets[1], graph->row_offsets[4]);
    EXPECT_EQ(graph->row_offsets[4], graph->edges());
}

TEST_F(CSRGraphTest, DegreeCalculation) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    EXPECT_EQ(graph->degree(0), 2);
    EXPECT_EQ(graph->degree(1), 2);
    EXPECT_EQ(graph->degree(2), 2);
    EXPECT_EQ(graph->degree(3), 0);
}

TEST_F(CSRGraphTest, DefaultConstruction) {
    CSRGraph graph;
    EXPECT_EQ(graph.vertices(), 0);
    EXPECT_EQ(graph.edges(), 0);
}

TEST_F(CSRGraphTest, ParameterizedConstruction) {
    CSRGraph graph(10, 20);
    EXPECT_EQ(graph.vertices(), 10);
    EXPECT_EQ(graph.edges(), 20);
}

// Both dimensions are ints that the constructor cast straight to size_t for its three arrays:
//
//     row_offsets = new int[static_cast<size_t>(num_vertices) + 1];
//     columns     = new int[static_cast<size_t>(num_edges)];
//     weights     = new float[static_cast<size_t>(num_edges)];
//
// A negative argument therefore became an enormous request rather than a refusal. Measured:
// CSRGraph(-1, -1) allocates zero ints for the vertex table (static_cast<size_t>(-1) + 1 wraps to
// 0) and then throws std::bad_alloc on the edge table, so the caller is told the host ran out of
// memory when the real problem was the argument. The neighbouring KVCacheAllocator rejects a
// negative block count in its constructor for the same reason.
TEST_F(CSRGraphTest, NegativeDimensionsAreRefusedRatherThanAllocated) {
    EXPECT_THROW(CSRGraph(-1, -1), std::invalid_argument) << "a negative dimension is a caller error, not an out-of-memory condition";
    EXPECT_THROW(CSRGraph(-1, 10), std::invalid_argument);
    EXPECT_THROW(CSRGraph(10, -1), std::invalid_argument) << "the edge count is the one that would ask for 2^64-1 ints";

    // Zero is still a legal, empty graph -- the guard must not reject it.
    EXPECT_NO_THROW((CSRGraph(0, 0)));
    CSRGraph empty(0, 0);
    EXPECT_EQ(empty.vertices(), 0);
    EXPECT_EQ(empty.edges(), 0);
}

TEST_F(CSRGraphTest, MemoryUsageIsPositive) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    size_t mem = graph->memory_usage();
    EXPECT_GT(mem, 0);
}

TEST_F(CSRGraphTest, ValidateSmallGraph) {
    std::vector<std::vector<int>> adj = {{1}, {0}};
    auto graph = create_csr_from_adjacency(adj);
    EXPECT_TRUE(validate_csr(*graph));
}

TEST_F(CSRGraphTest, ClearFreesMemory) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);
    graph->clear();

    EXPECT_EQ(graph->row_offsets, nullptr);
    EXPECT_EQ(graph->columns, nullptr);
    EXPECT_EQ(graph->weights, nullptr);
}

TEST_F(CSRGraphTest, SingleVertexNoEdges) {
    std::vector<std::vector<int>> adj = {{}};
    auto graph = create_csr_from_adjacency(adj);

    EXPECT_EQ(graph->vertices(), 1);
    EXPECT_EQ(graph->edges(), 0);
    EXPECT_EQ(graph->degree(0), 0);
}

TEST_F(CSRGraphTest, LinearChainGraph) {
    std::vector<std::vector<int>> adj = {{1}, {0, 2}, {1, 3}, {2}};
    auto graph = create_csr_from_adjacency(adj);

    EXPECT_EQ(graph->vertices(), 4);
    EXPECT_EQ(graph->edges(), 6);
    EXPECT_EQ(graph->degree(0), 1);
    EXPECT_EQ(graph->degree(1), 2);
    EXPECT_EQ(graph->degree(2), 2);
    EXPECT_EQ(graph->degree(3), 1);
}

TEST_F(CSRGraphTest, CsrMvMatchesReference) {
    auto adj = directed_graph();
    auto graph = create_csr_from_adjacency(adj);
    graph->upload();

    std::vector<float> x = {1.0f, 2.0f, 4.0f, 8.0f};
    Buffer<float> d_x(x.size());
    Buffer<float> d_y(4);
    d_x.copy_from(x.data(), x.size());

    csr_mv(*graph, d_x.data(), d_y.data());

    std::vector<float> y(4);
    d_y.copy_to(y.data(), 4);
    // Forward A*x: y0=x1, y1=x2, y2=0, y3=x0+x1
    EXPECT_FLOAT_EQ(y[0], 2.0f);
    EXPECT_FLOAT_EQ(y[1], 4.0f);
    EXPECT_FLOAT_EQ(y[2], 0.0f);
    EXPECT_FLOAT_EQ(y[3], 3.0f);
}

TEST_F(CSRGraphTest, CsrMvTransposeMatchesReference) {
    auto adj = directed_graph();
    auto graph = create_csr_from_adjacency(adj);
    graph->upload();

    std::vector<float> x = {1.0f, 2.0f, 4.0f, 8.0f};
    Buffer<float> d_x(x.size());
    Buffer<float> d_y(4);
    d_x.copy_from(x.data(), x.size());

    csr_mv_transpose(*graph, d_x.data(), d_y.data());

    std::vector<float> y(4);
    d_y.copy_to(y.data(), 4);
    // Transpose: y0=x3, y1=x0+x3, y2=x1, y3=0
    EXPECT_FLOAT_EQ(y[0], 8.0f);
    EXPECT_FLOAT_EQ(y[1], 9.0f);
    EXPECT_FLOAT_EQ(y[2], 2.0f);
    EXPECT_FLOAT_EQ(y[3], 0.0f);
}

TEST_F(CSRGraphTest, ComputeDegreesMatchesHostDegrees) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);
    graph->upload();

    Buffer<int> d_degrees(4);
    compute_degrees(*graph, d_degrees.data());

    std::vector<int> degrees(4);
    d_degrees.copy_to(degrees.data(), 4);
    for (int v = 0; v < 4; ++v) {
        EXPECT_EQ(degrees[v], graph->degree(v));
    }
}

TEST_F(CSRGraphTest, ComputeInDegreesPopulatesBuffer) {
    // Directed graph 0->1, 1->2, 2->{}, 3->{0,1}: in-degrees {1, 2, 1, 0}.
    auto adj = directed_graph();
    auto graph = create_csr_from_adjacency(adj);
    graph->upload();

    Buffer<int> d_out(4);
    Buffer<int> d_in(4);
    compute_degrees(*graph, d_out.data(), d_in.data());

    std::vector<int> in(4);
    d_in.copy_to(in.data(), 4);
    std::vector<int> expected_in = {1, 2, 1, 0};
    for (int v = 0; v < 4; ++v) {
        EXPECT_EQ(in[v], expected_in[v]);
    }
}

// CSRGraph owns six raw pointers and cudaFree()s the device trio in its destructor. It used to
// declare none of the special members, so the compiler generated copy and move: either one shared
// the pointers, and the second destructor freed memory the first had already released.
// std::is_copy_constructible_v<CSRGraph> was true for a type with a cudaFree in its destructor.
TEST(CsrGraphOwnershipTest, CopyIsDeleted) {
    EXPECT_FALSE(std::is_copy_constructible_v<cuda::graph::CSRGraph>);
    EXPECT_FALSE(std::is_copy_assignable_v<cuda::graph::CSRGraph>);
}

TEST(CsrGraphOwnershipTest, MoveTransfersTheBuffersAndEmptiesTheSource) {
    EXPECT_TRUE(std::is_move_constructible_v<cuda::graph::CSRGraph>) << "returning a graph from a factory is how the cases in this file build one";

    cuda::graph::CSRGraph source(4, 3);
    source.allocate_device();
    int* const device_rows = source.d_row_offsets;
    ASSERT_NE(device_rows, nullptr);

    cuda::graph::CSRGraph moved(std::move(source));

    EXPECT_EQ(moved.d_row_offsets, device_rows) << "the buffers move with the graph";
    EXPECT_EQ(moved.vertices(), 4);
    EXPECT_EQ(source.d_row_offsets, nullptr) << "the source must not free what it no longer owns";
    EXPECT_EQ(source.vertices(), 0);
}

// The constructor takes three host arrays in a row: row_offsets, columns, weights. A later new[]
// throwing bad_alloc leaves the earlier ones with no owner, because a constructor that throws does
// not run its destructor. Without a hook the only way to reach it was to ask for a graph larger than
// the host's memory, which skipped on any machine with enough RAM -- this fails the allocation
// directly instead, so the case runs everywhere.
TEST(CsrGraphOwnershipTest, AConstructorThatCannotAllocateItsArraysReleasesTheEarlierOnes) {
    cuda_test::reset_live_host_allocation_count();

    // The constructor allocates row_offsets, then columns, then weights, and nothing else. Failing the
    // second means row_offsets was taken and the constructor threw before anything could own it.
    cuda_test::fail_host_allocation_after(1);
    EXPECT_THROW(cuda::graph::CSRGraph graph(16, 32), std::bad_alloc);
    cuda_test::stop_failing_host_allocations();

    EXPECT_EQ(cuda_test::live_host_allocation_count(), 0) << "the array allocated before the failure must be released, not left with no owner";
}

// create_csr_from_edges takes two host scratch arrays with a bare new[] each: counts, then
// current_offset. counts is released by an explicit delete[] on the two range-check throws, but not
// when the SECOND allocation throws bad_alloc -- that unwinds straight past the delete[] at the end
// of the function, so counts is left with no owner.
//
// The allocation index was measured rather than assumed. Sweeping fail_host_allocation_after over
// 0..8 on this call: 0..4 throw from inside the CSRGraph constructor (whose own guard covers them)
// and leave nothing live, 5 throws at current_offset and leaves 1 live, and 6 does not throw at all.
// So 5 is the one index that reaches this path; failing an earlier one would only re-test the
// constructor's guard.
TEST(CsrGraphOwnershipTest, CreateFromEdgesReleasesItsCountsArrayWhenTheSecondAllocationFails) {
    const std::vector<int> src = {0, 1, 2, 3};
    const std::vector<int> dst = {1, 2, 3, 0};

    cuda_test::reset_live_host_allocation_count();

    cuda_test::fail_host_allocation_after(5);
    EXPECT_THROW((void)create_csr_from_edges(src.data(), dst.data(), nullptr, 4, 4), std::bad_alloc);
    cuda_test::stop_failing_host_allocations();

    EXPECT_EQ(cuda_test::live_host_allocation_count(), 0) << "the counts array taken before the failure must be released";
}
