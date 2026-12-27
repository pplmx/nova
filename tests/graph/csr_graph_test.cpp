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

    // Directed graph distinguishing forward SpMV from transpose:
    // 0->1, 1->2, 2->{}, 3->{0,1}; forward: y=[x1,x2,0,x0+x1], transpose: y=[x3,x0+x3,x1,0].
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
    // Per-edge weights honored in row-major CSR position.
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

// Negative vertex/edge counts must be rejected; casting to size_t would become an enormous
// allocation request and report std::bad_alloc instead of invalid_argument.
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

// A partial device allocation failure must not leave a non-null d_row_offsets that
// makes a later upload() mistake the graph for fully allocated.
TEST_F(CSRGraphTest, UploadRetriesCleanlyAfterPartialDeviceAllocationFailure) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "no CUDA device";
    }
    auto graph = create_csr_from_adjacency(directed_graph());
    ASSERT_EQ(graph->d_row_offsets, nullptr);

    cuda_test::reset_allocation_count();
    cuda_test::fail_allocation_after(1);  // let row_offsets through, fail d_columns
    EXPECT_THROW(graph->upload(), std::exception);
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(graph->d_row_offsets, nullptr);
    EXPECT_EQ(graph->d_columns, nullptr);
    EXPECT_EQ(graph->d_weights, nullptr);
    EXPECT_NO_THROW(graph->upload());
    EXPECT_NE(graph->d_row_offsets, nullptr);
    EXPECT_NE(graph->d_columns, nullptr);
    EXPECT_NE(graph->d_weights, nullptr);
}

// CSRGraph owns raw pointers and cudaFree()s device memory, so it must not be implicitly
// copyable/movable.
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

// A throwing new[] in the constructor must not leak earlier arrays; the failure is injected
// directly so the case runs regardless of host RAM.
TEST(CsrGraphOwnershipTest, AConstructorThatCannotAllocateItsArraysReleasesTheEarlierOnes) {
    cuda_test::reset_live_host_allocation_count();

    // Constructor allocates row_offsets, then columns, then weights; failing the second leaks
    // nothing.
    cuda_test::fail_host_allocation_after(1);
    EXPECT_THROW(cuda::graph::CSRGraph graph(16, 32), std::bad_alloc);
    cuda_test::stop_failing_host_allocations();

    EXPECT_EQ(cuda_test::live_host_allocation_count(), 0) << "the array allocated before the failure must be released, not left with no owner";
}

// create_csr_from_edges allocates counts then current_offset; a bad_alloc on the second must
// not leak counts. Failure index 5 is the one that reaches that path.
TEST(CsrGraphOwnershipTest, CreateFromEdgesReleasesItsCountsArrayWhenTheSecondAllocationFails) {
    const std::vector<int> src = {0, 1, 2, 3};
    const std::vector<int> dst = {1, 2, 3, 0};

    cuda_test::reset_live_host_allocation_count();

    cuda_test::fail_host_allocation_after(5);
    EXPECT_THROW((void)create_csr_from_edges(src.data(), dst.data(), nullptr, 4, 4), std::bad_alloc);
    cuda_test::stop_failing_host_allocations();

    EXPECT_EQ(cuda_test::live_host_allocation_count(), 0) << "the counts array taken before the failure must be released";
}
