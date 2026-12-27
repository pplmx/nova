#include <gtest/gtest.h>
#include <utility>
#include <vector>
#include <cmath>
#include "cuda/graph/csr_graph.h"
#include "cuda/graph/pagerank.h"

using namespace cuda::graph;

class PageRankTest : public ::testing::Test {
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
};

TEST_F(PageRankTest, PageRankResultConstruction) {
    PageRankResult result(10);
    EXPECT_EQ(result.num_vertices, 10);
    EXPECT_NE(result.ranks, nullptr);
    EXPECT_NE(result.d_ranks, nullptr);
}

TEST_F(PageRankTest, PageRankResultDefaultConstruction) {
    PageRankResult result;
    EXPECT_EQ(result.num_vertices, 0);
}

TEST_F(PageRankTest, RanksAreInitializedCorrectly) {
    PageRankResult result(3);
    result.ranks[0] = 0.5f;
    result.ranks[1] = 0.3f;
    result.ranks[2] = 0.2f;

    EXPECT_NEAR(result.rank_at(0), 0.5f, 0.001f);
    EXPECT_NEAR(result.rank_at(1), 0.3f, 0.001f);
    EXPECT_NEAR(result.rank_at(2), 0.2f, 0.001f);
}

TEST_F(PageRankTest, AllRanksNonNegative) {
    PageRankResult result(3);
    result.ranks[0] = 0.4f;
    result.ranks[1] = 0.4f;
    result.ranks[2] = 0.2f;

    for (int v = 0; v < result.num_vertices; ++v) {
        EXPECT_GE(result.rank_at(v), 0.0f);
    }
}

TEST_F(PageRankTest, OptionsDefaultValues) {
    PageRankOptions options;
    EXPECT_EQ(options.damping, 0.85f);
    EXPECT_NEAR(options.tolerance, 1e-6f, 1e-7f);
    EXPECT_EQ(options.max_iterations, 50);
}

TEST_F(PageRankTest, TopVertexReturnsValidIndex) {
    PageRankResult result(3);
    result.ranks[0] = 0.5f;
    result.ranks[1] = 0.3f;
    result.ranks[2] = 0.2f;

    int top = result.top_vertex();
    EXPECT_GE(top, 0);
    EXPECT_LT(top, result.num_vertices);
}

TEST_F(PageRankTest, TopKReturnsKVertices) {
    PageRankResult result(3);
    result.ranks[0] = 0.5f;
    result.ranks[1] = 0.3f;
    result.ranks[2] = 0.2f;

    auto top2 = result.top_k(2);
    EXPECT_EQ(static_cast<int>(top2.size()), 2);
}

TEST_F(PageRankTest, PageRankMemoryUsageIsPositive) {
    PageRankResult result(100);
    size_t mem = result.memory_usage();
    EXPECT_GT(mem, 0);
}

TEST_F(PageRankTest, PageRankIterationsAreTracked) {
    PageRankResult result(3);
    result.iterations = 10;
    EXPECT_GE(result.iterations, 1);
}

TEST_F(PageRankTest, PageRankOnSingleVertex) {
    PageRankResult result(1);
    result.ranks[0] = 1.0f;

    EXPECT_EQ(result.num_vertices, 1);
    EXPECT_EQ(result.rank_at(0), 1.0f);
}

TEST_F(PageRankTest, PageRankResultRejectsNegativeVertexCountAndClearedTransfersAreNoOps) {
    EXPECT_THROW((void)PageRankResult(-1), std::invalid_argument);

    PageRankResult empty;
    EXPECT_NO_THROW(empty.upload());
    EXPECT_NO_THROW(empty.download());
    EXPECT_EQ(empty.num_vertices, 0);
    EXPECT_THROW(empty.rank_at(0), std::out_of_range);
}

TEST_F(PageRankTest, PageRankResultIsMovable) {
    PageRankResult a(4);
    a.ranks[0] = 0.5f;

    PageRankResult b = std::move(a);
    EXPECT_EQ(b.num_vertices, 4);
    EXPECT_NEAR(b.rank_at(0), 0.5f, 1e-6f);
    EXPECT_EQ(a.num_vertices, 0);
    EXPECT_EQ(a.ranks, nullptr);
    EXPECT_EQ(a.d_ranks, nullptr);

    PageRankResult c(4);
    c = std::move(b);
    EXPECT_EQ(c.num_vertices, 4);
    EXPECT_NEAR(c.rank_at(0), 0.5f, 1e-6f);
    EXPECT_EQ(b.ranks, nullptr);

    c.clear();  // must not double-free
}

TEST_F(PageRankTest, DefaultOptionsAreSane) {
    PageRankOptions options;
    EXPECT_GT(options.damping, 0.0f);
    EXPECT_LT(options.damping, 1.0f);
    EXPECT_GT(options.tolerance, 0.0f);
    EXPECT_GE(options.max_iterations, 1);
}

// Directed path 0 -> 1 -> 2 (2 dangling), d=0.85, teleport 0.05: r0=0.05, r1=0.0925,
// r2=min_rank=0; uniform initial ranks need several iterations to converge.
TEST_F(PageRankTest, PageRankConvergesOnDirectedPath) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1};
    adj[1] = {2};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 200;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    EXPECT_GT(result.iterations, 1);
    EXPECT_LT(result.final_delta, 1e-6f);
    EXPECT_NEAR(result.rank_at(0), 0.05f, 1e-4f);
    EXPECT_NEAR(result.rank_at(1), 0.0925f, 1e-4f);
    EXPECT_NEAR(result.rank_at(2), 0.0f, 1e-4f);

    // Every rank must remain non-negative.
    for (int v = 0; v < result.num_vertices; ++v) {
        EXPECT_GE(result.rank_at(v), 0.0f);
    }
}

// A fully isolated graph: every vertex has out-degree 0 and collapses to min_rank,
// without a zero-block kernel launch error.
TEST_F(PageRankTest, PageRankOnZeroEdgeGraph) {
    std::vector<std::vector<int>> adj(4);  // 4 isolated vertices
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 5;
    auto result = pagerank(*graph, options);

    EXPECT_EQ(result.num_vertices, 4);
    for (int v = 0; v < result.num_vertices; ++v) {
        EXPECT_NEAR(result.rank_at(v), options.min_rank, 1e-6f);
    }
}

// Symmetric ring with uniform ranks is a fixed point; one iteration's delta is ~0.
TEST_F(PageRankTest, PageRankIsUniformOnSymmetricRing) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1};
    adj[1] = {2};
    adj[2] = {0};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 200;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    EXPECT_EQ(result.iterations, 1);
    EXPECT_LT(result.final_delta, 1e-6f);
    EXPECT_NEAR(result.rank_at(0), 1.0f / 3.0f, 1e-4f);
    EXPECT_NEAR(result.rank_at(1), 1.0f / 3.0f, 1e-4f);
    EXPECT_NEAR(result.rank_at(2), 1.0f / 3.0f, 1e-4f);
}

// Sink-collapsing dangling semantics: ranks do not sum to 1 when the graph has a sink.

// 0 -> 1 -> 2 with vertex 2 dangling: rank reaching 2 is discarded, total 0.1425 not 1.0.
TEST_F(PageRankTest, DanglingVertexDiscardsItsRankAndBreaksMassConservation) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1};
    adj[1] = {2};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 200;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    double total = 0.0;
    for (int v = 0; v < result.num_vertices; ++v) {
        total += result.rank_at(v);
    }

    // Values documented by the header.
    EXPECT_NEAR(result.rank_at(0), 0.050000f, 1e-5f);
    EXPECT_NEAR(result.rank_at(1), 0.092500f, 1e-5f);
    EXPECT_NEAR(result.rank_at(2), 0.000000f, 1e-6f);
    EXPECT_NEAR(total, 0.142500, 1e-5) << "sink-collapsing semantics discard the dangling vertex's rank; textbook PageRank would conserve it";

    // If ranking ever redistributes dangling rank, the total would move toward 1.
    EXPECT_LT(total, 0.5) << "a mass-conserving implementation would give total ~1.0";
}

// A vertex with out-degree 0 ends at min_rank regardless of what flowed into it.
TEST_F(PageRankTest, DanglingVertexEndsAtMinRankWhateverReachesIt) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {2};
    adj[1] = {2};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.min_rank = 0.25f;
    options.max_iterations = 100;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    EXPECT_NEAR(result.rank_at(2), options.min_rank, 1e-6f) << "the sink is reset to min_rank, not accumulated into";
}

// min_rank also fills an entirely isolated graph.
TEST_F(PageRankTest, IsolatedGraphFillsEveryRankWithMinRank) {
    std::vector<std::vector<int>> adj(4);
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.min_rank = 0.5f;
    options.max_iterations = 5;
    auto result = pagerank(*graph, options);

    double total = 0.0;
    for (int v = 0; v < result.num_vertices; ++v) {
        EXPECT_NEAR(result.rank_at(v), options.min_rank, 1e-6f);
        total += result.rank_at(v);
    }
    EXPECT_NEAR(total, 4.0 * options.min_rank, 1e-5) << "with every vertex dangling, the total is n * min_rank";
}

// A graph with a sink still ranks reachable vertices monotonically (1 outranks 0).
TEST_F(PageRankTest, ASinkDoesNotDisturbTheOrderingUpstreamOfIt) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1};
    adj[1] = {2};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 200;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    EXPECT_GT(result.rank_at(1), result.rank_at(0)) << "1 receives from 0 and must outrank it";
    EXPECT_EQ(result.top_vertex(), 1) << "the highest-ranked vertex is the one upstream of the sink, not the sink";
}

// Parallel edges are distinct: 0->2 twice and 1->2 once. Fixed-point ranks sum to 1:
// r0=0.05+0.85*r2, r1=0.05, r2=0.05+0.85*(r0+r1) => r2=0.4864865, r0=0.4635135, r1=0.05.
TEST_F(PageRankTest, ParallelEdgesAccumulateIntoTheTarget) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {2, 2};
    adj[1] = {2};
    adj[2] = {0};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.max_iterations = 500;
    options.tolerance = 1e-7f;
    auto result = pagerank(*graph, options);

    EXPECT_NEAR(result.rank_at(0), 0.4635135f, 1e-4f);
    EXPECT_NEAR(result.rank_at(1), 0.05f, 1e-4f);
    EXPECT_NEAR(result.rank_at(2), 0.4864865f, 1e-4f);
    EXPECT_NEAR(result.rank_at(0) + result.rank_at(1) + result.rank_at(2), 1.0f, 1e-4f);
}

// pagerank_iteration's documented push semantics; both duplicate edges from 0 contribute to 2.
TEST_F(PageRankTest, PagerankIterationMatchesAHandComputedStep) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {2, 2};
    adj[1] = {2};
    adj[2] = {0};
    auto graph = create_csr_from_adjacency(adj);
    ASSERT_NO_THROW(graph->upload());

    PageRankResult previous(3);
    PageRankResult next(3);
    previous.ranks[0] = 0.5f;
    previous.ranks[1] = 0.25f;
    previous.ranks[2] = 0.25f;
    previous.upload();

    const float damping = 0.6f;
    const float min_rank = 0.0f;
    const float teleport = (1.0f - damping) / 3.0f;
    pagerank_iteration(*graph, previous.d_ranks, next.d_ranks, damping, min_rank);
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    next.download();

    // Contributions: 0/2 = 0.25 to 2 (twice), 1/1 = 0.25 to 2, 2/1 = 0.25 to 0.
    EXPECT_NEAR(next.ranks[0], teleport + damping * 0.25f, 1e-5f);
    EXPECT_NEAR(next.ranks[1], teleport, 1e-5f);
    EXPECT_NEAR(next.ranks[2], teleport + damping * 0.75f, 1e-5f);
}

// final_delta is the L1 difference between next and prev ranks, matching
// compute_pagerank_delta.
TEST_F(PageRankTest, SingleIterationFinalDeltaMatchesTheHostL1Difference) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1, 2};
    adj[1] = {2};
    adj[2] = {0};
    auto graph = create_csr_from_adjacency(adj);

    PageRankOptions options;
    options.damping = 0.6f;
    options.tolerance = 1e-20f;
    options.max_iterations = 1;
    auto result = pagerank(*graph, options);

    ASSERT_EQ(result.iterations, 1);
    const float initial[3] = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    const float expected_delta = compute_pagerank_delta(initial, result.ranks, 3);
    EXPECT_NEAR(result.final_delta, expected_delta, 1e-5f);
    EXPECT_NEAR(result.final_delta, 0.2f, 1e-4f);
}

// Caller stream orders the whole solve, both result buffers match, and pagerank() re-uploads
// host arrays rather than using a stale device copy.
TEST_F(PageRankTest, PagerankHonorsTheStreamAndRefreshesTheGraph) {
    std::vector<std::vector<int>> adj(3);
    adj[0] = {1};
    adj[1] = {2};
    adj[2] = {0};
    auto graph = create_csr_from_adjacency(adj);
    ASSERT_NO_THROW(graph->upload());

    // Rewrite the host columns so every vertex points at 2 while keeping the same row offsets.
    graph->columns[0] = 2;
    graph->columns[1] = 2;
    graph->columns[2] = 2;
    // row_offsets are still {0, 1, 2, 3}: all vertices have out-degree 1 and feed vertex 2.

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    PageRankOptions options;
    options.max_iterations = 500;
    options.tolerance = 1e-7f;
    PageRankResult result;
    ASSERT_NO_THROW(result = pagerank(*graph, options, stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    ASSERT_EQ(result.num_vertices, 3);
    EXPECT_NEAR(result.rank_at(0), 0.05f, 1e-4f);
    EXPECT_NEAR(result.rank_at(1), 0.05f, 1e-4f);
    EXPECT_NEAR(result.rank_at(2), 0.9f, 1e-4f);

    // d_ranks must hold the same final values as the downloaded host ranks.
    const std::vector<float> host_ranks(result.ranks, result.ranks + result.num_vertices);
    result.download();
    for (int v = 0; v < result.num_vertices; ++v) {
        EXPECT_FLOAT_EQ(result.ranks[v], host_ranks[static_cast<size_t>(v)]);
    }
}
