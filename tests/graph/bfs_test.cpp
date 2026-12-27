#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
#include "cuda/graph/csr_graph.h"
#include "cuda/graph/bfs.h"

using namespace cuda::graph;

class BFSTest : public ::testing::Test {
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

    // Computes host reference distances and checks every documented result field.
    void expect_matches_host_bfs(const std::vector<std::vector<int>>& adjacency, int source, const BFSResult& result) {
        const int n = static_cast<int>(adjacency.size());
        ASSERT_EQ(result.num_vertices, n);

        std::vector<int> expected(static_cast<size_t>(n), -1);
        std::queue<int> pending;
        expected[static_cast<size_t>(source)] = 0;
        pending.push(source);
        while (!pending.empty()) {
            const int vertex = pending.front();
            pending.pop();
            for (int neighbor : adjacency[static_cast<size_t>(vertex)]) {
                if (expected[static_cast<size_t>(neighbor)] < 0) {
                    expected[static_cast<size_t>(neighbor)] = expected[static_cast<size_t>(vertex)] + 1;
                    pending.push(neighbor);
                }
            }
        }

        int expected_visited = 0;
        int expected_max_distance = 0;
        for (int v = 0; v < n; ++v) {
            const int distance = expected[static_cast<size_t>(v)];
            EXPECT_EQ(result.distances[v], distance) << "at vertex " << v;
            EXPECT_EQ(result.visited[v], distance >= 0) << "visited flag at vertex " << v;
            if (distance >= 0) {
                ++expected_visited;
                expected_max_distance = std::max(expected_max_distance, distance);
            }
        }
        EXPECT_EQ(result.visited_count, expected_visited);
        EXPECT_EQ(result.max_distance, expected_max_distance);
    }
};

TEST_F(BFSTest, BFSResultConstruction) {
    BFSResult result(10);
    EXPECT_EQ(result.num_vertices, 10);
    EXPECT_NE(result.distances, nullptr);
    EXPECT_NE(result.d_distances, nullptr);
}

TEST_F(BFSTest, InitSourceSetsCorrectValue) {
    BFSResult result(10);
    result.init_source(5);

    EXPECT_EQ(result.distance_to(5), 0);
    EXPECT_TRUE(result.is_reachable(5));
}

TEST_F(BFSTest, UnreachableVertexHasNegativeDistance) {
    BFSResult result(10);
    result.init_source(0);

    EXPECT_EQ(result.distance_to(9), -1);
    EXPECT_FALSE(result.is_reachable(9));
}

TEST_F(BFSTest, BFSResultDefaultConstruction) {
    BFSResult result;
    EXPECT_EQ(result.num_vertices, 0);
}

TEST_F(BFSTest, BFSOnSimpleGraph) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_GE(result.distance_to(1), 0);
    EXPECT_GE(result.distance_to(2), 0);
}

TEST_F(BFSTest, BFSWithDisconnectedComponent) {
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.distance_to(3), -1);
    EXPECT_FALSE(result.is_reachable(3));
}

TEST_F(BFSTest, BFSMemoryUsageIsPositive) {
    BFSResult result(100);
    size_t mem = result.memory_usage();
    EXPECT_GT(mem, 0);
}

TEST_F(BFSTest, BFSResultIsMovable) {
    BFSResult a(4);
    a.init_source(0);

    // Move construction transfers ownership and empties the source without dangling pointers.
    BFSResult b = std::move(a);
    EXPECT_EQ(b.num_vertices, 4);
    EXPECT_EQ(b.distance_to(0), 0);
    EXPECT_EQ(a.num_vertices, 0);
    EXPECT_EQ(a.distances, nullptr);
    EXPECT_EQ(a.d_distances, nullptr);
    EXPECT_EQ(a.visited, nullptr);

    // Move assignment re-seats an existing object without leaking.
    BFSResult c(4);
    c = std::move(b);
    EXPECT_EQ(c.num_vertices, 4);
    EXPECT_EQ(c.distance_to(0), 0);
    EXPECT_EQ(b.distances, nullptr);

    c.clear();  // must not double-free
}

TEST_F(BFSTest, BfsAssignmentReusesResultWithoutDoubleFree) {
    // Directed chain 0 -> {1,3}, 1 -> 2, 2 -> 3.
    std::vector<std::vector<int>> adj(4);
    adj[0] = {1, 3};
    adj[1] = {2};
    adj[2] = {3};
    auto graph = create_csr_from_adjacency(adj);

    BFSResult result(4);
    result = bfs(*graph, 0);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 2);
    EXPECT_EQ(result.distance_to(3), 1);
    EXPECT_EQ(result.visited_count, 4);

    // A second bfs() call re-seats the result without double-free/use-after-free.
    result = bfs(*graph, 1);
    EXPECT_EQ(result.num_vertices, 4);
    EXPECT_EQ(result.distance_to(0), -1);
    EXPECT_EQ(result.distance_to(1), 0);
    EXPECT_EQ(result.distance_to(2), 1);
    EXPECT_EQ(result.distance_to(3), 2);
}

TEST_F(BFSTest, BFSClearFreesMemory) {
    BFSResult result(10);
    result.clear();

    EXPECT_EQ(result.distances, nullptr);
    EXPECT_EQ(result.d_distances, nullptr);
    EXPECT_EQ(result.num_vertices, 0);
    EXPECT_NO_THROW(result.upload());
    EXPECT_NO_THROW(result.download());
}

TEST_F(BFSTest, BFSResultRejectsNegativeVertexCount) {
    EXPECT_THROW((void)BFSResult(-1), std::invalid_argument);
}

TEST_F(BFSTest, AccessorsRejectEmptyAndOutOfRangeVertices) {
    BFSResult empty;
    EXPECT_THROW(empty.distance_to(0), std::out_of_range);
    EXPECT_THROW(empty.is_reachable(0), std::out_of_range);

    BFSResult result(4);
    result.init_source(0);
    EXPECT_THROW(result.distance_to(-1), std::out_of_range);
    EXPECT_THROW(result.distance_to(4), std::out_of_range);
    EXPECT_THROW(result.is_reachable(-1), std::out_of_range);
    EXPECT_THROW(result.is_reachable(4), std::out_of_range);

    BFSResult moved = std::move(result);
    EXPECT_EQ(moved.distance_to(0), 0);
    EXPECT_THROW(result.distance_to(0), std::out_of_range) << "a moved-from result holds no vertices";
    EXPECT_THROW(result.is_reachable(0), std::out_of_range);
}

TEST_F(BFSTest, BFSOnSingleVertex) {
    std::vector<std::vector<int>> adj = {{}};
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.visited_count, 1);
}

TEST_F(BFSTest, BFSFindsShortestPathsAcrossMultipleLevels) {
    // Chain 0 -> 1 -> 2 plus shortcut 0 -> 3; level-synchronous BFS reaches depth 2 via 1.
    std::vector<std::vector<int>> adj(4);
    adj[0] = {1, 3};
    adj[1] = {2};
    adj[2] = {3};
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.visited_count, 4);
    EXPECT_EQ(result.max_distance, 2);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 2);
    EXPECT_EQ(result.distance_to(3), 1);
}

TEST_F(BFSTest, BFSReachesDepthThreeThroughLongChain) {
    // 0 -> 1 -> 2 -> 3: every node must be discovered at its own level.
    std::vector<std::vector<int>> adj(6);
    adj[0] = {1};
    adj[1] = {2};
    adj[2] = {3};
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.visited_count, 4);
    EXPECT_EQ(result.max_distance, 3);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 2);
    EXPECT_EQ(result.distance_to(3), 3);
    EXPECT_EQ(result.distance_to(4), -1);
    EXPECT_EQ(result.distance_to(5), -1);
}

TEST_F(BFSTest, BFSFindsEverythingInCompleteTriangle) {
    // Triangle {0,1,2}: all reachable at distance 1.
    auto adj = create_simple_graph();
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 1);
    EXPECT_EQ(result.distance_to(3), -1);
}

// Empty graph (vertices, no edges) must finish with others unreachable rather than
// looping until the level guard fires.
TEST_F(BFSTest, BFSOnGraphWithoutEdges) {
    std::vector<std::vector<int>> adjacency(6);
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 3);

    expect_matches_host_bfs(adjacency, 3, result);
    EXPECT_EQ(result.visited_count, 1);
    EXPECT_EQ(result.max_distance, 0);
}

TEST_F(BFSTest, BFSReturnsExactShortestPathsOnDisconnectedGraph) {
    // Component {0,1,2} with a two-step path and a shortcut; component {3,4};
    // vertex 5 isolated. Every field must match the host reference.
    std::vector<std::vector<int>> adjacency = {{1, 2}, {2}, {}, {4}, {}, {}};
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 0);

    expect_matches_host_bfs(adjacency, 0, result);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 1);
    EXPECT_EQ(result.distance_to(3), -1);
    EXPECT_EQ(result.distance_to(4), -1);
    EXPECT_EQ(result.distance_to(5), -1);
    EXPECT_EQ(result.visited_count, 3);
    EXPECT_EQ(result.max_distance, 1);
}

// Chain is the worst case for level-synchronous BFS; pins many levels and an
// unreachable tail that must stay out of visited_count and max_distance.
TEST_F(BFSTest, BFSMatchesHostReferenceOnHighDiameterChain) {
    constexpr int kChainLength = 1024;
    std::vector<std::vector<int>> adjacency(kChainLength + 3);
    for (int v = 0; v + 1 < kChainLength; ++v) {
        adjacency[static_cast<size_t>(v)] = {v + 1};
    }
    // Vertices kChainLength, +1 and +2 have no incoming edge and stay unreachable.
    adjacency[static_cast<size_t>(kChainLength)] = {kChainLength + 1};
    adjacency[static_cast<size_t>(kChainLength + 1)] = {kChainLength + 2};
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 0);

    expect_matches_host_bfs(adjacency, 0, result);
    EXPECT_EQ(result.distance_to(kChainLength - 1), kChainLength - 1);
    EXPECT_EQ(result.max_distance, kChainLength - 1);
    EXPECT_EQ(result.visited_count, kChainLength);
}

// Parallel edges and self-loops must not duplicate frontier entries or overwrite distances.
TEST_F(BFSTest, BFSDeduplicatesParallelEdgesAndSelfLoops) {
    std::vector<std::vector<int>> adjacency(4);
    adjacency[0] = {0, 1, 1, 2, 2, 1};
    adjacency[1] = {1, 2, 2, 3, 3};
    adjacency[2] = {2, 3, 3};
    adjacency[3] = {3};
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 0);

    expect_matches_host_bfs(adjacency, 0, result);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 1);
    EXPECT_EQ(result.distance_to(3), 2);
    EXPECT_EQ(result.visited_count, 4);
    EXPECT_EQ(result.max_distance, 2);
}

// bfs() with an explicit stream must still be complete and readable on return.
TEST_F(BFSTest, BFSAcceptsExplicitStreamAndReturnsReadyResult) {
    std::vector<std::vector<int>> adjacency = {{1, 2}, {2, 3}, {}, {4}, {}};
    auto graph = create_csr_from_adjacency(adjacency);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    auto result = bfs(*graph, 0, stream);

    expect_matches_host_bfs(adjacency, 0, result);
    EXPECT_EQ(result.distance_to(3), 2);
    EXPECT_EQ(result.distance_to(4), 3);
    cudaStreamDestroy(stream);
}

TEST_F(BFSTest, BFSRejectsOutOfRangeSource) {
    auto adjacency = create_simple_graph();
    auto graph = create_csr_from_adjacency(adjacency);

    EXPECT_THROW(bfs(*graph, -1), std::invalid_argument);
    EXPECT_THROW(bfs(*graph, 4), std::invalid_argument);
}

TEST_F(BFSTest, BFSRejectsZeroVertexGraph) {
    std::vector<std::vector<int>> adjacency;
    auto graph = create_csr_from_adjacency(adjacency);

    EXPECT_THROW(bfs(*graph, 0), std::invalid_argument);
}

// A source with thousands of neighbors exceeds the block staging buffer, exercising
// the direct global append fallback; every neighbor appears once at distance 1.
TEST_F(BFSTest, BFSWithHighDegreeSourceExceedsBlockFrontierStaging) {
    constexpr int kLeaves = 2048;
    std::vector<std::vector<int>> adjacency(kLeaves + 2);
    for (int v = 1; v <= kLeaves; ++v) {
        adjacency[0].push_back(v);
    }
    adjacency[kLeaves].push_back(kLeaves + 1);
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 0);

    expect_matches_host_bfs(adjacency, 0, result);
    EXPECT_EQ(result.visited_count, kLeaves + 2);
    EXPECT_EQ(result.max_distance, 2);
}

// Larger deterministic multi-block, multi-level graph exercising block-local frontier
// flush and rotating frontier counts; every field must match the host reference.
TEST_F(BFSTest, BFSMatchesHostReferenceOnLargeMultiLevelGraph) {
    constexpr int kVertices = 4096;
    std::vector<std::vector<int>> adjacency(kVertices);
    uint32_t state = 0x12345678u;
    const auto next_random = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (int v = 0; v < kVertices; ++v) {
        adjacency[static_cast<size_t>(v)].push_back((v + 1) % kVertices);
        for (int edge = 0; edge < 6; ++edge) {
            adjacency[static_cast<size_t>(v)].push_back(static_cast<int>(next_random() % static_cast<uint32_t>(kVertices)));
        }
    }
    auto graph = create_csr_from_adjacency(adjacency);

    auto result = bfs(*graph, 0);

    expect_matches_host_bfs(adjacency, 0, result);
}
