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

    // Computes the host reference distances and checks every observable field of a
    // completed result against them: distances, visited flags, visited_count and
    // max_distance are all part of the documented contract.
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

    // Move construction must transfer ownership and empty the source. With the
    // old implicit shallow copy, `a` would keep dangling pointers and the two
    // objects would double-free.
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

TEST_F(BFSTest, BfsAsyncReusesResultWithoutDoubleFree) {
    // Directed chain 0 -> {1,3}, 1 -> 2, 2 -> 3.
    std::vector<std::vector<int>> adj(4);
    adj[0] = {1, 3};
    adj[1] = {2};
    adj[2] = {3};
    auto graph = create_csr_from_adjacency(adj);

    BFSResult result(4);
    bfs_async(*graph, result, 0);
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 2);
    EXPECT_EQ(result.distance_to(3), 1);
    EXPECT_EQ(result.visited_count, 4);

    // A second call re-seats the result; with implicit shallow copy assignment
    // the first bfs() temporary frees the buffers the result still points at
    // (double free / use-after-free).
    bfs_async(*graph, result, 1);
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
}

TEST_F(BFSTest, BFSOnSingleVertex) {
    std::vector<std::vector<int>> adj = {{}};
    auto graph = create_csr_from_adjacency(adj);

    auto result = bfs(*graph, 0);

    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.visited_count, 1);
}

TEST_F(BFSTest, BFSFindsShortestPathsAcrossMultipleLevels) {
    // Chain 0 -> 1 -> 2 plus a shortcut 0 -> 3. A correct level-synchronous
    // BFS must reach depth 2 (node 2) through node 1.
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

// ---------------------------------------------------------------------------
// bfs_async is synchronous; these cases are what "the name describes nothing"
// means concretely, and they protect the contract the header now states.
// ---------------------------------------------------------------------------

// The result is readable with no synchronisation after the call, even when the caller
// supplied a stream. If a future change made this genuinely asynchronous, this is the case
// that would fail -- and it should, because that would be an observable break.
TEST_F(BFSTest, AsyncIsCompleteWhenItReturnsEvenWithAStream) {
    std::vector<std::vector<int>> adjacency(4);  // path 0 -> 1 -> 2 -> 3
    adjacency[0] = {1};
    adjacency[1] = {2};
    adjacency[2] = {3};
    auto graph = create_csr_from_adjacency(adjacency);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    BFSResult result(4);
    bfs_async(*graph, result, 0, stream);

    // Deliberately no cudaStreamSynchronize between the call and these reads.
    EXPECT_EQ(result.distance_to(0), 0);
    EXPECT_EQ(result.distance_to(1), 1);
    EXPECT_EQ(result.distance_to(2), 2);
    EXPECT_EQ(result.distance_to(3), 3);
    EXPECT_EQ(result.visited_count, 4);

    cudaStreamDestroy(stream);
}

// The same function must produce the same answer as bfs() for the same input, since that is
// what the wrapper does. This guards against the two drifting apart.
TEST_F(BFSTest, AsyncAgreesWithTheSynchronousEntryPoint) {
    std::vector<std::vector<int>> adjacency(4);  // path 0 -> 1 -> 2 -> 3
    adjacency[0] = {1};
    adjacency[1] = {2};
    adjacency[2] = {3};
    auto graph = create_csr_from_adjacency(adjacency);

    BFSResult from_async(4);
    bfs_async(*graph, from_async, 1);

    auto from_sync = bfs(*graph, 1);

    ASSERT_EQ(from_async.num_vertices, from_sync.num_vertices);
    for (int v = 0; v < from_sync.num_vertices; ++v) {
        EXPECT_EQ(from_async.distance_to(v), from_sync.distance_to(v)) << "at vertex " << v;
        EXPECT_EQ(from_async.is_reachable(v), from_sync.is_reachable(v));
    }
    EXPECT_EQ(from_async.visited_count, from_sync.visited_count);
    EXPECT_EQ(from_async.max_distance, from_sync.max_distance);
}

// An empty graph (vertices but no edges) must finish after the source level with
// every other vertex unreachable rather than looping until the level guard fires.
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

// A chain is the worst case for level-synchronous BFS: one vertex per frontier.
// It pins the traversal across many levels, including a tail of unreachable
// vertices that must stay out of visited_count and max_distance.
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

// Parallel edges and self-loops must not append a vertex to the next frontier
// more than once or overwrite its distance; the atomic discovery check owns
// each vertex once.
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

// bfs() with an explicit stream must also be complete and readable when it
// returns; the stream changes where the work runs, not the synchronisation.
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

// A source with thousands of neighbors exceeds the per-block frontier staging
// buffer, exercising the direct global append fallback inside the cooperative
// kernel; every neighbor must still appear exactly once at distance 1.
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

// A larger deterministic graph whose frontiers span several thread blocks and
// several levels; every field must match the host reference. This exercises the
// block-local frontier flush and the rotating frontier counts together.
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
