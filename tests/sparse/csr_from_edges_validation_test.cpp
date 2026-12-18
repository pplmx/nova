/**
 * @file csr_from_edges_validation_test.cpp
 * @brief create_csr_from_edges must reject inputs that would corrupt the graph
 */

#include <cuda/graph/csr_graph.h>

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

namespace csr_from_edges_validation_test {

    TEST(CsrFromEdgesValidationTest, ANonPositiveVertexCountIsRejected) {
        const std::vector<int> src {0};
        const std::vector<int> dst {1};

        auto call = [&] { return cuda::graph::create_csr_from_edges(src.data(), dst.data(), nullptr, 0, 1); };
        EXPECT_THROW(call(), std::invalid_argument);
    }

    TEST(CsrFromEdgesValidationTest, ANegativeEdgeCountIsRejected) {
        const std::vector<int> src {0};
        const std::vector<int> dst {1};

        auto call = [&] { return cuda::graph::create_csr_from_edges(src.data(), dst.data(), nullptr, 2, -1); };
        EXPECT_THROW(call(), std::invalid_argument);
    }

    TEST(CsrFromEdgesValidationTest, NullArraysWithEdgesAreRejected) {
        // Null input with a non-zero count must be rejected.
        auto call = [&] { return cuda::graph::create_csr_from_edges(nullptr, nullptr, nullptr, 2, 3); };
        EXPECT_THROW(call(), std::invalid_argument);
    }

    TEST(CsrFromEdgesValidationTest, ASourceOutsideTheVertexRangeIsRejected) {
        // Source vertex 5 is out of range for 4 vertices.
        const std::vector<int> src {0, 5};
        const std::vector<int> dst {1, 2};

        auto call = [&] { return cuda::graph::create_csr_from_edges(src.data(), dst.data(), nullptr, 4, 2); };
        EXPECT_THROW(call(), std::out_of_range);
    }

    TEST(CsrFromEdgesValidationTest, ADestinationOutsideTheVertexRangeIsRejected) {
        // Destination vertex 9 is out of range for 4 vertices; the constructor must reject it.
        const std::vector<int> src {0};
        const std::vector<int> dst {9};

        auto call = [&] { return cuda::graph::create_csr_from_edges(src.data(), dst.data(), nullptr, 4, 1); };
        EXPECT_THROW(call(), std::out_of_range);
    }

    TEST(CsrFromEdgesValidationTest, AValidEdgeListStillBuildsAValidGraph) {
        const std::vector<int> src {0, 0, 1};
        const std::vector<int> dst {1, 2, 2};
        const std::vector<float> weights {1.0F, 2.0F, 3.0F};

        auto graph = cuda::graph::create_csr_from_edges(src.data(), dst.data(), weights.data(), 3, 3);
        ASSERT_NE(graph, nullptr);
        EXPECT_EQ(graph->vertices(), 3);
        EXPECT_EQ(graph->edges(), 3);
        EXPECT_TRUE(cuda::graph::validate_csr(*graph)) << "the guards must not reject a well-formed edge list";
    }

    TEST(CsrFromEdgesValidationTest, NullWeightsMeansUnitWeight) {
        const std::vector<int> src {0};
        const std::vector<int> dst {1};

        auto graph = cuda::graph::create_csr_from_edges(src.data(), dst.data(), nullptr, 2, 1);
        ASSERT_NE(graph, nullptr);
        // weights is documented as optional; the branch in the loop supplies 1.0f.
        EXPECT_FLOAT_EQ(graph->weights[0], 1.0F);
    }

}  // namespace csr_from_edges_validation_test
