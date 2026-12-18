/**
 * @file upload_empty_graph_test.cpp
 * @brief CSRGraph::upload must reject a graph whose host arrays were never allocated
 */

#include <cuda/graph/csr_graph.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace upload_empty_graph_test {

    class UploadEmptyGraphTest : public ::testing::Test {
    protected:
        void TearDown() override { (void)cudaGetLastError(); }
    };

    TEST_F(UploadEmptyGraphTest, UploadingADefaultConstructedGraphFailsLoudly) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::graph::CSRGraph graph;  // every array is null

        // The copy would read one int through a null host pointer; the guard must reject it.
        auto call = [&] { graph.upload(); };

        bool named_the_precondition = false;
        try {
            call();
        } catch (const std::invalid_argument& e) {
            named_the_precondition = std::string(e.what()).find("row_offsets is null") != std::string::npos;
        } catch (...) {
            // A driver-level failure means the guard did not fire. Fall through to the assertion.
        }
        EXPECT_TRUE(named_the_precondition) << "upload() must reject a graph with no host arrays by name";
        (void)cudaGetLastError();
    }

}  // namespace upload_empty_graph_test
