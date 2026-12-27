/**
 * @file documented_examples_test.cpp
 * @brief The usage examples in the headers must compile and work
 *
 * Compiling is most of the check; the cases then exercise the examples' claims.
 */

#include <cuda/distributed/all_gather.h>
#include <cuda/distributed/broadcast.h>
#include <cuda/distributed/matmul.h>
#include <cuda/distributed/reduce.h>
#include <cuda/mesh/device_mesh.h>
#include <cuda/nccl/nccl_context.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <numeric>
#include <vector>

namespace documented_examples_test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

    }  // namespace

    // matmul.h documents:
    //   DistributedMatmulOptions opts; opts.alpha = 1.0f; opts.beta = 0.0f;
    //   DistributedMatmul::matmul(A, B, C, m, n, k, opts);
    TEST(DocumentedExamplesTest, TheDistributedMatmulOptionsExampleBuildsAndComputes) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        auto& matmul_mesh = cuda::mesh::DeviceMesh::instance();
        matmul_mesh.initialize();
        if (matmul_mesh.device_count() > 1) {
            GTEST_SKIP() << "the single-device documented matmul example needs one visible GPU; "
                            "multi-GPU matmul requires the NCCL rank harness";
        }

        cuda::distributed::DistributedMatmulOptions opts;
        opts.alpha = 1.0f;
        opts.beta = 0.0f;

        // The example takes device pointers.
        const std::vector<float> a {1, 2, 3, 4};
        const std::vector<float> b {5, 6, 7, 8};
        float* d_a = nullptr;
        float* d_b = nullptr;
        float* d_c = nullptr;
        ASSERT_EQ(cudaMalloc(&d_a, a.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_b, b.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_c, 4 * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_a, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        cuda::distributed::DistributedMatmul::matmul(d_a, d_b, d_c, 2, 2, 2, opts);

        std::vector<float> c(4, 0.0F);
        ASSERT_EQ(cudaMemcpy(c.data(), d_c, 4 * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        // [1 2] . [5 6] = [19 22]
        // [3 4]   [7 8]   [43 50]
        EXPECT_NEAR(c[0], 19.0F, 1e-4F);
        EXPECT_NEAR(c[1], 22.0F, 1e-4F);
        EXPECT_NEAR(c[2], 43.0F, 1e-4F);
        EXPECT_NEAR(c[3], 50.0F, 1e-4F);

        (void)cudaFree(d_a);
        (void)cudaFree(d_b);
        (void)cudaFree(d_c);
    }

    // all_gather.h documents:
    //   DistributedAllGather::all_gather(send_data, recv_data, count);
    // with "Single-GPU fallback: Copy send_data to recv_data (same size)".
    TEST(DocumentedExamplesTest, TheAllGatherExampleFollowsItsSingleGpuFallback) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // initialize() first: device_count() is 1 until the mesh has enumerated.
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        const int device_count = mesh.device_count();
        if (device_count > 1) {
            // Multi-device all-gather needs an initialised NCCL context; assert its message.
            // Skip if an existing context would take the host pointers as device memory.
            if (cuda::nccl::NcclContext::instance().has_nccl()) {
                GTEST_SKIP() << "an NCCL context exists in this process, so the refusal path this "
                                "case checks is not reachable; the collective path needs device "
                                "pointers and one thread per rank";
            }

            std::vector<float> send_data {1.0F, 2.0F, 3.0F, 4.0F};
            bool threw = false;
            std::string message;
            try {
                cuda::distributed::DistributedAllGather::all_gather(send_data.data(), send_data.data(), send_data.size());
            } catch (const std::runtime_error& error) {
                threw = true;
                message = error.what();
            }
            EXPECT_TRUE(threw) << "the multi-device path should refuse without an NCCL context";
            EXPECT_NE(message.find("NCCL"), std::string::npos) << "the message should name NCCL as the missing piece: " << message;
            return;
        }

        const std::vector<float> send_data {1.0F, 2.0F, 3.0F, 4.0F};
        float* d_send = nullptr;
        float* d_recv = nullptr;
        ASSERT_EQ(cudaMalloc(&d_send, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_recv, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_recv, 0, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_send, send_data.data(), send_data.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        cuda::distributed::DistributedAllGather::all_gather(d_send, d_recv, send_data.size());

        std::vector<float> recv_data(send_data.size(), -1.0F);
        ASSERT_EQ(cudaMemcpy(recv_data.data(), d_recv, send_data.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        // The header says the input is copied through when there is only one device.
        for (size_t i = 0; i < send_data.size(); ++i) {
            EXPECT_FLOAT_EQ(recv_data[i], send_data[i]) << "index " << i;
        }

        (void)cudaFree(d_send);
        (void)cudaFree(d_recv);
    }

    // reduce.h documents:
    //   DistributedReduce::all_reduce(send_data, recv_data, count, ReductionOp::Sum);
    // with device pointers, as the header now says.
    TEST(DocumentedExamplesTest, TheAllReduceExampleFollowsItsSingleDeviceIdentity) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() > 1) {
            // Needs an initialised NCCL context, same as all_gather.
            std::vector<float> data {1.0F, 2.0F};
            bool threw = false;
            try {
                cuda::distributed::DistributedReduce::all_reduce(data.data(), data.data(), data.size(), cuda::distributed::ReductionOp::Sum);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            EXPECT_TRUE(threw) << "the multi-device path should refuse without NCCL";
            return;
        }

        const std::vector<float> send_data {1.0F, 2.0F, 3.0F, 4.0F};
        float* d_send = nullptr;
        float* d_recv = nullptr;
        ASSERT_EQ(cudaMalloc(&d_send, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_recv, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_recv, 0, send_data.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_send, send_data.data(), send_data.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        cuda::distributed::DistributedReduce::all_reduce(d_send, d_recv, send_data.size(), cuda::distributed::ReductionOp::Sum);

        // The header calls the single-device all-reduce the identity: recv must now hold send.
        std::vector<float> recv_data(send_data.size(), -1.0F);
        ASSERT_EQ(cudaMemcpy(recv_data.data(), d_recv, send_data.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        for (size_t i = 0; i < send_data.size(); ++i) {
            EXPECT_FLOAT_EQ(recv_data[i], send_data[i]) << "index " << i;
        }

        (void)cudaFree(d_send);
        (void)cudaFree(d_recv);
    }

    // device_mesh.h documents:
    //   auto& mesh = cuda::mesh::DeviceMesh::instance(); mesh.initialize();
    TEST(DocumentedExamplesTest, TheDeviceMeshExampleIsCallableTwice) {
        auto& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        const int first = mesh.device_count();

        // initialize() is documented as idempotent by the CAS in its implementation; calling it
        // again must not change what it reported.
        mesh.initialize();
        EXPECT_EQ(mesh.device_count(), first);
        EXPECT_GE(first, 1) << "the mesh reports at least one device by design";
    }

}  // namespace documented_examples_test
