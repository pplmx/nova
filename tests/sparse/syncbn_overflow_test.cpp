/**
 * @file syncbn_overflow_test.cpp
 * @brief SyncBatchNorm must reject element counts that overflow int
 *
 * The guard runs before any launch; cases pass real small buffers because a null-buffer
 * call faults the CUDA context asynchronously and stickily.
 */

#include <cuda/neural/sync_batch_norm.h>
#include <cuda/mesh/device_mesh.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace syncbn_overflow_test {

    namespace {

        bool named_as_overflow(const std::exception& e) {
            return std::string(e.what()).find("overflows int") != std::string::npos;
        }

    }  // namespace

    class SyncBnOverflowTest : public ::testing::Test {
    protected:
        // Run single-rank only: the distributed path is a collective and blocks forever on
        // multi-device hosts. Collective coverage is in sync_batch_norm_test.cu.
        void SetUp() override {
            auto& mesh = cuda::mesh::DeviceMesh::instance();
            mesh.initialize();
            if (mesh.device_count() > 1) {
                GTEST_SKIP() << "single-rank semantics; the collective path needs one thread per "
                                "rank and is covered by SyncBatchNormTest.MultiGpu_*";
            }
        }

        // Anything that touches the driver in a case is cleared here so it cannot leak into the
        // next one. The cases are written not to fault, and this is the belt to that braces.
        void TearDown() override { (void)cudaGetLastError(); }
    };

    TEST_F(SyncBnOverflowTest, ACountPastIntIsNamedAsAnOverflow) {
        // num_features is fixed by the constructor and kept small so the allocations are trivial;
        // the size comes from the call arguments: 2 * 2 * 2^30 = 2^32, past INT_MAX.
        cuda::neural::SyncBatchNorm norm(/*num_features=*/2);

        // Use real small buffers: the guard runs before any launch, and null buffers would
        // poison the CUDA context.
        float placeholder = 0.0f;
        auto call = [&] {
            norm.backward(&placeholder,
                          &placeholder,
                          &placeholder,
                          &placeholder,
                          &placeholder,
                          /*batch_size=*/2,
                          /*spatial_size=*/1073741824);
        };

        bool reported_overflow = false;
        try {
            call();
        } catch (const std::exception& e) {
            reported_overflow = named_as_overflow(e);
        }
        EXPECT_TRUE(reported_overflow) << "the count must be rejected by name before any launch is attempted";
    }

    TEST_F(SyncBnOverflowTest, ACountInsideIntIsNotReportedAsAnOverflow) {
        // 2 * 2 * 4 = 16 elements: only check that the overflow error is not raised.
        cuda::neural::SyncBatchNorm norm(/*num_features=*/2);

        // A 16-element scratch buffer on the device, so a launch that does happen reads and
        // writes real memory instead of address zero.
        constexpr int kElements = 16;
        float* d_scratch = nullptr;
        ASSERT_EQ(cudaMalloc(&d_scratch, kElements * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_scratch, 0, kElements * sizeof(float)), cudaSuccess);

        auto call = [&] {
            norm.backward(d_scratch,
                          d_scratch,
                          d_scratch,
                          d_scratch,
                          d_scratch,
                          /*batch_size=*/2,
                          /*spatial_size=*/4);
        };

        bool reported_overflow = false;
        try {
            call();
        } catch (const std::exception& e) {
            reported_overflow = named_as_overflow(e);
        }
        EXPECT_FALSE(reported_overflow) << "16 elements do not overflow int";
        (void)cudaGetLastError();

        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "the launch must not fault: a sticky illegal access here would break every "
                                                           "later case in this process";
        EXPECT_EQ(cudaFree(d_scratch), cudaSuccess);
    }

    // forward_training(), forward_inference() and sync_batch_norm_forward_inference() must
    // apply the same overflow guard as backward().
    TEST_F(SyncBnOverflowTest, ForwardTrainingRejectsACountPastInt) {
        cuda::neural::SyncBatchNorm norm(/*num_features=*/2);

        float placeholder = 0.0f;
        // 2 * 2 * 2^30 = 2^32, past INT_MAX.
        EXPECT_THROW(norm.forward_training(&placeholder, &placeholder, /*batch_size=*/2, /*spatial_size=*/1073741824), std::invalid_argument)
            << "a count past INT_MAX must be rejected before any launch";
    }

    TEST_F(SyncBnOverflowTest, ForwardInferenceRejectsACountPastInt) {
        cuda::neural::SyncBatchNorm norm(/*num_features=*/2);

        float placeholder = 0.0f;
        EXPECT_THROW(norm.forward_inference(&placeholder, &placeholder, /*batch_size=*/2, /*spatial_size=*/1073741824), std::invalid_argument);
    }

    TEST_F(SyncBnOverflowTest, FreeForwardInferenceRejectsACountPastInt) {
        // The free entry point takes gamma/beta/running stats explicitly. All of them are only
        // read after the guard, so the same one-element placeholders are enough.
        float placeholder = 0.0f;
        EXPECT_THROW(cuda::neural::sync_batch_norm_forward_inference(&placeholder,
                                                                     &placeholder,
                                                                     &placeholder,
                                                                     &placeholder,
                                                                     &placeholder,
                                                                     &placeholder,
                                                                     /*batch_size=*/2,
                                                                     /*num_features=*/2,
                                                                     /*spatial_size=*/1073741824,
                                                                     /*eps=*/1e-5f),
                     std::invalid_argument);
    }

    // The mirror of ACountInsideIntIsNotReportedAsAnOverflow for the forward path: a count that
    // fits must still run. Without this, a guard that rejected every call would pass the three
    // cases above.
    TEST_F(SyncBnOverflowTest, ForwardInferenceAcceptsACountInsideInt) {
        cuda::neural::SyncBatchNorm norm(/*num_features=*/2);

        constexpr int kBatch = 2;
        constexpr int kSpatial = 4;
        constexpr int kElements = kBatch * 2 * kSpatial;  // 16, does not overflow

        float* d_scratch = nullptr;
        ASSERT_EQ(cudaMalloc(&d_scratch, kElements * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_scratch, 0, kElements * sizeof(float)), cudaSuccess);

        EXPECT_NO_THROW(norm.forward_inference(d_scratch, d_scratch, /*batch_size=*/kBatch, /*spatial_size=*/kSpatial));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "the launch must not fault";
        EXPECT_EQ(cudaFree(d_scratch), cudaSuccess);
    }

}  // namespace syncbn_overflow_test
