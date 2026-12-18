/**
 * @file sync_batch_norm_backward_test.cpp
 * @brief Contracts for the batch-norm backward pass
 *
 * Covers empty-extent rejection, gradient invariants, and validation.
 */

#include <cuda/neural/sync_batch_norm.h>
#include <cuda/mesh/device_mesh.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuda::neural::test {

    namespace {

        /// Owns a device float array.
        class DeviceArray {
        public:
            explicit DeviceArray(const std::vector<float>& host)
                : count_(host.size()) {
                // count_ is an element count; allocation and memset below both use bytes.
                cudaMalloc(&ptr_, (count_ > 0 ? count_ : 1) * sizeof(float));
                if (count_ > 0) {
                    cudaMemcpy(ptr_, host.data(), count_ * sizeof(float), cudaMemcpyHostToDevice);
                }
            }

            explicit DeviceArray(size_t count)
                : count_(count) {
                cudaMalloc(&ptr_, (count_ > 0 ? count_ : 1) * sizeof(float));
                cudaMemset(ptr_, 0, (count_ > 0 ? count_ * sizeof(float) : sizeof(float)));
            }

            ~DeviceArray() {
                if (ptr_ != nullptr) {
                    cudaFree(ptr_);
                }
            }

            DeviceArray(const DeviceArray&) = delete;
            DeviceArray& operator=(const DeviceArray&) = delete;

            float* data() { return ptr_; }
            const float* data() const { return ptr_; }

            std::vector<float> read() const {
                std::vector<float> host(count_, 0.0f);
                if (count_ > 0) {
                    cudaMemcpy(host.data(), ptr_, count_ * sizeof(float), cudaMemcpyDeviceToHost);
                }
                return host;
            }

        private:
            float* ptr_ = nullptr;
            size_t count_ = 0;
        };

        /// Runs `call` and returns the exception message, or an empty string.
        template <typename Callable>
        std::string message_from(Callable&& call) {
            try {
                call();
            } catch (const std::exception& error) {
                return error.what();
            }
            return "";
        }

    }  // namespace

    /// Fixture for single-rank gradient cases. The distributed path is a collective whenever
    /// DeviceMesh reports more than one device, so it cannot run single-threaded on a
    /// multi-GPU host.
    class SyncBatchNormBackwardTest : public ::testing::Test {
    protected:
        void SetUp() override {
            auto& mesh = cuda::mesh::DeviceMesh::instance();
            mesh.initialize();
            if (mesh.device_count() > 1) {
                GTEST_SKIP() << "single-rank semantics; the collective path needs one thread "
                                "per rank and is covered by SyncBatchNormTest.MultiGpu_*";
            }
        }
    };

    // These cases must run the kernels. SyncBatchNorm takes its collective path only when
    // DeviceMesh::device_count() > 1; an uninitialised mesh selects the single-rank path.
    class SyncBatchNormBackwardSingleRank : public ::testing::Test {
    protected:
        void SetUp() override {
            // The mesh cannot be reset once initialised, so skip if it already reports more
            // than one device rather than depending on test order.
            const int devices = cuda::mesh::DeviceMesh::instance().device_count();
            if (devices > 1) {
                GTEST_SKIP() << "DeviceMesh already initialised with " << devices << " devices; the collective path needs one process per rank and cannot be reset";
            }
        }
    };

    // Rejecting bad extents happens before any device work, so it holds on any host and is not
    // tied to the single-rank restriction above.
    TEST(SyncBatchNormBackwardValidation, EmptyBatchIsRejected) {
        SyncBatchNorm norm(2);
        const std::string message = message_from([&] { norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, nullptr); });

        EXPECT_FALSE(message.empty()) << "an empty batch has no element to differentiate";
        EXPECT_NE(message.find("batch_size"), std::string::npos) << message;
        EXPECT_NE(message.find("0"), std::string::npos) << message;
        (void)cudaGetLastError();
    }

    // Empty extents must be rejected with the offending values named.
    TEST(SyncBatchNormBackwardValidation, EmptySpatialExtentIsRejected) {
        SyncBatchNorm norm(2);
        const std::string message = message_from([&] { norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0, nullptr); });

        EXPECT_FALSE(message.empty());
        EXPECT_NE(message.find("spatial_size"), std::string::npos) << message;
        (void)cudaGetLastError();
    }

    TEST(SyncBatchNormBackwardValidation, NegativeExtentsAreRejected) {
        SyncBatchNorm norm(2);
        EXPECT_THROW(norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, -1, 4, nullptr), std::invalid_argument);
        EXPECT_THROW(norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, 2, -3, nullptr), std::invalid_argument);
        (void)cudaGetLastError();
    }

    TEST_F(SyncBatchNormBackwardSingleRank, ProducesFiniteGradients) {
        const int batch = 2, features = 3, spatial = 4;
        const size_t count = static_cast<size_t>(batch) * features * spatial;

        std::vector<float> input(count);
        std::vector<float> grad_output(count);
        for (size_t i = 0; i < count; ++i) {
            input[i] = static_cast<float>(i % 7) * 0.25f - 0.5f;
            grad_output[i] = 1.0f;
        }

        SyncBatchNorm norm(features);
        DeviceArray d_input(input);
        DeviceArray d_grad_output(grad_output);
        DeviceArray d_input_grad(count);
        DeviceArray d_gamma(features);
        DeviceArray d_beta(features);

        // The forward pass must run first: it saves the statistics backward consumes.
        DeviceArray d_forward_out(count);
        ASSERT_NO_THROW(norm.forward_training(d_input.data(), d_forward_out.data(), batch, spatial, nullptr));

        ASSERT_NO_THROW(norm.backward(d_input.data(), d_grad_output.data(), d_input_grad.data(), d_gamma.data(), d_beta.data(), batch, spatial, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        for (const float value : d_input_grad.read()) {
            EXPECT_TRUE(std::isfinite(value)) << "d_input holds " << value;
        }
        for (const float value : d_gamma.read()) {
            EXPECT_TRUE(std::isfinite(value)) << "d_gamma holds " << value;
        }
        for (const float value : d_beta.read()) {
            EXPECT_TRUE(std::isfinite(value)) << "d_beta holds " << value;
        }
    }

    TEST_F(SyncBatchNormBackwardSingleRank, ConstantInputHasZeroInputGradient) {
        // A constant input carries no information, so its gradient must vanish.
        const int batch = 1, features = 2, spatial = 4;
        const size_t count = static_cast<size_t>(batch) * features * spatial;

        std::vector<float> input(count, 1.0f);
        std::vector<float> grad_output(count, 1.0f);

        SyncBatchNorm norm(features);
        DeviceArray d_input(input);
        DeviceArray d_grad_output(grad_output);
        DeviceArray d_input_grad(count);
        DeviceArray d_gamma(features);
        DeviceArray d_beta(features);
        DeviceArray d_forward_out(count);

        ASSERT_NO_THROW(norm.forward_training(d_input.data(), d_forward_out.data(), batch, spatial, nullptr));
        ASSERT_NO_THROW(norm.backward(d_input.data(), d_grad_output.data(), d_input_grad.data(), d_gamma.data(), d_beta.data(), batch, spatial, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        for (const float value : d_input_grad.read()) {
            EXPECT_TRUE(std::isfinite(value));
            EXPECT_NEAR(value, 0.0f, 1e-3f) << "a constant input must receive no gradient";
        }
    }

    // These cases stay within invariants that hold on both single-rank and multi-GPU
    // hosts (finiteness, zero gradient of a constant input).
}  // namespace cuda::neural::test
