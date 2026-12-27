/**
 * @file stream_buffer_test.cpp
 * @brief Contracts for stream-ordered StreamBuffer allocation and moves
 */

#include <cuda/memory/stream_buffer.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <utility>
#include <vector>

namespace cuda::memory::test {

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

    TEST(StreamBufferTest, AllocatesUsableStorageOnTheRequestedStream) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        {
            StreamBuffer<float> buffer(64, stream);
            ASSERT_NE(buffer.data(), nullptr);
            EXPECT_EQ(buffer.size(), 64u);
            EXPECT_EQ(buffer.stream(), stream);

            std::vector<float> input(64);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<float>(i) * 0.5f;
            }
            ASSERT_EQ(cudaMemcpyAsync(buffer.data(), input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            std::vector<float> output(64, -1.0f);
            ASSERT_EQ(cudaMemcpyAsync(output.data(), buffer.data(), output.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            for (size_t i = 0; i < output.size(); ++i) {
                EXPECT_FLOAT_EQ(output[i], input[i]) << "element " << i;
            }
        }
        EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }

    TEST(StreamBufferTest, ZeroCountAndMoveOperationsTransferOwnership) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        {
            StreamBuffer<int> empty(0, stream);
            EXPECT_EQ(empty.data(), nullptr);
            EXPECT_EQ(empty.size(), 0u);

            StreamBuffer<int> source(16, stream);
            ASSERT_NE(source.data(), nullptr);
            int* original = source.data();
            StreamBuffer<int> moved(std::move(source));
            EXPECT_EQ(source.data(), nullptr);
            EXPECT_EQ(source.size(), 0u);
            EXPECT_EQ(moved.data(), original);
            EXPECT_EQ(moved.size(), 16u);

            StreamBuffer<int> target;
            target = std::move(moved);
            EXPECT_EQ(moved.data(), nullptr);
            EXPECT_EQ(target.data(), original);

            StreamBuffer<int> swapped;
            swapped.swap(target);
            EXPECT_EQ(target.data(), nullptr);
            EXPECT_EQ(swapped.data(), original);
        }
        EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }

}  // namespace cuda::memory::test
