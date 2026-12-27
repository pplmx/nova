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

    TEST(StreamBufferTest, AllocatesOnStreamDeviceAndRestoresCallerDevice) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "requires at least two CUDA devices";
        }
        int original_device = 0;
        ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
        struct DeviceRestore {
            int device;
            ~DeviceRestore() { (void)cudaSetDevice(device); }
        } restore {original_device};

        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        {
            StreamBuffer<float> buffer(32, stream);
            ASSERT_NE(buffer.data(), nullptr);
            cudaPointerAttributes attributes {};
            ASSERT_EQ(cudaPointerGetAttributes(&attributes, buffer.data()), cudaSuccess);
            EXPECT_EQ(attributes.device, 1) << "allocation must belong to the stream's device";
            int current_device = -1;
            ASSERT_EQ(cudaGetDevice(&current_device), cudaSuccess);
            EXPECT_EQ(current_device, 0) << "construction must restore the caller's device";

            ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        }
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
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
