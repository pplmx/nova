#include <gtest/gtest.h>
#include "cuda/async/async_copy.h"
#include "cuda/async/pinned_memory.h"
#include "cuda/stream/stream.h"

class AsyncCopyTest : public ::testing::Test {
protected:
    void SetUp() override {
        (void)cudaDeviceSynchronize();
        CUDA_CHECK(cudaSetDevice(0));
        (void)cudaDeviceSynchronize();
    }
};

TEST_F(AsyncCopyTest, AsyncCopyH2DCopiesCorrectly) {
    constexpr size_t N = 1024;

    std::vector<int> host_data(N);
    for (int i = 0; i < static_cast<int>(N); ++i) {
        host_data[i] = i;
    }

    int* d_ptr;
    cudaMalloc(&d_ptr, N * sizeof(int));

    cuda::stream::Stream stream;
    cuda::async::async_copy_h2d(d_ptr, host_data.data(), N * sizeof(int), stream.get());
    stream.synchronize();

    std::vector<int> result(N);
    cudaMemcpy(result.data(), d_ptr, N * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < static_cast<int>(N); ++i) {
        EXPECT_EQ(result[i], i);
    }

    cudaFree(d_ptr);
}

TEST_F(AsyncCopyTest, AsyncCopyD2HCopiesCorrectly) {
    constexpr size_t N = 1024;

    std::vector<int> host_expected(N);
    for (int i = 0; i < static_cast<int>(N); ++i) {
        host_expected[i] = i * 2;
    }

    int* d_ptr;
    cudaMalloc(&d_ptr, N * sizeof(int));
    cudaMemcpy(d_ptr, host_expected.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    std::vector<int> host_result(N);
    cuda::stream::Stream stream;
    cuda::async::async_copy_d2h(host_result.data(), d_ptr, N * sizeof(int), stream.get());
    stream.synchronize();

    for (int i = 0; i < static_cast<int>(N); ++i) {
        EXPECT_EQ(host_result[i], host_expected[i]);
    }

    cudaFree(d_ptr);
}

TEST_F(AsyncCopyTest, AsyncCopyD2DCopiesCorrectly) {
    constexpr size_t N = 1024;

    std::vector<int> src_data(N);
    for (int i = 0; i < static_cast<int>(N); ++i) {
        src_data[i] = i + 100;
    }

    int *d_src, *d_dst;
    cudaMalloc(&d_src, N * sizeof(int));
    cudaMalloc(&d_dst, N * sizeof(int));
    cudaMemcpy(d_src, src_data.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    cuda::stream::Stream stream;
    cuda::async::async_copy_d2d(d_dst, d_src, N * sizeof(int), stream.get());
    stream.synchronize();

    std::vector<int> result(N);
    cudaMemcpy(result.data(), d_dst, N * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < static_cast<int>(N); ++i) {
        EXPECT_EQ(result[i], src_data[i]);
    }

    cudaFree(d_src);
    cudaFree(d_dst);
}

TEST_F(AsyncCopyTest, AsyncCopyWithDirectionWorks) {
    constexpr size_t N = 256;
    std::vector<float> h_data(N, 3.14f);

    float* d_ptr;
    cudaMalloc(&d_ptr, N * sizeof(float));

    cuda::stream::Stream stream;
    cuda::async::async_copy(d_ptr, h_data.data(), N * sizeof(float), cuda::async::CopyDirection::HostToDevice, stream.get());
    stream.synchronize();

    std::vector<float> result(N);
    cuda::async::async_copy(result.data(), d_ptr, N * sizeof(float), cuda::async::CopyDirection::DeviceToHost, stream.get());
    stream.synchronize();

    EXPECT_FLOAT_EQ(result[0], 3.14f);

    cudaFree(d_ptr);
}

TEST_F(AsyncCopyTest, AsyncCopyFromPinnedWorks) {
    constexpr size_t N = 512;
    auto pinned = cuda::async::make_pinned<int>(N);
    for (int i = 0; i < static_cast<int>(N); ++i) {
        pinned.data()[i] = i * 10;
    }

    int* d_ptr;
    cudaMalloc(&d_ptr, N * sizeof(int));

    cuda::stream::Stream stream;
    cuda::async::async_copy_from_pinned(d_ptr, pinned, 0, N, stream.get());
    stream.synchronize();

    std::vector<int> result(N);
    cudaMemcpy(result.data(), d_ptr, N * sizeof(int), cudaMemcpyDeviceToHost);

    EXPECT_EQ(result[100], 1000);

    cudaFree(d_ptr);
}

TEST_F(AsyncCopyTest, AsyncCopyToPinnedWorks) {
    constexpr size_t N = 256;
    std::vector<int> h_data(N);
    for (int i = 0; i < static_cast<int>(N); ++i) {
        h_data[i] = i * 5;
    }

    int* d_ptr;
    cudaMalloc(&d_ptr, N * sizeof(int));
    cudaMemcpy(d_ptr, h_data.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    cuda::async::PinnedBuffer<int> pinned(N);
    cuda::stream::Stream stream;
    cuda::async::async_copy_to_pinned(pinned, d_ptr, 0, N, stream.get());
    stream.synchronize();

    EXPECT_EQ(pinned.data()[50], 250);

    cudaFree(d_ptr);
}

// async_copy_from_pinned / async_copy_to_pinned took an `offset` and a `count` and used them as
// `pinned.data() + offset` for `count` elements, with no test that the pair fits inside the pinned
// buffer. Both entry points were only ever exercised at offset 0 with count == the full buffer, so
// neither the offset arithmetic nor its bounds were covered.
//
// An offset+count past the end reads or writes pinned host memory outside the allocation. It
// cannot be caught by the CUDA error check, because the call itself succeeds; it just corrupts a
// neighbour. The functions have PinnedMemory::size() available, so the condition is checkable
// here.
TEST_F(AsyncCopyTest, CopyingFromPinnedRejectsAnOutOfRangeSpan) {
    constexpr size_t N = 64;
    auto pinned = cuda::async::make_pinned<int>(N);

    int* d_ptr;
    ASSERT_EQ(cudaMalloc(&d_ptr, N * sizeof(int)), cudaSuccess);
    cuda::stream::Stream stream;

    // The tail of the pinned buffer is 4 elements; asking for 8 runs past its end.
    EXPECT_THROW(cuda::async::async_copy_from_pinned(d_ptr, pinned, N - 4, 8, stream.get()), std::invalid_argument) << "offset + count must fit inside the pinned buffer";
    // An offset at or past the end is likewise not a valid span.
    EXPECT_THROW(cuda::async::async_copy_from_pinned(d_ptr, pinned, N + 1, 1, stream.get()), std::invalid_argument);

    cudaFree(d_ptr);
}

TEST_F(AsyncCopyTest, CopyingToPinnedRejectsAnOutOfRangeSpan) {
    constexpr size_t N = 64;
    auto pinned = cuda::async::make_pinned<int>(N);

    int* d_ptr;
    ASSERT_EQ(cudaMalloc(&d_ptr, N * sizeof(int)), cudaSuccess);
    cuda::stream::Stream stream;

    EXPECT_THROW(cuda::async::async_copy_to_pinned(pinned, d_ptr, N - 4, 8, stream.get()), std::invalid_argument) << "offset + count must fit inside the pinned buffer";
    EXPECT_THROW(cuda::async::async_copy_to_pinned(pinned, d_ptr, N + 1, 1, stream.get()), std::invalid_argument);

    cudaFree(d_ptr);
}

// The in-range case still has to work, and an offset is what distinguishes it from the existing
// cases, all of which used 0.
TEST_F(AsyncCopyTest, CopyingFromPinnedHonoursTheOffset) {
    constexpr size_t N = 64;
    auto pinned = cuda::async::make_pinned<int>(N);
    for (size_t i = 0; i < N; ++i) {
        pinned.data()[i] = static_cast<int>(i * 3);
    }

    int* d_ptr;
    ASSERT_EQ(cudaMalloc(&d_ptr, N * sizeof(int)), cudaSuccess);
    cuda::stream::Stream stream;

    // Elements 10..19 of the pinned buffer.
    constexpr size_t offset = 10;
    constexpr size_t count = 10;
    cuda::async::async_copy_from_pinned(d_ptr, pinned, offset, count, stream.get());
    stream.synchronize();

    std::vector<int> result(count);
    ASSERT_EQ(cudaMemcpy(result.data(), d_ptr, count * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);

    EXPECT_EQ(result[0], static_cast<int>(offset * 3)) << "the first element copied comes from `offset`";
    EXPECT_EQ(result[9], static_cast<int>((offset + count - 1) * 3));

    cudaFree(d_ptr);
}
