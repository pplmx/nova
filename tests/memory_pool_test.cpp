#include <gtest/gtest.h>
#include "cuda_alloc_injection.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/memory/memory_pool.h"
#include "cuda/memory/unique_ptr.h"
#include <atomic>
#include <chrono>
#include <limits>
#include <new>
#include <numeric>
#include <thread>
#include <vector>
#include "cuda/device/error.h"

namespace {

    void reset() {
        // Synchronize so no work from the previous case is in flight. Avoid cudaDeviceReset:
        // it tears down the process context and leaves cached handles stale.
        (void)cudaDeviceSynchronize();
    }

}  // namespace

class BufferTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

// These cases use cudaMemGetInfo, which aggregates every process; CMake registers them
// with RUN_SERIAL so they only run when nothing else is allocating on the device.
class BufferSerialTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(BufferTest, DefaultConstruction) {
    cuda::memory::Buffer<int> buffer;
    EXPECT_EQ(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 0);
}

// The injection helper replaces operator new/delete; every form (throwing, nothrow, array)
// must be replaced with a matching delete to avoid alloc-dealloc-mismatch under ASan.
TEST_F(BufferTest, BothTheThrowingAndTheNothrowFormsOfOperatorNewAreReplaced) {
    // Throwing form, then the plain delete.
    void* throwing = ::operator new(64);
    ASSERT_NE(throwing, nullptr);
    ::operator delete(throwing);

    // Nothrow form, which returns null instead of throwing, then the plain delete.
    void* nothrow = ::operator new(64, std::nothrow);
    ASSERT_NE(nothrow, nullptr) << "the nothrow form must not fail on a normal request";
    ::operator delete(nothrow);

    // Array forms, which a replacement also covers.
    void* array = ::operator new[](64);
    ASSERT_NE(array, nullptr);
    ::operator delete[](array);

    SUCCEED() << "reaching here without an alloc-dealloc-mismatch report is the assertion";
}

TEST_F(BufferTest, ConstructionWithSize) {
    cuda::memory::Buffer<int> buffer(100);
    EXPECT_NE(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 100);
}

TEST_F(BufferTest, ConstructionWithZeroSize) {
    cuda::memory::Buffer<int> buffer(0);
    EXPECT_EQ(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 0);
}

TEST_F(BufferTest, CopyConstructionDeleted) {
    cuda::memory::Buffer<int> buffer(10);
    EXPECT_FALSE(std::is_copy_constructible_v<cuda::memory::Buffer<int>>);
}

TEST_F(BufferTest, CopyAssignmentDeleted) {
    cuda::memory::Buffer<int> buffer(10);
    EXPECT_FALSE(std::is_copy_assignable_v<cuda::memory::Buffer<int>>);
}

TEST_F(BufferTest, MoveConstruction) {
    cuda::memory::Buffer<int> buffer1(10);
    auto* data = buffer1.data();
    cuda::memory::Buffer<int> buffer2(std::move(buffer1));

    EXPECT_EQ(buffer2.data(), data);
    EXPECT_EQ(buffer2.size(), 10);
    EXPECT_EQ(buffer1.data(), nullptr);
    EXPECT_EQ(buffer1.size(), 0);
}

TEST_F(BufferTest, MoveAssignment) {
    cuda::memory::Buffer<int> buffer1(10);
    cuda::memory::Buffer<int> buffer2(20);
    auto* data = buffer1.data();

    buffer2 = std::move(buffer1);

    EXPECT_EQ(buffer2.data(), data);
    EXPECT_EQ(buffer2.size(), 10);
    EXPECT_EQ(buffer1.data(), nullptr);
    EXPECT_EQ(buffer1.size(), 0);
}

TEST_F(BufferTest, MoveToSelf) {
    cuda::memory::Buffer<int> buffer(10);
    // Self-move: exercises move-assignment self-check; GCC diagnoses it, hence the suppression.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wself-move"
#endif
    buffer = std::move(buffer);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    EXPECT_NE(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 10);
}

TEST_F(BufferTest, OverflowingCountsAreRejectedBeforeByteMultiplication) {
    const size_t huge = std::numeric_limits<size_t>::max();

    EXPECT_THROW({ cuda::memory::Buffer<int> rejected(huge); }, std::length_error);

    cuda::memory::Buffer<int> buffer(8);
    ASSERT_NE(buffer.data(), nullptr);
    int* const original = buffer.data();
    std::vector<int> host(8, 7);

    EXPECT_THROW(buffer.resize(huge), std::length_error);
    EXPECT_EQ(buffer.data(), original) << "a rejected resize must not disturb the existing buffer";
    EXPECT_EQ(buffer.size(), 8u);

    EXPECT_THROW(buffer.copy_from(host.data(), huge), std::length_error);
    EXPECT_THROW(buffer.copy_to(host.data(), huge), std::length_error);
}

TEST_F(BufferTest, CopyFromHost) {
    cuda::memory::Buffer<int> buffer(10);
    std::vector<int> host(10);
    std::iota(host.begin(), host.end(), 1);

    buffer.copy_from(host.data(), 10);

    std::vector<int> result(10);
    buffer.copy_to(result.data(), 10);

    EXPECT_EQ(result, host);
}

// On a failed resize the object must keep its existing buffer and size; freeing the old
// buffer early would leave a dangling pointer and a size that does not match.
TEST_F(BufferTest, AFailedResizeKeepsTheExistingBuffer) {
    cuda::memory::Buffer<int> buffer(16);
    ASSERT_NE(buffer.data(), nullptr);
    int* const original = buffer.data();
    std::vector<int> host(16);
    std::iota(host.begin(), host.end(), 1);
    buffer.copy_from(host.data(), 16);

    cuda_test::fail_allocation_after(0);
    EXPECT_THROW(buffer.resize(4096), std::exception);
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(buffer.data(), original) << "a resize that could not allocate must leave the original buffer owned, not dangling";
    EXPECT_EQ(buffer.size(), 16u) << "the reported size must still describe the buffer that is actually held";

    std::vector<int> result(16);
    buffer.copy_to(result.data(), 16);
    EXPECT_EQ(result, host) << "the surviving buffer must still hold its data";
}

TEST_F(BufferTest, ResizeToASmallerOrZeroSizeReleasesTheOldBuffer) {
    cuda_test::reset_allocation_count();
    {
        cuda::memory::Buffer<int> buffer(64);
        buffer.resize(0);
        EXPECT_EQ(buffer.data(), nullptr);
        EXPECT_EQ(buffer.size(), 0u);

        buffer.resize(32);
        EXPECT_NE(buffer.data(), nullptr);
        EXPECT_EQ(buffer.size(), 32u);
    }
    EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "every buffer resize replaced must be released exactly once";
}

TEST_F(BufferTest, CopyToHost) {
    cuda::memory::Buffer<int> buffer(5);
    std::vector<int> expected = {10, 20, 30, 40, 50};
    buffer.copy_from(expected.data(), 5);

    std::vector<int> result(5);
    buffer.copy_to(result.data(), 5);

    EXPECT_EQ(result, expected);
}

TEST_F(BufferTest, Release) {
    cuda::memory::Buffer<int> buffer(10);
    auto* data = buffer.data();
    int* released = buffer.release();

    EXPECT_EQ(released, data);
    EXPECT_EQ(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 0);

    cudaFree(released);
}

TEST_F(BufferSerialTest, DestructorFrees) {
    cuda_test::reset_allocation_count();
    {
        cuda::memory::Buffer<int> buffer(100);
        EXPECT_EQ(cuda_test::live_allocation_count(), 1);
    }
    EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "Destructor must release the buffer's device memory";
}

TEST_F(BufferTest, VoidBufferConstruction) {
    cuda::memory::Buffer<void> buffer(256);
    EXPECT_NE(buffer.data(), nullptr);
    EXPECT_EQ(buffer.size(), 256);
}

TEST_F(BufferTest, VoidBufferCopyFrom) {
    cuda::memory::Buffer<void> buffer(100);
    std::vector<char> host(100, 42);
    buffer.copy_from(host.data(), 100);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Read the bytes back; otherwise a no-op or wrong-direction copy would pass.
    std::vector<char> readback(100, 0);
    buffer.copy_to(readback.data(), 100);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (size_t i = 0; i < readback.size(); ++i) {
        ASSERT_EQ(readback[i], 42) << "byte " << i << " did not survive the round trip";
    }
}

TEST_F(BufferTest, VoidBufferRelease) {
    cuda::memory::Buffer<void> buffer(100);
    void* ptr = buffer.release();
    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(buffer.data(), nullptr);
    cudaFree(ptr);
}

class MemoryPoolTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(MemoryPoolTest, DefaultConstruction) {
    cuda::memory::MemoryPool::Config config;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.num_blocks(), 0);
    EXPECT_EQ(pool.total_allocated(), 0);
    EXPECT_EQ(pool.total_available(), 0);
}

TEST_F(MemoryPoolTest, PreallocatedBlocks) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 4;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.num_blocks(), 4);
    EXPECT_EQ(pool.total_available(), 1024 * 4);
}

TEST_F(MemoryPoolTest, AllocateFromPool) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    auto* ptr1 = pool.allocate(100);
    EXPECT_NE(ptr1, nullptr);
    EXPECT_EQ(pool.total_allocated(), 100);
    EXPECT_LT(pool.total_available(), 4096 * 2);

    auto* ptr2 = pool.allocate(200);
    EXPECT_NE(ptr2, nullptr);
    EXPECT_EQ(pool.total_allocated(), 300);

    EXPECT_NE(ptr1, ptr2);
}

// Accounting returns to zero and the fully released block serves the next request from its start.
TEST_F(MemoryPoolTest, DeallocateRestoresAccountingAndReusesTheBlock) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(100);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(pool.total_allocated(), 100u);
    EXPECT_EQ(pool.num_allocations(), 1u);

    pool.deallocate(first);

    EXPECT_EQ(pool.total_allocated(), 0u) << "accounting must return to zero";
    EXPECT_EQ(pool.total_available(), 4096u) << "the whole block is free again";
    EXPECT_EQ(pool.num_allocations(), 0u);

    void* second = pool.allocate(4000);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second, first) << "a fully released block must serve the next request from its beginning";
    pool.deallocate(second);
    EXPECT_EQ(pool.total_allocated(), 0u);
}

TEST_F(MemoryPoolTest, DeallocateReturnsMemory) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.total_available(), 4096);

    void* ptr = pool.allocate(100);
    const size_t available_before = pool.total_available();

    pool.deallocate(ptr);

    EXPECT_EQ(pool.total_allocated(), 0);
    EXPECT_EQ(pool.total_available(), 4096) << "deallocating the only allocation must restore the full block";
    EXPECT_EQ(pool.total_available(), available_before + 100);
}

TEST_F(MemoryPoolTest, FirstFitAllocation) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);

    void* ptr1 = pool.allocate(1000);
    pool.deallocate(ptr1);

    void* ptr2 = pool.allocate(500);
    EXPECT_NE(ptr2, nullptr);
}

TEST_F(MemoryPoolTest, NonThrowingPolicyReturnsNullOnDeviceAllocationFailure) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);
    pool.set_throw_on_failure(false);

    cuda_test::fail_allocation_after(0);
    void* ptr = reinterpret_cast<void*>(0x1);
    EXPECT_NO_THROW(ptr = pool.allocate(64));
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(ptr, nullptr);
    EXPECT_EQ(pool.num_blocks(), 0u);
    EXPECT_EQ(pool.total_available(), 0u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(MemoryPoolTest, NonThrowingPolicyReturnsNullWhenRestoringAShrunkBlockFails) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(100);
    ASSERT_NE(first, nullptr);
    pool.deallocate(first);
    pool.defragment();
    ASSERT_EQ(pool.num_blocks(), 1u);
    ASSERT_EQ(pool.total_available(), 100u);

    pool.set_throw_on_failure(false);
    cuda_test::fail_allocation_after(0);
    void* restored = reinterpret_cast<void*>(0x1);
    EXPECT_NO_THROW(restored = pool.allocate(200));
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(restored, nullptr);
    EXPECT_EQ(pool.num_blocks(), 1u);
    EXPECT_EQ(pool.total_available(), 100u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A request larger than one block must be refused with a throw (throw_on_failure defaults
// true), not silently overrun the block.
TEST_F(MemoryPoolTest, AllocateBeyondBlockSize) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 8;
    config.preallocate = false;

    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.num_blocks(), 0);

    EXPECT_THROW(pool.allocate(2048), std::runtime_error) << "a request larger than the block size must be refused, not handed a short block";

    // Nothing was handed out, so nothing is accounted for.
    EXPECT_EQ(pool.total_allocated(), 0u);
    EXPECT_EQ(pool.total_available(), 0u) << "a refused request must not credit or debit availability";
}

TEST_F(MemoryPoolTest, ExhaustPoolThenAllocate) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 256;
    config.max_blocks = 8;
    config.preallocate = false;

    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.num_blocks(), 0);

    pool.allocate(100);
    pool.allocate(200);

    EXPECT_EQ(pool.num_blocks(), 2);
}

TEST_F(MemoryPoolTest, AllocateZeroBytes) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);

    void* ptr = pool.allocate(0);
    EXPECT_EQ(ptr, nullptr);
}

TEST_F(MemoryPoolTest, DeallocateNullptr) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    size_t allocated_before = pool.total_allocated();

    pool.deallocate(nullptr);

    EXPECT_EQ(pool.total_allocated(), allocated_before);
}

TEST_F(MemoryPoolTest, ClearFreesAllBlocks) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    pool.allocate(1000);
    pool.allocate(2000);

    pool.clear();

    EXPECT_EQ(pool.num_blocks(), 0);
    EXPECT_EQ(pool.total_allocated(), 0);
    EXPECT_EQ(pool.total_available(), 0);
}

TEST_F(MemoryPoolTest, MoveConstructor) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = true;

    cuda::memory::MemoryPool pool1(config);
    pool1.allocate(100);

    cuda::memory::MemoryPool pool2(std::move(pool1));

    EXPECT_EQ(pool2.num_blocks(), 2);
    EXPECT_EQ(pool2.total_allocated(), 100);
}

TEST_F(MemoryPoolTest, MoveAssignment) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = true;

    cuda::memory::MemoryPool pool1(config);
    pool1.allocate(100);

    cuda::memory::MemoryPool pool2;
    pool2 = std::move(pool1);

    EXPECT_EQ(pool2.num_blocks(), 2);
    EXPECT_EQ(pool2.total_allocated(), 100);
}

TEST_F(MemoryPoolTest, NumAllocations) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);
    EXPECT_EQ(pool.num_allocations(), 0);

    pool.allocate(100);
    EXPECT_EQ(pool.num_allocations(), 1);

    pool.allocate(200);
    EXPECT_EQ(pool.num_allocations(), 2);

    void* ptr = pool.allocate(300);
    pool.deallocate(ptr);
    EXPECT_EQ(pool.num_allocations(), 2);
}

TEST_F(MemoryPoolTest, MultipleAllocationsSameBlock) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 1;
    config.preallocate = true;

    cuda::memory::MemoryPool pool(config);

    std::vector<void*> ptrs;
    for (int i = 0; i < 10; ++i) {
        ptrs.push_back(pool.allocate(50));
    }

    EXPECT_EQ(pool.num_blocks(), 1);
    EXPECT_EQ(pool.num_allocations(), 10);

    for (auto* ptr : ptrs) {
        pool.deallocate(ptr);
    }

    EXPECT_EQ(pool.num_allocations(), 0);
}

class UniquePtrTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

class UniquePtrSerialTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(UniquePtrTest, DefaultConstruction) {
    cuda::memory::unique_ptr<int> ptr;
    EXPECT_EQ(ptr.get(), nullptr);
    EXPECT_FALSE(ptr);
}

TEST_F(UniquePtrTest, OverflowingCountIsRejectedBeforeByteMultiplication) {
    EXPECT_THROW({ cuda::memory::unique_ptr<int> rejected(std::numeric_limits<size_t>::max()); }, std::length_error);
    EXPECT_THROW({ cuda::memory::unique_ptr<double> rejected(std::numeric_limits<size_t>::max() / 2 + 1); }, std::length_error);
}

TEST_F(UniquePtrTest, ConstructionWithSize) {
    cuda::memory::unique_ptr<int> ptr(100);
    EXPECT_NE(ptr.get(), nullptr);
    EXPECT_TRUE(ptr);
}

TEST_F(UniquePtrTest, GetReturnsPointer) {
    cuda::memory::unique_ptr<int> ptr(50);
    int* raw = ptr.get();
    EXPECT_NE(raw, nullptr);
}

TEST_F(UniquePtrTest, CopyConstructionDeleted) {
    cuda::memory::unique_ptr<int> ptr(10);
    EXPECT_FALSE(std::is_copy_constructible_v<cuda::memory::unique_ptr<int>>);
}

TEST_F(UniquePtrTest, MoveConstruction) {
    cuda::memory::unique_ptr<int> ptr1(100);
    auto* data = ptr1.get();

    cuda::memory::unique_ptr<int> ptr2(std::move(ptr1));

    EXPECT_EQ(ptr2.get(), data);
    EXPECT_EQ(ptr1.get(), nullptr);
}

TEST_F(UniquePtrTest, MoveAssignment) {
    cuda::memory::unique_ptr<int> ptr1(100);
    cuda::memory::unique_ptr<int> ptr2(50);
    auto* data = ptr1.get();

    ptr2 = std::move(ptr1);

    EXPECT_EQ(ptr2.get(), data);
    EXPECT_EQ(ptr1.get(), nullptr);
}

TEST_F(UniquePtrTest, Release) {
    cuda::memory::unique_ptr<int> ptr(100);
    auto* data = ptr.get();

    int* released = ptr.release();

    EXPECT_EQ(released, data);
    EXPECT_EQ(ptr.get(), nullptr);

    cudaFree(released);
}

TEST_F(UniquePtrTest, ResetWithNullptr) {
    cuda::memory::unique_ptr<int> ptr(100);
    ptr.reset(nullptr);
    EXPECT_EQ(ptr.get(), nullptr);
}

TEST_F(UniquePtrTest, BoolOperator) {
    cuda::memory::unique_ptr<int> empty;
    cuda::memory::unique_ptr<int> valid(100);

    EXPECT_FALSE(empty);
    EXPECT_TRUE(valid);
}

TEST_F(UniquePtrSerialTest, DestructorFrees) {
    cuda_test::reset_allocation_count();
    {
        cuda::memory::unique_ptr<int> ptr(100);
        EXPECT_EQ(cuda_test::live_allocation_count(), 1);
    }
    EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "Destructor must release the unique_ptr's device memory";
}

class ErrorHandlingTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(ErrorHandlingTest, InvalidSizeTrows) {
    EXPECT_THROW({ cuda::memory::Buffer<void> buffer(SIZE_MAX); }, cuda::device::CudaException);
    // A failed giant allocation can leave a sticky CUDA error that later tests
    // observe; drain the device error state so this negative test cannot poison
    // subsequent thrust/cub dispatch in the same process.
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(ErrorHandlingTest, BufferVoidInvalidSizeTrows) {
    EXPECT_THROW({ cuda::memory::Buffer<void> buffer(static_cast<size_t>(-1)); }, cuda::device::CudaException);
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

class ScopedMemoryPoolTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(ScopedMemoryPoolTest, DefaultConstruction) {
    cuda::memory::MemoryPool::Config config;
    config.preallocate = false;
    cuda::memory::ScopedMemoryPool scoped(config);
    auto& pool = scoped.get();
    EXPECT_EQ(pool.num_blocks(), 0);
}

TEST_F(ScopedMemoryPoolTest, AllocateTypedWithDataVerification) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool scoped(config);

    constexpr int N = 100;
    int* ptr = scoped.allocate<int>(N);
    ASSERT_NE(ptr, nullptr);

    std::vector<int> h_input(N);
    std::iota(h_input.begin(), h_input.end(), 1);
    CUDA_CHECK(cudaMemcpy(ptr, h_input.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<int> h_output(N);
    CUDA_CHECK(cudaMemcpy(h_output.data(), ptr, N * sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_output, h_input);

    scoped.deallocate<int>(ptr);
}

TEST_F(ScopedMemoryPoolTest, AllocateVoidWithDataVerification) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 8192;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool scoped(config);

    constexpr size_t N = 1000;
    void* ptr = scoped.allocate(N);
    ASSERT_NE(ptr, nullptr);

    std::vector<int> h_input(N);
    std::iota(h_input.begin(), h_input.end(), 42);
    CUDA_CHECK(cudaMemcpy(ptr, h_input.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<int> h_output(N);
    CUDA_CHECK(cudaMemcpy(h_output.data(), ptr, N * sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_output, h_input);

    scoped.deallocate(ptr);
}

TEST_F(ScopedMemoryPoolTest, AllocateAndReallocate) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool scoped(config);

    constexpr int N = 100;
    int* ptr1 = scoped.allocate<int>(N);
    ASSERT_NE(ptr1, nullptr);

    std::vector<int> h_data1(N, 77);
    CUDA_CHECK(cudaMemcpy(ptr1, h_data1.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    int* ptr2 = scoped.allocate<int>(N);
    ASSERT_NE(ptr2, nullptr);
    ASSERT_NE(ptr2, ptr1);

    std::vector<int> h_data2(N, 88);
    CUDA_CHECK(cudaMemcpy(ptr2, h_data2.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    scoped.deallocate<int>(ptr1);
    scoped.deallocate<int>(ptr2);
}

TEST_F(ScopedMemoryPoolTest, MoveConstructor) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool scoped1(config);
    scoped1.allocate(100);

    cuda::memory::ScopedMemoryPool scoped2(std::move(scoped1));

    EXPECT_EQ(scoped2.get().num_allocations(), 1);
}

TEST_F(ScopedMemoryPoolTest, MoveAssignment) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool scoped1(config);
    scoped1.allocate(100);

    cuda::memory::ScopedMemoryPool scoped2;
    scoped2 = std::move(scoped1);

    EXPECT_EQ(scoped2.get().num_allocations(), 1);
}

class BufferIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(BufferIntegrationTest, CopyFromPartialData) {
    cuda::memory::Buffer<int> buffer(10);
    std::vector<int> source = {1, 2, 3, 4, 5};
    buffer.copy_from(source.data(), 5);

    std::vector<int> result(10);
    buffer.copy_to(result.data(), 5);

    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(result[i], source[i]);
    }
}

TEST_F(BufferIntegrationTest, MultipleCopies) {
    cuda::memory::Buffer<int> buffer(100);

    for (int iter = 0; iter < 5; ++iter) {
        std::vector<int> input(100);
        std::iota(input.begin(), input.end(), iter * 100);
        buffer.copy_from(input.data(), 100);

        std::vector<int> output(100);
        buffer.copy_to(output.data(), 100);
        EXPECT_EQ(output, input);
    }
}

TEST_F(BufferIntegrationTest, LargeBufferTransfer) {
    constexpr size_t N = 1000000;
    cuda::memory::Buffer<int> buffer(N);

    std::vector<int> input(N);
    std::iota(input.begin(), input.end(), 1);
    buffer.copy_from(input.data(), N);

    std::vector<int> output(N);
    buffer.copy_to(output.data(), N);

    EXPECT_EQ(output, input);
    EXPECT_EQ(output[0], 1);
    EXPECT_EQ(output[N - 1], N);
}

class MemoryPoolStressTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(MemoryPoolStressTest, ManySmallAllocations) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1 << 20;
    config.max_blocks = 4;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    std::vector<void*> ptrs;
    for (int i = 0; i < 100; ++i) {
        ptrs.push_back(pool.allocate(100));
        ASSERT_NE(ptrs.back(), nullptr);
    }

    EXPECT_EQ(pool.num_allocations(), 100);

    for (auto* ptr : ptrs) {
        pool.deallocate(ptr);
    }

    EXPECT_EQ(pool.num_allocations(), 0);
}

TEST_F(MemoryPoolStressTest, DeallocateAllowsReallocation) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    void* ptr1 = pool.allocate(1000);
    ASSERT_NE(ptr1, nullptr);

    pool.deallocate(ptr1);

    void* ptr2 = pool.allocate(1000);
    ASSERT_NE(ptr2, nullptr);

    ptr1 = pool.allocate(1000);
    ASSERT_NE(ptr1, nullptr);

    pool.deallocate(ptr2);
    pool.deallocate(ptr1);

    EXPECT_EQ(pool.num_allocations(), 0);
}

TEST_F(MemoryPoolStressTest, MixedSizeAllocations) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    std::vector<std::pair<void*, size_t>> allocs;

    allocs.push_back({pool.allocate(100), 100});
    allocs.push_back({pool.allocate(500), 500});
    allocs.push_back({pool.allocate(1000), 1000});
    allocs.push_back({pool.allocate(200), 200});

    for (auto& [ptr, size] : allocs) {
        ASSERT_NE(ptr, nullptr);
    }

    pool.deallocate(allocs[1].first);
    pool.deallocate(allocs[3].first);

    allocs[1] = {pool.allocate(300), 300};
    allocs[3] = {pool.allocate(150), 150};

    EXPECT_GE(pool.num_allocations(), 4);

    for (auto& [ptr, size] : allocs) {
        pool.deallocate(ptr);
    }

    EXPECT_EQ(pool.num_allocations(), 0);
}

class UniquePtrIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(UniquePtrIntegrationTest, WriteAndReadData) {
    cuda::memory::unique_ptr<int> ptr(100);

    std::vector<int> input(100);
    std::iota(input.begin(), input.end(), 1);
    CUDA_CHECK(cudaMemcpy(ptr.get(), input.data(), 100 * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<int> output(100);
    CUDA_CHECK(cudaMemcpy(output.data(), ptr.get(), 100 * sizeof(int), cudaMemcpyDeviceToHost));

    EXPECT_EQ(output, input);
}

TEST_F(UniquePtrIntegrationTest, SwapWorks) {
    cuda::memory::unique_ptr<int> ptr1(50);
    cuda::memory::unique_ptr<int> ptr2(100);
    auto* data1 = ptr1.get();
    auto* data2 = ptr2.get();

    swap(ptr1, ptr2);

    EXPECT_EQ(ptr1.get(), data2);
    EXPECT_EQ(ptr2.get(), data1);
}

// Releasing an interior allocation must not rewind the block offset and hand out memory still
// owned by a live allocation; offset moves only when the last allocation is released.
TEST(MemoryPoolReuseTest, ReleasingAnInteriorAllocationDoesNotHandOutLiveMemory) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* a = pool.allocate(256);
    void* b = pool.allocate(256);
    void* c = pool.allocate(256);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);
    ASSERT_NE(a, b);
    ASSERT_NE(b, c);

    pool.deallocate(a);
    void* d = pool.allocate(256);
    ASSERT_NE(d, nullptr);
    EXPECT_NE(d, b) << "the new allocation landed on a live block";
    EXPECT_NE(d, c) << "the new allocation landed on a live block";

    pool.deallocate(b);
    pool.deallocate(c);
    pool.deallocate(d);
}

// An emptied block must be reused from its beginning.
TEST(MemoryPoolReuseTest, AnEmptyBlockIsReusedFromItsBeginning) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(256);
    ASSERT_NE(first, nullptr);
    pool.deallocate(first);

    void* second = pool.allocate(4000);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second, first) << "an emptied block must serve the next request from offset zero";
    pool.deallocate(second);
}

// A request larger than a block cannot be served; allocate() must throw rather than hand out a
// pointer beyond the block or wrap total_available.
TEST(MemoryPoolReuseTest, ARequestLargerThanABlockIsRefused) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    EXPECT_THROW(pool.allocate(8192), std::runtime_error) << "a request bigger than one block must not be served from it";

    EXPECT_EQ(pool.total_available(), 0u) << "no block should be allocated for a request that cannot be served";
    EXPECT_EQ(pool.total_allocated(), 0u);
    EXPECT_TRUE(pool.get_allocations_by_stream().empty()) << "a refused request must not leave a live allocation";

    // A request that does fit must still be served.
    void* ok = pool.allocate(4096);
    ASSERT_NE(ok, nullptr);
    pool.deallocate(ok);
}

// allocate/release/allocate of the same size must reuse the block without another cudaMalloc.
TEST(MemoryPoolReuseTest, AllocateReleaseAllocateReusesTheSameBlock) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(256);
    ASSERT_NE(first, nullptr);
    pool.deallocate(first);

    void* second = pool.allocate(256);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second, first) << "the pool must hand back the address it just took";

    // One block was ever allocated: the release must not have cost a fresh cudaMalloc.
    const auto metrics = pool.get_metrics();
    EXPECT_EQ(metrics.misses, 1u) << "the first request missed; the second must not";
    EXPECT_EQ(metrics.hits, 1u) << "the second request must be served from the pool";
    EXPECT_EQ(pool.num_blocks(), 1u) << "no second block should have been allocated";

    pool.deallocate(second);
}

// A double release must be a no-op, not corrupt accounting or let one address serve two callers.
TEST(MemoryPoolReuseTest, ReleasingTheSamePointerTwiceIsANoOp) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(256);
    ASSERT_NE(first, nullptr);
    pool.deallocate(first);
    pool.deallocate(first);

    EXPECT_EQ(pool.total_allocated(), 0u) << "the second release must not drive the count negative";

    void* a = pool.allocate(256);
    void* b = pool.allocate(256);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_NE(a, b) << "a double release must not let one address serve two live allocations";

    pool.deallocate(a);
    pool.deallocate(b);
}

// defragment() moves live allocations without notifying callers, so it must be refused while
// anything is live.
TEST(MemoryPoolReuseTest, DefragmentLeavesLiveAllocationsAlone) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* a = pool.allocate(1000);
    ASSERT_NE(a, nullptr);
    CUDA_CHECK(cudaMemset(a, 0xAB, 1000));
    const size_t available_before = pool.total_available();

    pool.defragment();

    // The caller's pointer must still refer to its own data.
    unsigned char probe = 0;
    ASSERT_EQ(cudaMemcpy(&probe, a, 1, cudaMemcpyDeviceToHost), cudaSuccess) << "defragment() must not move memory a live allocation points into";
    EXPECT_EQ(probe, 0xAB) << "the data must be unchanged";
    EXPECT_EQ(pool.total_available(), available_before) << "nothing should have been reclaimed while in use";

    pool.deallocate(a);
}

// Move must transfer counters and failure policy along with the blocks.
TEST(MemoryPoolReuseTest, MoveTransfersCountersAndFailurePolicy) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = false;

    cuda::memory::MemoryPool source(config);
    source.set_throw_on_failure(false);
    ASSERT_NE(source.allocate(1000), nullptr);
    ASSERT_NE(source.allocate(2000), nullptr);

    const auto before = source.get_metrics();
    EXPECT_EQ(before.hits, 1u);
    EXPECT_EQ(before.misses, 1u);
    const size_t peak = before.peak_allocated_bytes;

    cuda::memory::MemoryPool moved(std::move(source));

    const auto after = moved.get_metrics();
    EXPECT_EQ(after.hits, before.hits) << "the hit count belongs to the blocks that moved";
    EXPECT_EQ(after.misses, before.misses);
    EXPECT_EQ(after.peak_allocated_bytes, peak);
    EXPECT_EQ(moved.total_allocated(), 3000u);
    EXPECT_FALSE(moved.get_throw_on_failure()) << "a caller that turned exceptions off must not get them back across a move";
}

TEST(MemoryPoolReuseTest, MoveAssignmentTransfersCountersAndFailurePolicy) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = false;

    cuda::memory::MemoryPool source(config);
    source.set_throw_on_failure(false);
    ASSERT_NE(source.allocate(1000), nullptr);
    const auto before = source.get_metrics();

    cuda::memory::MemoryPool target(config);
    target = std::move(source);

    const auto after = target.get_metrics();
    EXPECT_EQ(after.hits, before.hits);
    EXPECT_EQ(after.misses, before.misses);
    EXPECT_EQ(after.peak_allocated_bytes, before.peak_allocated_bytes);
    EXPECT_FALSE(target.get_throw_on_failure());
}

// num_active_streams must match get_allocations_by_stream(): count distinct streams across
// live allocations, not the last stream tagged on a shared block.
TEST(MemoryPoolReuseTest, ActiveStreamCountMatchesThePerStreamBreakdown) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 8;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    EXPECT_NE(pool.allocate(256, 0), nullptr);
    EXPECT_NE(pool.allocate(256, 1), nullptr);
    EXPECT_NE(pool.allocate(256, 2), nullptr);
    EXPECT_NE(pool.allocate(256, 1), nullptr);

    const auto by_stream = pool.get_allocations_by_stream();
    const auto metrics = pool.get_metrics();

    EXPECT_EQ(by_stream.size(), 3u) << "three distinct streams hold allocations";
    EXPECT_EQ(static_cast<size_t>(metrics.num_active_streams), by_stream.size()) << "the metric must count the same streams the breakdown reports";
    EXPECT_EQ(pool.num_blocks(), 1u) << "all four allocations fit one block, which is what hid the bug";
}

// Exercise get_metrics()/accessors concurrently with allocate/deallocate. Wait for the reader
// to complete a snapshot before starting the worker instead of assuming the scheduler runs it;
// the reader loops until the worker finishes.
TEST(MemoryPoolConcurrencyTest, MetricsAndAllocationCanRunAtTheSameTime) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 256;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    std::atomic<bool> stop {false};
    std::atomic<long> reads {0};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            const auto metrics = pool.get_metrics();
            (void)metrics;
            (void)pool.total_allocated();
            (void)pool.total_available();
            (void)pool.num_blocks();
            ++reads;
        }
    });

    const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds {5};
    while (reads.load() == 0 && std::chrono::steady_clock::now() < wait_until) {
        std::this_thread::yield();
    }
    EXPECT_GT(reads.load(), 0L) << "the reader must be able to complete a snapshot at all";

    std::thread worker([&] {
        for (int i = 0; i < 2000; ++i) {
            void* p = pool.allocate(64);
            if (p != nullptr) {
                pool.deallocate(p);
            }
        }
    });
    worker.join();
    stop = true;
    reader.join();

    EXPECT_EQ(pool.total_allocated(), 0u) << "everything was released";
}

// A failed preallocation must release blocks already taken, since a throwing constructor does
// not run its destructor. Count allocations through the wrapper so the check is independent
// of other device activity.
TEST(MemoryPoolExceptionSafetyTest, AFailedPreallocationReleasesTheBlocksItAlreadyTook) {
    using namespace cuda::memory;

    MemoryPool::Config config;
    config.block_size = 1u << 20;
    config.max_blocks = 4;
    config.preallocate = true;

    cuda_test::reset_allocation_count();

    // Let the first block through, fail the second.
    cuda_test::fail_allocation_after(1);
    EXPECT_THROW((void)MemoryPool(config), std::exception) << "a failed preallocation must surface, not be swallowed";
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "the block allocated before the failure must be released, not left with no owner";
}
