#include <gtest/gtest.h>
#include "cuda/memory/memory_pool.h"

#include "cuda_alloc_injection.h"

#include <cstdint>

class MemoryPoolMetricsTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(MemoryPoolMetricsTest, InitialMetricsAreZero) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    auto metrics = pool.get_metrics();

    EXPECT_EQ(metrics.hits, 0);
    EXPECT_EQ(metrics.misses, 0);
}

// The destructor is implicitly noexcept, so a failing cudaFree must be ignored rather than
// reach std::terminate. fail_free_after() injects cudaErrorInvalidValue without tearing down
// the process context.
TEST_F(MemoryPoolMetricsTest, DestructorDoesNotThrowWhenAFreeFails) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = false;

    auto* pool = new cuda::memory::MemoryPool(config);
    pool->allocate(1024);  // now owns a real block

    // Every free from here on fails, so the pool's destructor hits the failure it must survive.
    cuda_test::fail_free_after(0);
    EXPECT_NO_THROW(delete pool) << "teardown must not throw out of a noexcept destructor";
    cuda_test::stop_failing_frees();

    // The context is untouched, so the device still works for the remaining cases.
    EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
}

// synchronize() waits on the default stream while allocation stream ids remain accounted for.
TEST_F(MemoryPoolMetricsTest, SynchronizeAndStreamAccounting) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 2;
    config.preallocate = false;

    cuda::memory::MemoryPool pool(config);
    auto* p = pool.allocate(1024, /*stream_id=*/7);
    ASSERT_NE(p, nullptr);

    EXPECT_NO_THROW(pool.synchronize());

    // The id passed to allocate() is recorded for per-stream accounting.
    const auto by_stream = pool.get_allocations_by_stream();
    ASSERT_TRUE(by_stream.count(7)) << "the allocation was made on stream 7 and must be recorded there";
    EXPECT_GT(by_stream.at(7), 0u);

    pool.deallocate(p);
}

TEST_F(MemoryPoolMetricsTest, AllocateIncrementsMisses) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    auto* ptr = pool.allocate(256);
    auto metrics = pool.get_metrics();

    EXPECT_EQ(metrics.misses, 1);
    EXPECT_EQ(metrics.hits, 0);

    pool.deallocate(ptr);
}

// Preallocating blocks is setup, not a request, so the miss counters start at zero.
TEST_F(MemoryPoolMetricsTest, PreallocationIsNotCountedAsAMiss) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 4;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    const auto before = pool.get_metrics();
    EXPECT_EQ(before.misses, 0) << "no request has been made; filling the pool is not a miss";
    EXPECT_EQ(before.hits, 0);

    auto* p = pool.allocate(1024);
    ASSERT_NE(p, nullptr);

    const auto after = pool.get_metrics();
    EXPECT_EQ(after.misses, 0) << "the request was served from a preallocated block";
    EXPECT_EQ(after.hits, 1) << "and it counts as a hit";

    pool.deallocate(p);
}

TEST_F(MemoryPoolMetricsTest, MultipleAllocationsFromSameBlock) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 1;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    // A miss is a request that found no block with room; no request has been made yet, so it is 0.
    auto metrics_before = pool.get_metrics();
    EXPECT_EQ(metrics_before.misses, 0) << "nothing has been requested yet";
    EXPECT_EQ(metrics_before.hits, 0);

    auto* ptr1 = pool.allocate(256);
    auto metrics_after1 = pool.get_metrics();
    EXPECT_GE(metrics_after1.hits, 0);

    auto* ptr2 = pool.allocate(256);
    auto metrics_after2 = pool.get_metrics();
    EXPECT_GE(metrics_after2.hits, metrics_after1.hits);

    pool.deallocate(ptr1);
    pool.deallocate(ptr2);
}

TEST_F(MemoryPoolMetricsTest, ClearResetsMetrics) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 2;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    auto* ptr = pool.allocate(256);
    pool.deallocate(ptr);

    auto metrics_before_clear = pool.get_metrics();
    // Verify clear() actually resets previously non-zero counters.
    EXPECT_GT(metrics_before_clear.misses, 0u) << "a cold pool must record at least one miss before clear() is meaningful";

    pool.clear();

    auto metrics_after_clear = pool.get_metrics();
    EXPECT_EQ(metrics_after_clear.hits, 0);
    EXPECT_EQ(metrics_after_clear.misses, 0);
}

TEST_F(MemoryPoolMetricsTest, DefragmentCompactsMemory) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 1;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    auto* ptr1 = pool.allocate(512);
    auto* ptr2 = pool.allocate(256);

    pool.deallocate(ptr1);

    EXPECT_NO_THROW(pool.defragment());

    EXPECT_TRUE(ptr2 != nullptr);

    pool.deallocate(ptr2);
}

TEST_F(MemoryPoolMetricsTest, TypedAllocationsHonorTypeAlignment) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 4096;
    config.max_blocks = 1;
    config.preallocate = true;
    cuda::memory::ScopedMemoryPool pool(config);

    char* first = pool.allocate<char>(1);
    ASSERT_NE(first, nullptr);
    double* second = pool.allocate<double>(1);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(second) % alignof(double), 0u) << "a typed allocation after an odd-sized request must still be aligned";

    pool.deallocate(second);
    pool.deallocate(first);
}

TEST_F(MemoryPoolMetricsTest, PartialFreeDoesNotOverstateAvailableBytes) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 1;
    config.preallocate = false;
    cuda::memory::MemoryPool pool(config);

    void* first = pool.allocate(256);
    void* second = pool.allocate(256);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    pool.deallocate(first);

    EXPECT_EQ(pool.total_available(), 512u) << "only the tail above the bump offset is available until the block empties";
    EXPECT_EQ(pool.get_metrics().fragmentation_bytes, 256u) << "the freed interior slot is fragmentation, not available capacity";
    EXPECT_THROW((void)pool.allocate(600), std::runtime_error);

    pool.deallocate(second);
    EXPECT_EQ(pool.total_available(), 1024u);
}

TEST_F(MemoryPoolMetricsTest, FreshPreallocatedPoolHasNoFragmentation) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 2;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    const auto metrics = pool.get_metrics();
    EXPECT_EQ(metrics.fragmentation_bytes, 0u);
    EXPECT_DOUBLE_EQ(metrics.fragmentation_percent, 0.0);
}

TEST_F(MemoryPoolMetricsTest, FragmentationPercentageCalculated) {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1024;
    config.max_blocks = 1;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    pool.allocate(512);

    auto metrics = pool.get_metrics();

    EXPECT_GE(metrics.fragmentation_percent, 0.0);
    EXPECT_LE(metrics.fragmentation_percent, 100.0);
}
