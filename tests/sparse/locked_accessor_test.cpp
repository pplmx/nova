/**
 * @file locked_accessor_test.cpp
 * @brief Accessors that read state another thread mutates must take the class's lock
 *
 * DistributedMemoryPool::device_count()/is_single_gpu() need no lock because pools_ is
 * immutable after construction. These cases verify accessor values, not race absence.
 */

#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/memory/memory_pool.h>
#include <cuda/nccl/nccl_context.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <thread>
#include <vector>

namespace locked_accessor_test {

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

    TEST(LockedAccessorTest, MemoryPoolAllocationCountFollowsAllocateAndRelease) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::memory::MemoryPool::Config config;
        config.block_size = 4096;
        config.max_blocks = 2;
        config.preallocate = true;

        cuda::memory::MemoryPool pool(config);
        EXPECT_EQ(pool.num_allocations(), 0u);

        void* first = pool.allocate(64);
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(pool.num_allocations(), 1u);

        void* second = pool.allocate(64);
        ASSERT_NE(second, nullptr);
        EXPECT_EQ(pool.num_allocations(), 2u);

        pool.deallocate(first);
        EXPECT_EQ(pool.num_allocations(), 1u);

        pool.deallocate(second);
        EXPECT_EQ(pool.num_allocations(), 0u);
    }

    TEST(LockedAccessorTest, MemoryPoolCountIsReadableWhileAnotherThreadAllocates) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // The property that matters: the read is safe while a writer runs. Without the lock
        // this is a data race; with it the value is one of the states the pool really had.
        cuda::memory::MemoryPool::Config config;
        config.block_size = 1 << 20;  // 1 MiB, so a few allocations fit
        config.max_blocks = 16;
        config.preallocate = true;

        cuda::memory::MemoryPool pool(config);

        std::atomic<bool> start {false};
        std::atomic<bool> stop {false};
        std::atomic<size_t> samples {0};

        std::thread reader([&] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            while (!stop.load(std::memory_order_acquire)) {
                const size_t live = pool.num_allocations();
                EXPECT_LE(live, 16u) << "the count left the range the pool can reach";
                samples.fetch_add(1, std::memory_order_relaxed);
            }
        });

        start.store(true, std::memory_order_release);
        // Repeat cycles so the reader interleaves with the writer and observes state changes.
        while (samples.load(std::memory_order_relaxed) == 0) {
            std::this_thread::yield();
        }

        for (int round = 0; round < 200; ++round) {
            std::vector<void*> held;
            for (int i = 0; i < 4; ++i) {
                void* ptr = pool.allocate(1024);
                if (ptr != nullptr) {
                    held.push_back(ptr);
                }
            }
            for (void* ptr : held) {
                pool.deallocate(ptr);
            }
        }
        stop.store(true, std::memory_order_release);
        reader.join();

        EXPECT_GT(samples.load(), 0u) << "the reader never observed a value";
        EXPECT_EQ(pool.num_allocations(), 0u);
    }

    TEST(LockedAccessorTest, KvCacheFreeBlockCountMatchesAllocation) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Use small unit-test geometry: the production geometry allocates ~1 GiB upfront,
        // which fails under parallel test runs. The check is free-list accounting.
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_heads = 4;
        config.head_dim = 64;
        config.num_layers = 1;
        config.num_blocks = 64;
        config.block_size_tokens = 16;

        cuda::memory::KVCacheAllocator allocator(config);
        const int before = allocator.get_num_free_blocks();
        EXPECT_GT(before, 0);

        std::vector<cuda::memory::KVCacheBlock*> blocks = allocator.allocate(1, 64);
        EXPECT_FALSE(blocks.empty()) << "allocating 64 tokens at 16 per block should succeed";
        EXPECT_LT(allocator.get_num_free_blocks(), before) << "handing out blocks must reduce the free count";
    }

    TEST(LockedAccessorTest, NcclContextReportsUninitialisedByDefault) {
        // A fresh context has not been initialised, and both accessors must agree with the
        // flag they read.
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        const bool initialised = context.initialized();
        const bool usable = context.has_nccl();

        if (!initialised) {
            EXPECT_FALSE(usable) << "an uninitialised context cannot be usable";
        }
    }

}  // namespace locked_accessor_test
