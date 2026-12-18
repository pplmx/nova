/**
 * @file memory_pool_release_test.cpp
 * @brief Contracts for what MemoryPool does with a fully released block
 */

#include <cuda/memory/memory_pool.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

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

        MemoryPool::Config small_config() {
            MemoryPool::Config config;
            config.block_size = 4096;
            config.max_blocks = 2;
            config.preallocate = true;
            return config;
        }

    }  // namespace

    // A fully released block must remain usable and be freed on pool destruction.
    TEST(MemoryPoolReleaseTest, AFullyReleasedBlockStaysUsable) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        MemoryPool pool(small_config());
        const size_t available_before = pool.total_available();

        void* first = pool.allocate(100);
        ASSERT_NE(first, nullptr);
        pool.deallocate(first);

        EXPECT_EQ(pool.total_available(), available_before) << "releasing must restore the pool's accounting";

        // The block must serve the next request rather than have its pointer cleared on
        // release.
        void* second = pool.allocate(100);
        ASSERT_NE(second, nullptr) << "the pool could not reuse the block it had just taken back";
        EXPECT_EQ(pool.total_allocated(), 100u);

        pool.deallocate(second);
        EXPECT_EQ(pool.total_allocated(), 0u);
    }

    TEST(MemoryPoolReleaseTest, ReuseDoesNotGrowThePool) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Repeated requests must reuse the same block rather than allocating new ones.
        MemoryPool pool(small_config());
        const size_t blocks_after_construction = pool.num_blocks();

        for (int i = 0; i < 20; ++i) {
            void* ptr = pool.allocate(100);
            ASSERT_NE(ptr, nullptr) << "iteration " << i;
            pool.deallocate(ptr);
        }

        EXPECT_EQ(pool.num_blocks(), blocks_after_construction) << "repeated allocate/release cycles grew the pool instead of reusing a block";
    }

    TEST(MemoryPoolReleaseTest, DeallocatingMoreThanWasTakenIsRejected) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Deallocating an unknown pointer must not change the accounting.
        MemoryPool pool(small_config());
        void* ptr = pool.allocate(100);
        ASSERT_NE(ptr, nullptr);
        const size_t available = pool.total_available();

        pool.deallocate(nullptr);
        EXPECT_EQ(pool.total_available(), available) << "deallocating null must be a no-op";

        // A pointer the pool does not know about.
        int unrelated = 0;
        pool.deallocate(&unrelated);
        EXPECT_EQ(pool.total_available(), available) << "deallocating a foreign pointer must be a no-op";

        pool.deallocate(ptr);
    }

    TEST(MemoryPoolReleaseTest, ZeroByteAllocationIsRefused) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        MemoryPool pool(small_config());
        const size_t available = pool.total_available();

        EXPECT_EQ(pool.allocate(0), nullptr) << "a zero-byte request has nothing to hand out";
        EXPECT_EQ(pool.total_available(), available) << "a refused request must not consume pool capacity";
    }

    TEST(MemoryPoolReleaseTest, ReleaseThenUseAcrossManyBlocks) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Exercise several blocks so the block-index bookkeeping is covered, not just the
        // single-block path.
        MemoryPool::Config config = small_config();
        config.max_blocks = 4;

        MemoryPool pool(config);
        std::vector<void*> pointers;
        for (int i = 0; i < 4; ++i) {
            void* ptr = pool.allocate(64);
            ASSERT_NE(ptr, nullptr) << "allocation " << i;
            pointers.push_back(ptr);
        }

        // Release in reverse so each block's offset returns to zero in turn.
        for (auto it = pointers.rbegin(); it != pointers.rend(); ++it) {
            pool.deallocate(*it);
        }
        EXPECT_EQ(pool.total_allocated(), 0u);

        // And the pool still works afterwards.
        void* again = pool.allocate(64);
        ASSERT_NE(again, nullptr);
        pool.deallocate(again);
    }

}  // namespace cuda::memory::test
