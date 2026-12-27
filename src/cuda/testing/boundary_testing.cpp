#include "cuda/testing/boundary_testing.h"

#include <cuda_runtime.h>

namespace cuda::testing {

    namespace {

        /// Computes block.x * block.y * block.z in size_t without unsigned overflow.
        /// Returns false for any zero dimension or a product that overflows size_t.
        bool checked_block_total(dim3 block, size_t& total) {
            if (block.x == 0 || block.y == 0 || block.z == 0) {
                return false;
            }
            size_t product = static_cast<size_t>(block.x);
            const auto multiply = [&product](unsigned int dim) {
                if (product > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
                    return false;
                }
                product *= static_cast<size_t>(dim);
                return true;
            };
            if (!multiply(block.y) || !multiply(block.z)) {
                return false;
            }
            total = product;
            return total > 0;
        }

    }  // namespace

    std::vector<BoundaryCondition> BoundaryConditionTest::get_cuda_boundaries() {
        std::vector<BoundaryCondition> boundaries;

        auto memory = get_memory_boundaries();
        auto alignment = get_alignment_boundaries();
        auto compute = get_compute_boundaries();

        boundaries.insert(boundaries.end(), memory.begin(), memory.end());
        boundaries.insert(boundaries.end(), alignment.begin(), alignment.end());
        boundaries.insert(boundaries.end(), compute.begin(), compute.end());

        return boundaries;
    }

    std::vector<BoundaryCondition> BoundaryConditionTest::get_memory_boundaries() {
        return {
            {"min_allocation", 1, true, "Minimum 1 byte allocation", BoundaryKind::Allocation},
            {"max_allocation_1gb", 1UL << 30, true, "1 GB allocation", BoundaryKind::Allocation},
            {"zero_allocation", 0, false, "Zero-byte allocation should fail", BoundaryKind::Allocation},
            {"overflow_allocation", SIZE_MAX, false, "Overflow allocation should fail", BoundaryKind::Allocation},
        };
    }

    std::vector<BoundaryCondition> BoundaryConditionTest::get_alignment_boundaries() {
        return {
            {"256_byte_alignment", CUDA_MEMORY_ALIGNMENT, true, "256-byte alignment", BoundaryKind::Alignment},
            {"warp_aligned", CUDA_WARP_SIZE, true, "Warp-size alignment", BoundaryKind::Alignment},
            {"misaligned", 255, false, "Misaligned access should fail", BoundaryKind::Alignment},
            {"page_aligned", 4096, true, "Page-size alignment", BoundaryKind::Alignment},
        };
    }

    std::vector<BoundaryCondition> BoundaryConditionTest::get_compute_boundaries() {
        return {
            {"max_threads_per_block", CUDA_MAX_THREADS_PER_BLOCK, true, "Max threads per block", BoundaryKind::Compute},
            {"warp_size", CUDA_WARP_SIZE, true, "Warp size boundary", BoundaryKind::Compute},
            {"max_blocks_per_sm", CUDA_MAX_BLOCKS_PER_SM, true, "Max blocks per SM", BoundaryKind::Compute},
            {"oversubscribed_grid", 65535ULL * 65535, false, "Oversubscribed grid", BoundaryKind::Compute},
        };
    }

    bool BoundaryConditionTest::test_allocation(size_t size) {
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, size);

        if (err == cudaSuccess && ptr != nullptr) {
            cudaFree(ptr);
            return true;
        }

        if (err != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return false;
    }

    bool BoundaryConditionTest::test_alignment(size_t alignment) {
        // An alignment value is valid when it is a non-zero power of two.
        return alignment != 0 && (alignment & (alignment - 1)) == 0;
    }

    bool BoundaryConditionTest::test_grid_size(dim3 grid) {
        return grid.x <= 65535 && grid.y <= 65535 && grid.z <= 65535;
    }

    bool BoundaryConditionTest::test_block_size(dim3 block) {
        size_t total_threads = 0;
        return checked_block_total(block, total_threads) && total_threads <= CUDA_MAX_THREADS_PER_BLOCK;
    }

    bool BoundaryConditionTest::test_shared_memory(size_t bytes) {
        return bytes <= 48 * 1024;
    }

    std::vector<BoundaryConditionTest::TestResult> BoundaryConditionTest::run_all_boundaries() {
        std::vector<TestResult> results;

        auto boundaries = get_cuda_boundaries();
        for (const auto& bc : boundaries) {
            TestResult result;
            result.condition_name = bc.name;

            // Dispatch on the condition's kind so each expectation checks its own property.
            bool succeeded = false;
            switch (bc.kind) {
                case BoundaryKind::Allocation:
                    succeeded = test_allocation(bc.value);
                    break;
                case BoundaryKind::Alignment:
                    succeeded = test_alignment(bc.value);
                    break;
                case BoundaryKind::Compute:
                    if (bc.value <= CUDA_MAX_THREADS_PER_BLOCK) {
                        succeeded = test_block_size(dim3 {static_cast<unsigned int>(bc.value), 1, 1});
                    } else {
                        const unsigned int grid_x = bc.value > 65535 ? 65536u : static_cast<unsigned int>(bc.value);
                        succeeded = test_grid_size(dim3 {grid_x, 1, 1});
                    }
                    break;
                case BoundaryKind::SharedMemory:
                    succeeded = test_shared_memory(bc.value);
                    break;
            }

            if (succeeded) {
                result.passed = bc.should_succeed;
                result.error_message = bc.should_succeed ? nullptr : "Unexpectedly succeeded";
            } else {
                result.passed = !bc.should_succeed;
                result.error_message = !bc.should_succeed ? nullptr : "Unexpectedly failed";
            }

            results.push_back(result);
        }

        return results;
    }

    namespace {

        /// Runs only the conditions of one kind.
        std::vector<BoundaryConditionTest::TestResult> run_kind(BoundaryKind kind) {
            BoundaryConditionTest test;
            const auto all = test.run_all_boundaries();
            const auto boundaries = BoundaryConditionTest::get_cuda_boundaries();

            std::vector<BoundaryConditionTest::TestResult> filtered;
            filtered.reserve(boundaries.size());
            for (size_t i = 0; i < boundaries.size() && i < all.size(); ++i) {
                if (boundaries[i].kind == kind) {
                    filtered.push_back(all[i]);
                }
            }
            return filtered;
        }

    }  // namespace

    std::vector<BoundaryConditionTest::TestResult> test_memory_boundaries() {
        return run_kind(BoundaryKind::Allocation);
    }

    std::vector<BoundaryConditionTest::TestResult> test_alignment_boundaries() {
        return run_kind(BoundaryKind::Alignment);
    }

    std::vector<BoundaryConditionTest::TestResult> test_warp_boundaries() {
        std::vector<BoundaryConditionTest::TestResult> results;

        BoundaryConditionTest::TestResult r1;
        r1.condition_name = "warp_aligned";
        r1.passed = is_warp_aligned(CUDA_WARP_SIZE);
        r1.error_message = nullptr;
        results.push_back(r1);

        BoundaryConditionTest::TestResult r2;
        r2.condition_name = "warp_misaligned";
        r2.passed = !is_warp_aligned(CUDA_WARP_SIZE + 1);
        r2.error_message = nullptr;
        results.push_back(r2);

        return results;
    }

    std::vector<BoundaryConditionTest::TestResult> test_sm_boundaries() {
        return run_kind(BoundaryKind::Compute);
    }

    bool is_warp_aligned(size_t size) {
        return (size & (CUDA_WARP_SIZE - 1)) == 0;
    }

    bool is_memory_aligned(const void* ptr) {
        return (reinterpret_cast<uintptr_t>(ptr) & (CUDA_MEMORY_ALIGNMENT - 1)) == 0;
    }

    bool is_valid_block_size(dim3 block) {
        size_t total_threads = 0;
        return checked_block_total(block, total_threads) && total_threads <= CUDA_MAX_THREADS_PER_BLOCK;
    }

}  // namespace cuda::testing
