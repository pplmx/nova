/**
 * @file move_semantics_audit_test.cpp
 * @brief Types that free resources must not be silently movable
 */

#include <cuda/neural/sync_batch_norm.h>
#include <cuda/inference/block_manager.h>
#include <cuda/memory/unique_ptr.h>
#include <cuda/stream/stream.h>
#include <cuda/stream/event.h>
#include <cuda/production/priority_stream.h>

#include <gtest/gtest.h>

#include <type_traits>

namespace move_semantics_audit_test {

    // Each class owns resources freed by its destructor; defaulted moves would leave two
    // owners of one handle.
    static_assert(!std::is_move_constructible_v<cuda::neural::SyncBatchNorm>, "SyncBatchNorm frees nine buffers in its destructor");
    static_assert(!std::is_move_assignable_v<cuda::neural::SyncBatchNorm>);

    // BlockManager holds a std::shared_mutex, which makes its defaulted move implicitly deleted.
    // The assertion documents the conclusion rather than the declaration.
    static_assert(!std::is_move_constructible_v<cuda::inference::BlockManager>, "BlockManager's shared_mutex member deletes the defaulted move");
    static_assert(!std::is_move_assignable_v<cuda::inference::BlockManager>);

    // These two are move-only by design: their moves null the source, so exactly one owner
    // survives. The contrast with the deleted cases above is the point.
    static_assert(std::is_move_constructible_v<cuda::memory::unique_ptr<float>>);
    static_assert(!std::is_copy_constructible_v<cuda::memory::unique_ptr<float>>);
    static_assert(std::is_move_constructible_v<cuda::stream::Stream>);
    static_assert(!std::is_copy_constructible_v<cuda::stream::Stream>);
    static_assert(std::is_move_constructible_v<cuda::stream::Event>);
    static_assert(!std::is_copy_constructible_v<cuda::stream::Event>);

    TEST(MoveSemanticsAuditTest, TheAuditHolds) {
        // Keeps the audit visible in a test run; the real check is the static_asserts above.
        SUCCEED();
    }

}  // namespace move_semantics_audit_test
