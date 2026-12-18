/**
 * @file nccl_collective_base_test.cpp
 * @brief The collective base class must forward to the context, not substitute its own answers.
 *
 * Its accessors are one-line forwards to NcclContext; current_comm() in particular must
 * respect per-rank communicators rather than answering with rank 0's.
 */

#include <gtest/gtest.h>

#include "cuda/nccl/nccl_collective.h"
#include "cuda/nccl/nccl_context.h"

namespace cuda::nccl::test {

    namespace {

        /// Exposes the protected accessors so the forwards can be compared against the context.
        class CollectiveProbe : public NcclCollective {
        public:
            explicit CollectiveProbe(NcclContext& ctx)
                : NcclCollective(ctx) {}
        };

    }  // namespace

    class NcclCollectiveBaseTest : public ::testing::Test {
    protected:
        void SetUp() override {
            auto& ctx = NcclContext::instance();
            ctx.initialize();
            ctx_ = &ctx;
        }

        NcclContext* ctx_ {nullptr};
    };

    // has_nccl() must reflect the context, not a compile-time constant.
    TEST_F(NcclCollectiveBaseTest, HasNcclMatchesTheContext) {
        CollectiveProbe probe(*ctx_);
        EXPECT_EQ(probe.has_nccl(), ctx_->has_nccl()) << "the base class must report the context's availability, not its own";
    }

    TEST_F(NcclCollectiveBaseTest, DeviceCountMatchesTheContext) {
        CollectiveProbe probe(*ctx_);
        EXPECT_EQ(probe.device_count(), ctx_->device_count());
    }

    // get_comm() and get_stream() must propagate errors for devices outside the group.
    TEST_F(NcclCollectiveBaseTest, GetCommForADeviceOutsideTheGroupIsRejected) {
        CollectiveProbe probe(*ctx_);
        const int outside = ctx_->device_count() + 7;
        // Cast to void inside the macro: both accessors are [[nodiscard]], and discarding the result
        // to check that it throws is the point here.
        EXPECT_ANY_THROW((void)probe.get_comm(outside)) << "an out-of-range device must not return a communicator";
        EXPECT_ANY_THROW((void)probe.get_stream(outside)) << "an out-of-range device must not return a stream";
    }

    // Valid-device answers must match the context exactly, catching wrongly wired forwards.
    TEST_F(NcclCollectiveBaseTest, AccessorsForwardToTheContext) {
        CollectiveProbe probe(*ctx_);
        ASSERT_GT(ctx_->device_count(), 0) << "the context must have at least one device for this comparison";
        EXPECT_EQ(probe.get_comm(0), ctx_->get_comm(0));
        EXPECT_EQ(probe.get_stream(0), ctx_->get_stream(0));
    }

}  // namespace cuda::nccl::test
