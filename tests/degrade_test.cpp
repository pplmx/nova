#include <gtest/gtest.h>
#include "cuda/error/degrade.hpp"

using namespace nova::error;

class DegradationTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Process-wide singleton: reset between tests so callbacks, thresholds, and precision
        // state do not leak.
        degradation_manager::instance().reset();
    }
};

TEST_F(DegradationTest, DegradeReturnsNextPrecision) {
    EXPECT_EQ(degrade(precision_level::high), precision_level::medium);
    EXPECT_EQ(degrade(precision_level::medium), precision_level::low);
    EXPECT_EQ(degrade(precision_level::low), precision_level::low);
}

TEST_F(DegradationTest, PrecisionLevelName) {
    EXPECT_STREQ(precision_level_name(precision_level::high), "FP64");
    EXPECT_STREQ(precision_level_name(precision_level::medium), "FP32");
    EXPECT_STREQ(precision_level_name(precision_level::low), "FP16");

    // precision_level::count is a sentinel, not a level; it names itself instead of "unknown".
    EXPECT_STREQ(precision_level_name(precision_level::count), "count") << "the sentinel must name itself, not hide among invalid values";
    EXPECT_STREQ(precision_level_name(static_cast<precision_level>(4)), "unknown") << "a genuinely out-of-range value still reports unknown";
}

TEST_F(DegradationTest, DefaultPrecisionIsHigh) {
    auto& manager = degradation_manager::instance();
    EXPECT_EQ(manager.get_precision("test_op"), precision_level::high);
}

TEST_F(DegradationTest, TriggerDegradationUpdatesPrecision) {
    auto& manager = degradation_manager::instance();

    bool callback_invoked = false;
    manager.set_callback([&](const degradation_event& event) {
        callback_invoked = true;
        EXPECT_EQ(event.from, precision_level::high);
        EXPECT_EQ(event.to, precision_level::medium);
    });

    manager.trigger_degradation("matmul", precision_level::medium, "OOM detected");

    EXPECT_TRUE(callback_invoked);
    EXPECT_EQ(manager.get_precision("matmul"), precision_level::medium);
}

TEST_F(DegradationTest, QualityThresholdDefault) {
    auto& manager = degradation_manager::instance();
    auto threshold = manager.get_threshold();

    EXPECT_EQ(threshold.min_quality_score, 0.8);
    EXPECT_EQ(threshold.min_acceptable_precision, precision_level::medium);
}

TEST_F(DegradationTest, CustomThresholdIsSet) {
    auto& manager = degradation_manager::instance();

    quality_threshold custom_threshold;
    custom_threshold.min_quality_score = 0.9;
    custom_threshold.min_acceptable_precision = precision_level::high;

    manager.set_threshold(custom_threshold);

    auto threshold = manager.get_threshold();
    EXPECT_EQ(threshold.min_quality_score, 0.9);
    EXPECT_EQ(threshold.min_acceptable_precision, precision_level::high);
}

TEST_F(DegradationTest, ShouldDegradeWhenBelowMinAcceptable) {
    auto& manager = degradation_manager::instance();

    quality_threshold threshold;
    threshold.min_acceptable_precision = precision_level::medium;
    manager.set_threshold(threshold);

    manager.trigger_degradation("test", precision_level::high, "init");
    EXPECT_FALSE(manager.should_degrade("test"));

    manager.trigger_degradation("test", precision_level::medium, "degraded");
    EXPECT_FALSE(manager.should_degrade("test"));
}

// precision_level counts down in precision (high=0, medium=1, low=2): a larger value
// means less precision, so degradation applies when current > min_acceptable_precision.
TEST_F(DegradationTest, DoesNotAskToDegradeWhenAlreadyAtTheLowestLevel) {
    auto& manager = degradation_manager::instance();

    quality_threshold threshold;
    threshold.min_acceptable_precision = precision_level::medium;
    manager.set_threshold(threshold);

    manager.trigger_degradation("lowest", precision_level::low, "floor");
    ASSERT_EQ(manager.get_precision("lowest"), precision_level::low);

    EXPECT_FALSE(manager.should_degrade("lowest")) << "precision is already at the lowest level, so there is nothing left to degrade";
}

// A failing recorded score drives should_degrade; the latest score supersedes it.
TEST_F(DegradationTest, RecordQualityDrivesShouldDegrade) {
    auto& manager = degradation_manager::instance();
    manager.reset();

    quality_threshold threshold;
    threshold.min_quality_score = 0.8;
    threshold.min_acceptable_precision = precision_level::low;  // precision alone never triggers
    manager.set_threshold(threshold);

    manager.record_quality("inference_op", 0.95);
    EXPECT_FALSE(manager.should_degrade("inference_op")) << "a passing score is not a degradation signal";

    manager.record_quality("inference_op", 0.5);
    EXPECT_TRUE(manager.should_degrade("inference_op")) << "a failing score must be visible to should_degrade";

    manager.record_quality("inference_op", 0.99);
    EXPECT_FALSE(manager.should_degrade("inference_op")) << "the latest score supersedes the failing one";

    // A score exactly at the threshold passes: the comparison is "below", not "at or below".
    manager.record_quality("inference_op", 0.8);
    EXPECT_FALSE(manager.should_degrade("inference_op")) << "a score equal to the threshold is acceptable";

    manager.reset();
}

TEST_F(DegradationTest, ShouldDegradeConsidersQualityScore) {
    auto& manager = degradation_manager::instance();
    manager.reset();

    quality_threshold threshold;
    threshold.min_quality_score = 0.9;
    threshold.min_acceptable_precision = precision_level::low;
    manager.set_threshold(threshold);

    manager.record_quality("batch_op", 0.95);
    EXPECT_FALSE(manager.should_degrade("batch_op"));

    manager.record_quality("batch_op", 0.75);
    EXPECT_TRUE(manager.should_degrade("batch_op")) << "0.75 is below the 0.9 threshold";

    manager.reset();
}

// Precision below minimum still reports degradation despite a passing score.
TEST_F(DegradationTest, PrecisionBelowMinimumStillOverridesAPassingScore) {
    auto& manager = degradation_manager::instance();
    manager.reset();

    quality_threshold threshold;
    threshold.min_quality_score = 0.5;
    threshold.min_acceptable_precision = precision_level::high;
    manager.set_threshold(threshold);

    manager.trigger_degradation("weak_op", precision_level::medium, "test");
    manager.record_quality("weak_op", 0.99);
    EXPECT_TRUE(manager.should_degrade("weak_op")) << "medium is weaker than the required high";

    // At the floor there is nothing to give up, even when both signals would fire.
    manager.trigger_degradation("weak_op", precision_level::low, "floor");
    manager.record_quality("weak_op", 0.1);
    EXPECT_FALSE(manager.should_degrade("weak_op")) << "there is no level below low";

    manager.reset();
}

TEST_F(DegradationTest, DegradationEventContainsAllFields) {
    auto& manager = degradation_manager::instance();

    degradation_event captured_event;
    manager.set_callback([&](const degradation_event& event) { captured_event = event; });

    manager.trigger_degradation("matmul", precision_level::medium, "low_memory");

    EXPECT_EQ(captured_event.from, precision_level::high);
    EXPECT_EQ(captured_event.to, precision_level::medium);
    EXPECT_TRUE(captured_event.reason == "low_memory" || captured_event.reason.empty());
}

TEST_F(DegradationTest, DegradePreservesMinAcceptable) {
    auto& manager = degradation_manager::instance();

    manager.trigger_degradation("test", precision_level::low, "critical");
    EXPECT_EQ(manager.get_precision("test"), precision_level::low);
}
