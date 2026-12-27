#include <gtest/gtest.h>

#include "cuda/production/async_error_tracker.h"
#include "cuda/production/health_metrics.h"
#include <algorithm>
#include <fstream>
#include <string>

namespace {

    void reset() {
        (void)cudaDeviceSynchronize();
    }

}  // namespace

class AsyncErrorTrackerTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(AsyncErrorTrackerTest, DefaultConstruction) {
    cuda::production::AsyncErrorTracker tracker;
    EXPECT_TRUE(tracker.is_enabled());
    EXPECT_EQ(tracker.error_count(), 0u);
}

TEST_F(AsyncErrorTrackerTest, RecordError) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaErrorMemoryAllocation, "Test allocation");
    EXPECT_EQ(tracker.error_count(), 1u);
}

TEST_F(AsyncErrorTrackerTest, RecordSuccessNoOp) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaSuccess);
    EXPECT_EQ(tracker.error_count(), 0u);
}

TEST_F(AsyncErrorTrackerTest, GetLastError) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaErrorInvalidValue, "Test error");
    auto last = tracker.get_last_error();

    ASSERT_TRUE(last.has_value());
    EXPECT_EQ(last->error, cudaErrorInvalidValue);
}

TEST_F(AsyncErrorTrackerTest, GetErrors) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaErrorMemoryAllocation, "Error 1");
    tracker.record(cudaErrorInvalidValue, "Error 2");

    auto errors = tracker.get_errors();
    EXPECT_EQ(errors.size(), 2u);
}

TEST_F(AsyncErrorTrackerTest, Clear) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaErrorMemoryAllocation);
    EXPECT_EQ(tracker.error_count(), 1u);

    tracker.clear();
    EXPECT_EQ(tracker.error_count(), 0u);
}

TEST_F(AsyncErrorTrackerTest, SetEnabled) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.set_enabled(false);
    EXPECT_FALSE(tracker.is_enabled());

    tracker.record(cudaErrorMemoryAllocation);
    EXPECT_EQ(tracker.error_count(), 0u);

    tracker.set_enabled(true);
    tracker.record(cudaErrorMemoryAllocation);
    EXPECT_EQ(tracker.error_count(), 1u);
}

TEST_F(AsyncErrorTrackerTest, ScopedErrorTracking) {
    cuda::production::AsyncErrorTracker tracker;

    {
        cuda::production::ScopedErrorTracking scope(tracker);
        // Force a real CUDA error inside the scope rather than relying on stale state.
        int* p = nullptr;
        (void)cudaMalloc(&p, static_cast<size_t>(-1));
    }  // scope dtor -> tracker.check() records the failed allocation

    EXPECT_GT(tracker.error_count(), 0u);

    // Drain the sticky error left by the deliberately failed allocation so this
    // negative-path test cannot poison later GPU work in the same process.
    (void)cudaGetLastError();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(AsyncErrorTrackerTest, CheckAndThrowReportsEvenWhenDisabled) {
    cuda::production::AsyncErrorTracker tracker;
    tracker.set_enabled(false);
    (void)cudaGetLastError();

    {
        cuda::production::ScopedErrorTracking scope(tracker);
        int* pointer = nullptr;
        (void)cudaMalloc(&pointer, static_cast<size_t>(-1));
        EXPECT_THROW(scope.check_and_throw(), cuda::device::CudaException);
    }

    EXPECT_EQ(tracker.error_count(), 0u) << "a disabled tracker stays disabled, but check_and_throw() must still throw";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the scope must consume the sticky error it reported";
}

TEST_F(AsyncErrorTrackerTest, CheckConsumesTheStickyErrorWithoutDuplicates) {
    cuda::production::AsyncErrorTracker tracker;

    int* pointer = nullptr;
    ASSERT_NE(cudaMalloc(&pointer, static_cast<size_t>(-1)), cudaSuccess);

    EXPECT_FALSE(tracker.check());
    EXPECT_EQ(tracker.error_count(), 1u);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "check() must consume the error it reported";

    EXPECT_TRUE(tracker.check()) << "the same sticky error must not be reported twice";
    EXPECT_EQ(tracker.error_count(), 1u);
}

class HealthMonitorTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

class HealthMonitorSerialTest : public ::testing::Test {
protected:
    void SetUp() override { reset(); }
};

TEST_F(HealthMonitorTest, GetHealthSnapshot) {
    cuda::production::HealthMonitor monitor;

    auto metrics = monitor.get_health_snapshot();

    // device_id must name an existing device, not merely be non-negative.
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    EXPECT_LT(metrics.device_id, static_cast<uint32_t>(device_count)) << "device_id names the device the snapshot was taken on";
    EXPECT_GE(metrics.memory_total_mb, 0.0f);
    EXPECT_GE(metrics.memory_used_mb, 0.0f);
    EXPECT_LE(metrics.memory_used_mb, metrics.memory_total_mb) << "used memory cannot exceed the device total";
}

// memory_used_mb must track used memory (total - free), not free memory. Run serially
// because snapshots are device-wide and concurrent allocations shift them.
TEST_F(HealthMonitorSerialTest, MemoryUsedTracksAllocationRatherThanMovingWithFreeMemory) {
    cuda::production::HealthMonitor monitor;

    // Baseline. Nothing can make the difference between two readings of the same field as large
    // as the allocation below unless the field is actually tracking allocation.
    const size_t hold_bytes = 2ull * 1024 * 1024 * 1024;  // 2 GiB
    const float hold_mb = static_cast<float>(hold_bytes / (1024 * 1024));

    const float before = monitor.get_health_snapshot().memory_used_mb;

    void* hog = nullptr;
    if (cudaMalloc(&hog, hold_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "could not reserve 2 GiB to measure the delta";
    }
    const float after = monitor.get_health_snapshot().memory_used_mb;
    cudaFree(hog);

    const float delta = after - before;
    RecordProperty("used_before_mb", std::to_string(before));
    RecordProperty("used_after_mb", std::to_string(after));
    RecordProperty("delta_mb", std::to_string(delta));

    // A correct implementation reports this allocation, so the figure must rise by about its
    // size. Other processes may also allocate or free meanwhile, which is why the window is wide
    // rather than exact -- but no amount of unrelated churn makes the figure rise by ~2 GiB
    // unless it is tracking allocation.
    EXPECT_GT(delta, hold_mb * 0.5f) << "memory_used_mb went from " << before << " to " << after << " MiB while this case allocated " << hold_mb
                                     << " MiB; a field reporting USED memory must rise by about that much";

    // Reporting free memory would make the figure FALL as memory is consumed.
    EXPECT_GE(delta, 0.0f) << "memory_used_mb fell from " << before << " to " << after << " MiB when memory was consumed, which is what a field reporting FREE memory does";
}

TEST_F(HealthMonitorTest, GetMemorySnapshot) {
    cuda::production::HealthMonitor monitor;

    auto mem = monitor.get_memory_snapshot();

    // allocated must be positive in a running process and no more than device total; reserved
    // must cover it.
    size_t free_mem = 0, total_mem = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_mem, &total_mem), cudaSuccess);

    EXPECT_LE(mem.allocated_bytes, total_mem) << "allocated memory cannot exceed the device";
    // This process holds CUDA memory while the case runs (the test binary has context allocations),
    // so a zero here means the field was not computed rather than that nothing is in use.
    EXPECT_GT(mem.allocated_bytes, 0u) << "a running CUDA process always has some device memory allocated";
    EXPECT_GE(mem.reserved_bytes, mem.allocated_bytes) << "what is reserved has to cover what is allocated";
    EXPECT_LE(mem.reserved_bytes, total_mem) << "a reservation cannot exceed the device either";
}

TEST_F(HealthMonitorTest, ToJSON) {
    cuda::production::HealthMonitor monitor;

    auto json = monitor.to_json();

    EXPECT_TRUE(json.find("device_id") != std::string::npos);
    EXPECT_TRUE(json.find("memory_total_mb") != std::string::npos);
    EXPECT_TRUE(json.find("timestamp_ns") != std::string::npos);
}

// CSV output must have a header row matching the field count and end with a newline.
TEST_F(HealthMonitorTest, ToCSVNamesItsColumnsAndEndsItsRow) {
    cuda::production::HealthMonitor monitor;

    const auto csv = monitor.to_csv();

    const std::string header = "timestamp_ns,device_id,utilization_percent,memory_used_mb,memory_total_mb,allocated_bytes,error_count_24h,temperature_celsius,power_usage_watts";
    ASSERT_GE(csv.size(), header.size() + 1) << "header plus one data row, minimum:\n" << csv;
    EXPECT_EQ(csv.compare(0, header.size(), header), 0) << "the first line must name the columns:\n" << csv;
    EXPECT_EQ(csv[header.size()], '\n') << "the header is its own line";

    EXPECT_EQ(csv.back(), '\n') << "a record must end with a newline, or the next one is concatenated";

    // Two lines, and the same number of fields in each.
    const size_t newlines = static_cast<size_t>(std::count(csv.begin(), csv.end(), '\n'));
    EXPECT_EQ(newlines, 2u) << "one header line and one data line:\n" << csv;

    const auto fields = [](const std::string& line) { return static_cast<size_t>(std::count(line.begin(), line.end(), ',')) + 1; };
    const std::string body = csv.substr(header.size() + 1);
    EXPECT_EQ(fields(header), 9u);
    EXPECT_EQ(fields(body), fields(header)) << "the row must line up with the header:\n" << body;
}

TEST_F(HealthMonitorTest, RecordError) {
    cuda::production::HealthMonitor monitor;

    EXPECT_EQ(monitor.error_count_24h(), 0u);

    monitor.record_error();
    EXPECT_EQ(monitor.error_count_24h(), 1u);

    monitor.reset_error_count();
    EXPECT_EQ(monitor.error_count_24h(), 0u);
}

// The string and cudaError_t overloads of record() must agree on what the class exposes.
TEST_F(AsyncErrorTrackerTest, TheStringOverloadRecordsTheSameEventShape) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(std::string("cuBLAS reported a failure"), "matmul");

    const auto errors = tracker.get_errors();
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_EQ(errors[0].error, cudaErrorUnknown) << "a message with no code carries no code";
    EXPECT_EQ(errors[0].message, "cuBLAS reported a failure") << "the caller's message is preserved verbatim";
    EXPECT_EQ(errors[0].context, "matmul");

    // get_last_error() and the tally must see it just like a coded error.
    ASSERT_TRUE(tracker.get_last_error().has_value());
    EXPECT_EQ(tracker.get_last_error()->message, "cuBLAS reported a failure");
    EXPECT_EQ(tracker.error_count(), 1u);
}

// clear() has to reset everything the class reports, and the two overloads must not differ in
// what "no error" means afterwards.
TEST_F(AsyncErrorTrackerTest, ClearResetsBothOverloads) {
    cuda::production::AsyncErrorTracker tracker;

    tracker.record(cudaErrorInvalidValue, "coded");
    tracker.record(std::string("uncoded"), "string");
    ASSERT_EQ(tracker.error_count(), 2u);
    ASSERT_TRUE(tracker.get_last_error().has_value());

    tracker.clear();

    EXPECT_EQ(tracker.error_count(), 0u);
    EXPECT_TRUE(tracker.get_errors().empty());
    EXPECT_FALSE(tracker.get_last_error().has_value()) << "after clear() there is no last error, whichever overload recorded it";
}

// The disabled flag must gate both record() overloads.
TEST_F(AsyncErrorTrackerTest, TheDisabledFlagGatesTheStringOverloadToo) {
    cuda::production::AsyncErrorTracker tracker;
    tracker.set_enabled(false);

    tracker.record(std::string("ignored"), "ignored");

    EXPECT_EQ(tracker.error_count(), 0u);
    EXPECT_TRUE(tracker.get_errors().empty());
    EXPECT_FALSE(tracker.get_last_error().has_value());
}

// get_memory_snapshot() must fill reserved_bytes, allocated_bytes, and the other fields
// meaningfully; reserved is this process's reservation, not device capacity.
TEST_F(HealthMonitorTest, TheMemorySnapshotReportsWhatItsNamesSay) {
    cuda::production::HealthMonitor monitor;

    const auto mem = monitor.get_memory_snapshot();

    size_t free_mem = 0, total_mem = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_mem, &total_mem), cudaSuccess);

    // allocated is what is in use on the device: total - free, within the drift between this
    // call and the one inside the snapshot.
    EXPECT_LE(mem.allocated_bytes, total_mem) << "allocated cannot exceed the device";
    EXPECT_GT(mem.allocated_bytes, 0u) << "this process holds CUDA memory at this point; allocated must reflect that";

    // reserved must describe what this snapshot's allocator has reserved, so it can never exceed
    // the device total and is meaningful next to allocated. total_mem is the whole card, which is
    // NOT a reservation.
    EXPECT_LE(mem.reserved_bytes, total_mem) << "a reservation cannot exceed the device";
    EXPECT_GE(mem.reserved_bytes, mem.allocated_bytes) << "what is reserved must cover what is allocated";

    // fragmentation_percent must stay in range if computed.
    EXPECT_GE(mem.fragmentation_percent, 0.0f);
    EXPECT_LE(mem.fragmentation_percent, 100.0f);
}

// Uncomputed JSON fields are pinned at their zero/initial values; maintained fields are
// asserted to be real.
TEST_F(HealthMonitorSerialTest, TheUncomputedHealthFieldsStayAtTheirInitialisers) {
    cuda::production::HealthMonitor monitor;

    const auto health = monitor.get_health_snapshot();

    // The real figures, for contrast.
    EXPECT_GT(health.memory_total_mb, 0.0f) << "the device has memory";
    EXPECT_GT(health.memory_used_mb, 0.0f) << "this process holds memory at this point";

    // get_health_snapshot() assigns these three literals under an `if (cudaGetDeviceProperties(...)
    // == cudaSuccess)` guard that changes nothing either way.
    EXPECT_FLOAT_EQ(health.utilization_percent, 0.0f) << "assigned 0.0f; no SM-occupancy query exists in this function";
    EXPECT_FLOAT_EQ(health.temperature_celsius, 0.0f) << "assigned 0.0f; no thermal query exists in this function";
    EXPECT_FLOAT_EQ(health.power_usage_watts, 0.0f) << "assigned 0.0f; no power query exists in this function";

    const auto mem = monitor.get_memory_snapshot();
    EXPECT_GT(mem.allocated_bytes, 0u) << "allocated is computed";
    EXPECT_EQ(mem.peak_allocated_bytes, 0u) << "left at MemorySnapshot's initialiser";
    EXPECT_EQ(mem.pool_size_bytes, 0u) << "left at MemorySnapshot's initialiser";
    EXPECT_FLOAT_EQ(mem.fragmentation_percent, 0.0f) << "left at MemorySnapshot's initialiser";

    // to_json() emits the uncomputed ones beside the computed ones, which is why a reader has no
    // way to tell them apart without this knowledge.
    const std::string json = monitor.to_json();
    EXPECT_NE(json.find("\"utilization_percent\":0"), std::string::npos) << json;
    EXPECT_NE(json.find("\"temperature_celsius\":0"), std::string::npos) << json;
    EXPECT_NE(json.find("\"power_usage_watts\":0"), std::string::npos) << json;
}

// to_json() emits memory_used_mb and memory_allocated_bytes side by side. They come from two
// separate cudaMemGetInfo calls and two different roundings, so they are allowed to differ -- but
// not by an order of magnitude, and memory_used_mb cannot exceed the device total.
TEST_F(HealthMonitorTest, TheJsonMemoryFiguresDoNotContradictEachOther) {
    cuda::production::HealthMonitor monitor;

    const std::string json = monitor.to_json();
    const std::string used_key = "\"memory_used_mb\":";
    const size_t at = json.find(used_key);
    ASSERT_NE(at, std::string::npos) << json;

    const double used_mb = std::stod(json.substr(at + used_key.size()));

    size_t free_mem = 0, total_mem = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_mem, &total_mem), cudaSuccess);
    const double total_mb = static_cast<double>(total_mem) / (1024.0 * 1024.0);
    const double used_expected_mb = static_cast<double>(total_mem - free_mem) / (1024.0 * 1024.0);

    EXPECT_LE(used_mb, total_mb) << "used memory cannot exceed the device total";
    // Allow for allocations made between the snapshot and this measurement, and for the MiB
    // rounding: a few hundred MiB of headroom on an 80 GiB card.
    EXPECT_LE(std::abs(used_mb - used_expected_mb), 512.0) << "memory_used_mb (" << used_mb << ") disagrees with total - free (" << used_expected_mb
                                                           << ") by more than the measurement window";
}
