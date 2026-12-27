#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

/**
 * @file cuda_alloc_injection.h
 * @brief Test-only injection of CUDA allocation failures via linker --wrap.
 *
 * tests/CMakeLists.txt wraps cudaMalloc and related entry points for nova-tests, so calls
 * resolve to __wrap_* in cuda_alloc_injection.cpp, which either fails on request or forwards
 * to __real_*. Production code is untouched. The counter is per-thread and counts only
 * successful allocations, so fail_allocation_after(1) lets one through and fails the second.
 */
namespace cuda_test {

    /// Fails every allocation from the nth onward (0 fails the next); resets the counter.
    void fail_allocation_after(int n);

    /// Restores forwarding; call even on failure so state does not leak.
    void stop_failing_allocations();

    /// Allocations attempted since the last fail_allocation_after/stop.
    int allocation_attempts();

    /// CUDA events created minus destroyed since reset. Events are driver objects invisible to
    /// ASan; --wrap sees header-only template calls, though inlining can miss a call.
    int live_event_count();

    /// Zeroes the event counter.
    void reset_event_count();

    /// Fails every cudaEventCreate from the nth onward; resets its counter (independent of allocations).
    void fail_event_after(int n);

    /// Restores forwarding for event creation.
    void stop_failing_events();

    /// Event creations attempted since the last fail_event_after/stop.
    int event_attempts();

    /// Fails every cudaStreamCreate from the nth onward; resets its counter.
    void fail_stream_after(int n);

    /// Restores forwarding for stream creation.
    void stop_failing_streams();

    /// Streams created minus destroyed through the wrapper.
    int live_stream_count();

    /// Zeroes the stream counter.
    void reset_stream_count();

    /// Fails every cudaStreamCreateWithPriority from the nth onward with cudaErrorInvalidValue,
    /// writing nullptr to the output. Only property_fixes wraps this symbol.
    void fail_priority_stream_create_after(int n);

    /// Restores forwarding for priority stream creation.
    void stop_failing_priority_stream_creates();

    /// Priority stream creations attempted since the last fail/stop, failures included.
    int priority_stream_create_attempts();

    /// Fails every cudaFree from the nth onward with cudaErrorInvalidValue; for noexcept destructors.
    void fail_free_after(int n);
    void stop_failing_frees();

    /// Fails every stream-ordered cudaMallocAsync from the nth onward.
    void fail_async_allocation_after(int n);

    /// Fails every cudaMemcpyAsync from the nth onward.
    void fail_memcpy_after(int n);

    /// Restores forwarding for cudaMemcpyAsync.
    void stop_failing_memcpys();

    /// cudaMemcpyAsync calls since reset_async_memcpy_counters(), injected failures included;
    /// stream mismatches are invisible in results, so counting observes stream use.
    int async_memcpy_attempts();

    /// Calls whose stream differed from expected; 0 until set_expected_async_memcpy_stream().
    int async_memcpy_stream_mismatches();

    /// Requires subsequent cudaMemcpyAsync on this thread to pass `stream` (nullptr means default);
    /// armed until reset_async_memcpy_counters().
    void set_expected_async_memcpy_stream(cudaStream_t stream);

    /// Zeroes both counters and disarms the expected-stream check.
    void reset_async_memcpy_counters();

    /// Fails every cudaMemsetAsync from the nth onward.
    void fail_memset_after(int n);

    /// Restores forwarding for cudaMemsetAsync.
    void stop_failing_memsets();

    /// Restores forwarding for stream-ordered allocations.
    void stop_failing_async_allocations();

    /// Stream-ordered allocations not yet freed.
    int live_async_allocation_count();

    /// Zeroes the stream-ordered allocation counter.
    void reset_async_allocation_count();

    /// Device allocations through the wrapper not yet freed (works for library-compiled code).
    int live_allocation_count();

    /// Zeroes the allocation counter.
    void reset_allocation_count();

    /// Makes every host allocation (operator new) from the nth onward fail with std::bad_alloc;
    /// separate from cudaMalloc arms because constructors use different hooks.
    void fail_host_allocation_after(int n);

    /// Restores forwarding for operator new.
    void stop_failing_host_allocations();

    /// Host allocations attempted since the last fail_host_allocation_after/stop.
    int host_allocation_attempts();

    /// Host allocations made and not yet freed, for checking constructor exception cleanup.
    int live_host_allocation_count();

    /// Zeroes the live host allocation count.
    void reset_live_host_allocation_count();

    // Arms for non-allocation CUDA calls are process-global (not thread_local) because the call
    // can run on a library-owned thread (e.g. DeviceHealthMonitor); each arm covers one entry
    // point and properties disarm via RAII.

    /// Fails every cudaStreamDestroy from the nth onward with cudaErrorInvalidResourceHandle;
    /// leaves the stream alive so cleanup failure handling can be observed.
    void fail_stream_destroy_after(int n);

    /// Restores forwarding for cudaStreamDestroy.
    void stop_failing_stream_destroys();

    /// Stream destroy calls attempted since the last fail/stop, failures included.
    int stream_destroy_attempts();

    /// Fails every cudaStreamSynchronize from the nth onward with cudaErrorInvalidResourceHandle.
    void fail_synchronization_after(int n);

    /// Restores forwarding for cudaStreamSynchronize.
    void stop_failing_synchronizations();

    /// Synchronize calls attempted since the last fail/stop, failures included.
    int synchronize_attempts();

    /// Fails every cudaEventDestroy from the nth onward with cudaErrorInvalidResourceHandle;
    /// leaves the event alive so live_event_count() can detect leaks after the failure.
    void fail_event_destroy_after(int n);

    /// Restores forwarding for cudaEventDestroy.
    void stop_failing_event_destroys();

    /// Event destroy calls attempted since the last fail/stop, failures included.
    int event_destroy_attempts();

    /// Values an injected cudaMemGetInfo failure writes into its output arguments.
    inline constexpr size_t injected_free_bytes = size_t {1} << 30;
    inline constexpr size_t injected_total_bytes = size_t {2} << 30;

    /// Fails every cudaMemGetInfo from the nth onward with cudaErrorInvalidValue, writing
    /// injected_free_bytes/injected_total_bytes.
    void fail_mem_get_info_after(int n);

    /// Restores forwarding for cudaMemGetInfo.
    void stop_failing_mem_get_info();

    /// cudaMemGetInfo calls attempted since the last fail/stop, failures included.
    int mem_get_info_attempts();

    /// Fails every synchronous cudaMemset from the nth onward with cudaErrorInvalidValue.
    void fail_sync_memset_after(int n);

    /// Restores forwarding for synchronous cudaMemset.
    void stop_failing_sync_memsets();

    /// Synchronous cudaMemset calls attempted since the last fail/stop, failures included.
    int sync_memset_attempts();

    /// Fails every synchronous cudaMemcpy from the nth onward with cudaErrorInvalidValue.
    void fail_sync_memcpy_after(int n);

    /// Restores forwarding for synchronous cudaMemcpy.
    void stop_failing_sync_memcpys();

    /// Synchronous cudaMemcpy calls attempted since the last fail/stop, failures included.
    int sync_memcpy_attempts();

    /// Fails every cudaSetDevice from the nth onward with cudaErrorInvalidDevice; process-global
    /// because DeviceHealthMonitor switches devices on a background thread.
    void fail_set_device_after(int n);

    /// Restores forwarding for cudaSetDevice.
    void stop_failing_set_device();

    /// cudaSetDevice calls attempted since the last fail/stop, failures included.
    int set_device_attempts();

    /// Fails every cudaOccupancyMaxActiveBlocksPerMultiprocessor from the nth onward with
    /// cudaErrorInvalidValue, leaving *num_blocks untouched; property_fixes wraps the symbol.
    void fail_occupancy_active_blocks_after(int n);

    /// Restores forwarding for the occupancy query.
    void stop_failing_occupancy_active_blocks();

    /// Occupancy query calls attempted since the last fail/stop.
    int occupancy_active_blocks_attempts();

    /// Fails every cudaGetDeviceCount from the nth onward with cudaErrorInvalidValue, writing 0
    /// to the output; only property_fixes wraps the symbol.
    void fail_get_device_count_after(int n);

    /// Restores forwarding for cudaGetDeviceCount.
    void stop_failing_get_device_count();

    /// cudaGetDeviceCount calls attempted since the last fail/stop, failures included.
    int get_device_count_attempts();

    /// Device id a failed cudaGetDevice leaves in its output; must be a valid device.
    inline constexpr int injected_device_id = 1;

    /// Fails every cudaGetDevice from the nth onward with cudaErrorInvalidValue, writing
    /// injected_device_id.
    void fail_get_device_after(int n);

    /// Restores forwarding for cudaGetDevice.
    void stop_failing_get_device();

    /// cudaGetDevice calls attempted since the last fail/stop, failures included.
    int get_device_attempts();

    /// cudaGraphDestroy calls since reset; graphs have no liveness query and are invisible to ASan.
    /// Only property_fixes wraps the symbol (weak __real).
    int graph_destroy_attempts();

    /// Zeroes the graph-destroy counter.
    void reset_graph_destroy_attempts();

    /// cublasCreate calls since reset_cublas_attempts(); handles are not heap allocations, so
    /// counting proves the per-device cache was populated. Only property_fixes wraps it.
    int cublas_create_attempts();

    /// cublasDestroy calls since reset_cublas_attempts(); a reset must release cached handles.
    int cublas_destroy_attempts();

    /// Zeroes both cuBLAS counters.
    void reset_cublas_attempts();

    /// cudaGetDeviceProperties calls since reset, per thread. cuda_runtime_api.h maps the name to
    /// cudaGetDeviceProperties_v2; only property_fixes wraps it (weak __real).
    int device_properties_attempts();

    /// Zeroes the cudaGetDeviceProperties counter.
    void reset_device_properties_attempts();

    /// std::memcpy calls with a null src/dst and zero count since reset; such calls copy nothing
    /// but are still UB. Only property_fixes wraps memcpy (weak __real).
    int null_memcpy_attempts();

    /// Zeroes the null-memcpy counter.
    void reset_null_memcpy_attempts();

    /// NCCL group nesting depth observed for this thread; results cannot distinguish inside-group
    /// from outside-group calls. Only property_fixes wraps the group symbols.
    int nccl_group_depth();

    /// All-reduce calls observed at group depth <= 0 since reset (process-global across rank threads).
    int nccl_collectives_outside_group();

    /// Zeroes the NCCL group depth and outside-group counter.
    void reset_nccl_group_counters();

    // Output-initialisation probe: poison device allocations with 0xFF and count cuSPARSE SpMV
    // calls that read incoming y despite beta == 0 promising to overwrite it. Both arms are
    // per-thread and disarmed via RAII; readback uses the default stream, so use a synchronous entry.

    /// Fills every succeeding device allocation on this thread with 0xFF while armed.
    void set_poison_allocations(bool armed);

    /// Arms the wrapped cusparseSpMV output check on this thread. Only property_fixes wraps it.
    void set_spmv_output_check(bool armed);

    /// Disarms the output check and zeroes its counters/element record.
    void reset_spmv_output_check();

    /// beta == 0 cusparseSpMV calls observed while armed.
    int spmv_output_checks();

    /// Observed calls whose incoming y held a nonzero element, or could not be inspected;
    /// zero is the contract.
    int spmv_output_violations();

    /// Element count of y seen by the most recent observed call; 0 before the first.
    int64_t spmv_output_elements();

}  // namespace cuda_test
