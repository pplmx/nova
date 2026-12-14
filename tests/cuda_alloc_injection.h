#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

/**
 * @file cuda_alloc_injection.h
 * @brief Make the next matching CUDA allocation fail, from a test.
 *
 * Some of the library's error paths only run when an allocation fails -- a cudaMalloc that returns
 * cudaErrorMemoryAllocation inside a constructor, a reallocation half-way through a resize, a guard
 * that releases what it took before rethrowing. Those paths could not be tested before this: the
 * failure cannot be requested through any public API, and exhausting device memory on purpose is both
 * unreliable and destructive to the rest of the suite.
 *
 * The mechanism is the linker's --wrap. tests/CMakeLists.txt passes --wrap=cudaMalloc (and the other
 * allocation entry points) when linking nova-tests, so a call to cudaMalloc from anywhere in the
 * library resolves to this file's __wrap_cudaMalloc, which either fails on request or forwards to
 * __real_cudaMalloc. Production code is untouched and the wrapper is not part of any shipped library.
 *
 * Usage:
 *
 *     cuda_test::fail_allocation_after(0);   // the next cudaMalloc fails
 *     EXPECT_THROW(pool.allocate(1024), std::runtime_error);
 *     cuda_test::stop_failing_allocations();
 *
 * The counter is per-thread and counts only allocations that did NOT fail, so
 * fail_allocation_after(1) lets one through and fails the second.
 */
namespace cuda_test {

    /// Fails every allocation from the nth onward. 0 fails the next one. The counter resets whenever
    /// this is called, so successive calls do not accumulate.
    void fail_allocation_after(int n);

    /// Returns to forwarding every allocation. Call this even when a case fails, so one broken case
    /// does not poison the ones after it.
    void stop_failing_allocations();

    /// How many allocations have been attempted since the last fail_allocation_after/stop.
    int allocation_attempts();

    /// CUDA events created minus destroyed since the last reset. Driver objects are not heap
    /// allocations, so ASan says nothing about an event that is never destroyed and CUDA offers no
    /// handle-count query -- counting them here is the only way a case can tell.
    ///
    /// --wrap redirects unresolved symbols at link time, so this sees calls from compiled library
    /// code and from header-only templates instantiated in a test translation unit. Measured on
    /// Benchmark::run() (a template in include/cuda/benchmark/benchmark.h): the mutated leak left
    /// live_event_count()==2 and the fixed code returns 0. The count can miss a call that the
    /// compiler resolves or inlines past the wrapper, so a case that relies on it should still be
    /// checked with a mutation rather than assumed to be measurable.
    int live_event_count();

    /// Zeroes the event counter. Call before the code under test, then check live_event_count() after.
    void reset_event_count();

    /// Fails every cudaEventCreate from the nth onward. 0 fails the next one, and the counter resets
    /// whenever this is called.
    ///
    /// Separate from fail_allocation_after() on purpose: a case that wants "the second event fails"
    /// should not have to know how many cudaMalloc calls happen in between, and arithmetic on a
    /// shared counter breaks as soon as either side gains an allocation. Events are not heap
    /// allocations, so this is the only way to reach the failure paths of code that creates them.
    void fail_event_after(int n);

    /// Returns to forwarding every event creation.
    void stop_failing_events();

    /// Event creations attempted since the last fail_event_after/stop.
    int event_attempts();

    /// Fails every cudaStreamCreate from the nth onward. 0 fails the next one, and the counter resets
    /// whenever this is called. Separate from the event and allocation arms: a case that wants "the
    /// second stream fails" should not depend on how many events or allocations happen in between.
    void fail_stream_after(int n);

    /// Returns to forwarding every stream creation.
    void stop_failing_streams();

    /// Streams created minus destroyed through the wrapper.
    int live_stream_count();

    /// Zeroes the stream counter. Call before the code under test.
    void reset_stream_count();

    /// Fails every cudaStreamCreateWithPriority from the nth onward, with cudaErrorInvalidValue,
    /// after writing nullptr into the output argument.
    ///
    /// This is a separate entry point from cudaStreamCreate, so fail_stream_after() never sees
    /// PriorityStreamPool: it creates through the priority variant. The pre-fix acquire() ignored
    /// that call's status and returned a PriorityStream whose handle was null, so a case has to
    /// fail exactly this symbol to reach that return.
    ///
    /// Only property_fixes passes --wrap=cudaStreamCreateWithPriority, so the wrapper is inert in
    /// nova-tests, which links the same translation unit without the flag.
    void fail_priority_stream_create_after(int n);

    /// Returns to forwarding every cudaStreamCreateWithPriority.
    void stop_failing_priority_stream_creates();

    /// cudaStreamCreateWithPriority calls attempted since the last fail/stop, failures included.
    int priority_stream_create_attempts();

    /// Fails every cudaFree from the nth onward, with cudaErrorInvalidValue.
    ///
    /// For destructors that must not throw when a free fails. The alternative used to be
    /// cudaDeviceReset(), which destroys the process context and leaves every other live handle
    /// dangling -- the binary then segfaulted during static destruction.
    void fail_free_after(int n);
    void stop_failing_frees();

    /// Fails every cudaMallocAsync from the nth onward. Stream-ordered allocations have their own arm
    /// because they are a different API: the free is asynchronous and takes the stream.
    void fail_async_allocation_after(int n);

    /// Fails every cudaMemcpyAsync from the nth onward. The failure point for code that copies into
    /// or out of scratch it has not released yet, where there is no memset to fail instead.
    void fail_memcpy_after(int n);

    /// Returns to forwarding every cudaMemcpyAsync.
    void stop_failing_memcpys();

    /// cudaMemcpyAsync calls made since the last reset_async_memcpy_counters(), injected failures
    /// included.
    ///
    /// The stream argument is invisible in the copy's result: a copy issued on the default stream
    /// when the caller passed its own produces the same bytes, and if it is synchronous it also
    /// drains the device, so nothing a caller can observe afterwards tells it the work was not
    /// ordered against the caller's queue. Counting the call is the direct seam for that contract;
    /// the property that requires segmented::sort_by_key() to honour the stream it is given uses it.
    int async_memcpy_attempts();

    /// cudaMemcpyAsync calls whose stream argument differed from the expected stream, since the last
    /// reset_async_memcpy_counters(). Stays zero until set_expected_async_memcpy_stream() arms the
    /// check.
    int async_memcpy_stream_mismatches();

    /// Requires every subsequent cudaMemcpyAsync on this thread to pass `stream`. nullptr is a valid
    /// expectation (it means the default stream). The check stays armed and both counters keep
    /// accumulating until reset_async_memcpy_counters().
    void set_expected_async_memcpy_stream(cudaStream_t stream);

    /// Zeroes both counters and disarms the expected-stream check.
    void reset_async_memcpy_counters();

    /// Fails every cudaMemsetAsync from the nth onward. This is the injectable failure point for
    /// code that allocates scratch, initialises it, and releases it later -- the fill sits between
    /// the allocation and the release, so failing it reaches the unwind.
    void fail_memset_after(int n);

    /// Returns to forwarding every cudaMemsetAsync.
    void stop_failing_memsets();

    /// Returns to forwarding every stream-ordered allocation.
    void stop_failing_async_allocations();

    /// Stream-ordered allocations that have not been freed yet.
    int live_async_allocation_count();

    /// Zeroes the stream-ordered allocation counter.
    void reset_async_allocation_count();

    /// Device allocations that went through the wrapper and have not been freed yet. Unlike
    /// live_event_count() this does work for code compiled into the library, because the calls it
    /// counts are in .cpp/.cu files rather than in a header-only template.
    int live_allocation_count();

    /// Zeroes the allocation counter.
    void reset_allocation_count();

    /// Makes the next host allocation (operator new) fail, throwing std::bad_alloc.
    ///
    /// Separate from fail_allocation_after(), which covers cudaMalloc: a constructor that takes host
    /// arrays with new[] and a constructor that takes device buffers with cudaMalloc fail through
    /// different functions, and the guards for them need different hooks. Replacing operator new is
    /// ordinary C++; the replacement in cuda_alloc_injection.cpp forwards to malloc, so it changes
    /// nothing while idle -- the rest of the suite allocates through it and passes.
    void fail_host_allocation_after(int n);

    /// Returns operator new to forwarding every request.
    void stop_failing_host_allocations();

    /// Host allocations attempted since the last fail_host_allocation_after/stop.
    int host_allocation_attempts();

    /// Host allocations that have been made and not yet freed. Lets a case assert that an object
    /// which threw out of its constructor released what it took, instead of only that it threw.
    int live_host_allocation_count();

    /// Zeroes the live host allocation count. Call right before the code under test.
    void reset_live_host_allocation_count();

    // ---------------------------------------------------------------------------------------------
    // Arms for the CUDA calls that are not allocations. These are process-global rather than
    // per-thread (the arms above are thread_local): the call a case has to make fail can run on a
    // thread the library owns. DeviceHealthMonitor samples devices from its own background thread,
    // and an arm set on the test thread would never be seen there. The suite runs one property at
    // a time and every property disarms through RAII, so the wider scope cannot leak into a
    // neighbouring case. Each arm still covers exactly one entry point: arming a synchronize leaves
    // the memsets, copies, events and allocations forwarding.
    // ---------------------------------------------------------------------------------------------

    /// Fails every cudaStreamSynchronize from the nth onward, with cudaErrorInvalidResourceHandle.
    void fail_synchronization_after(int n);

    /// Returns to forwarding every cudaStreamSynchronize.
    void stop_failing_synchronizations();

    /// cudaStreamSynchronize calls attempted since the last fail/stop, failures included.
    int synchronize_attempts();

    /// Fails every cudaEventDestroy from the nth onward, with cudaErrorInvalidResourceHandle.
    ///
    /// The wrapper already counts destroys for live_event_count(); this additionally makes one
    /// fail, which is what code that guards the destroy has to report instead of dropping the
    /// handle. The event is left alive when the destroy is injected, so live_event_count() can
    /// tell a case that leaked it from one that released it after the failure.
    void fail_event_destroy_after(int n);

    /// Returns to forwarding every cudaEventDestroy.
    void stop_failing_event_destroys();

    /// cudaEventDestroy calls attempted since the last fail/stop, failures included.
    int event_destroy_attempts();

    /// The (free, total) pair an injected cudaMemGetInfo failure leaves in its output arguments.
    ///
    /// A failing query is not required to leave those arguments untouched, and code that ignores
    /// the status reports whatever it finds as a real measurement. The arm writes a recognisable
    /// pair so a case can tell "the failed query's values were ignored" from "they were used".
    inline constexpr size_t injected_free_bytes = size_t {1} << 30;
    inline constexpr size_t injected_total_bytes = size_t {2} << 30;

    /// Fails every cudaMemGetInfo from the nth onward, with cudaErrorInvalidValue, after writing
    /// injected_free_bytes/injected_total_bytes into the output arguments.
    void fail_mem_get_info_after(int n);

    /// Returns to forwarding every cudaMemGetInfo.
    void stop_failing_mem_get_info();

    /// cudaMemGetInfo calls attempted since the last fail/stop, failures included.
    int mem_get_info_attempts();

    /// Fails every synchronous cudaMemset from the nth onward, with cudaErrorInvalidValue.
    ///
    /// The asynchronous arm above covers cudaMemsetAsync; a buffer filled on the legacy default
    /// stream (or as a one-shot initialisation before a synchronous copy) goes through this one.
    void fail_sync_memset_after(int n);

    /// Returns to forwarding every synchronous cudaMemset.
    void stop_failing_sync_memsets();

    /// Synchronous cudaMemset calls attempted since the last fail/stop, failures included.
    int sync_memset_attempts();

    /// Fails every synchronous cudaMemcpy from the nth onward, with cudaErrorInvalidValue.
    void fail_sync_memcpy_after(int n);

    /// Returns to forwarding every synchronous cudaMemcpy.
    void stop_failing_sync_memcpys();

    /// Synchronous cudaMemcpy calls attempted since the last fail/stop, failures included.
    int sync_memcpy_attempts();

    /// Fails every cudaSetDevice from the nth onward, with cudaErrorInvalidDevice.
    ///
    /// The process-global scope matters here for the same reason as the arms above:
    /// DeviceHealthMonitor switches devices from the thread start_monitoring() creates, not from
    /// the thread that armed this, so a thread_local arm would never be seen there.
    void fail_set_device_after(int n);

    /// Returns to forwarding every cudaSetDevice.
    void stop_failing_set_device();

    /// cudaSetDevice calls attempted since the last fail/stop, failures included.
    int set_device_attempts();

    /// Fails every cudaOccupancyMaxActiveBlocksPerMultiprocessor from the nth onward, with
    /// cudaErrorInvalidValue, leaving *num_blocks untouched.
    ///
    /// The pre-fix defect this exists for is OccupancyAnalyzer::recommend() reading its output
    /// when the call failed, so the failure deliberately writes nothing: a caller that leaves the
    /// variable uninitialised sees whatever its stack frame held.
    ///
    /// The library's const-void* call reaches the runtime-API symbol of this name (the C++
    /// overload in the header is a template that forwards to the WithFlags entry point, but the
    /// non-template extern declaration wins for the pointer type the library passes), so --wrap
    /// intercepts it. cudaOccupancyMaxPotentialBlockSize is a different path and keeps
    /// succeeding, which is what lets a case fail only the inner query of recommend().
    void fail_occupancy_active_blocks_after(int n);

    /// Returns to forwarding every cudaOccupancyMaxActiveBlocksPerMultiprocessor.
    void stop_failing_occupancy_active_blocks();

    /// cudaOccupancyMaxActiveBlocksPerMultiprocessor calls attempted since the last fail/stop.
    int occupancy_active_blocks_attempts();

    /// Fails every cudaGetDeviceCount from the nth onward, with cudaErrorInvalidValue, after
    /// writing 0 into the output argument.
    ///
    /// A failing query is not required to leave its output untouched, and 0 is the value that
    /// makes the pre-fix MpiContext::get_local_device_id() fault deterministically: it returned
    /// local_rank_ % device_count, so a device count of zero aborts the process with SIGFPE
    /// instead of falling back to device 0. This arm is only armed from the property suite, but
    /// it is declared for both binaries because the same translation unit defines the wrapper
    /// and __real_cudaGetDeviceCount only exists where the linker is told to wrap the call.
    void fail_get_device_count_after(int n);

    /// Returns to forwarding every cudaGetDeviceCount.
    void stop_failing_get_device_count();

    /// cudaGetDeviceCount calls attempted since the last fail/stop, failures included.
    int get_device_count_attempts();

    /// The device id a failed cudaGetDevice leaves in its output argument.
    ///
    /// It has to name a device that is actually present: the pre-fix OccupancyAnalyzer
    /// constructor called cudaGetDevice(&old_device) without checking it and passed old_device
    /// to cudaSetDevice afterwards. A value cudaSetDevice rejects would make that ignored
    /// failure invisible and the regression would pass; a valid id makes the old code switch
    /// the calling thread deterministically.
    inline constexpr int injected_device_id = 1;

    /// Fails every cudaGetDevice from the nth onward, with cudaErrorInvalidValue, after writing
    /// injected_device_id into the output argument.
    ///
    /// The property only arms this with at least two visible devices, so the injected id is a
    /// real device and the pre-fix unconditional cudaSetDevice(old_device) succeeds and moves
    /// the caller to device 1. The wrapper does not touch the sticky error, like the arms above.
    void fail_get_device_after(int n);

    /// Returns to forwarding every cudaGetDevice.
    void stop_failing_get_device();

    /// cudaGetDevice calls attempted since the last fail/stop, failures included.
    int get_device_attempts();

    /// cudaGraphDestroy calls attempted since the last reset.
    ///
    /// A captured graph has no public liveness query: unlike an event or a stream, no caller-side
    /// status reports whether a handle was released, and a graph is a driver object rather than a
    /// heap allocation, so a dropped one is invisible to ASan and LSan alone. Counting the destroy
    /// attempts is what lets a property observe that the release happened. The wrapper is only
    /// routed by property_fixes (--wrap=cudaGraphDestroy is not in nova-tests' list), so its
    /// __real reference is declared weak: nova-tests still links this translation unit.
    int graph_destroy_attempts();

    /// Zeroes the graph-destroy counter. Call after the setup whose destroys are not under test.
    void reset_graph_destroy_attempts();

    /// cublasCreate calls attempted since the last reset_cublas_attempts(). Only property_fixes
    /// passes --wrap=cublasCreate_v2, so the wrapper is inert in nova-tests.
    ///
    /// A cuBLAS handle is created and released through its own API rather than through cudaMalloc,
    /// so neither ASan nor any caller-side status observes a dropped one: LeakSanitizer only
    /// reports it at process exit, when the driver is about to reclaim the resource anyway.
    /// Counting the create calls is what lets a normal property prove that the multi-device
    /// matmul populated DistributedMatmul's per-device handle cache, so the destroy count below
    /// is meaningful.
    int cublas_create_attempts();

    /// cublasDestroy calls attempted since the last reset_cublas_attempts().
    ///
    /// The multi-device matmul cache now registers its release() with the reset registry; a reset
    /// has to destroy the handles it cached. The pre-fix cache had no registration, so the count
    /// stayed zero -- see PROP-CUBLAS-CACHE-RELEASED-ON-RESET.
    int cublas_destroy_attempts();

    /// Zeroes both cuBLAS counters. Call after the setup whose creates are not under test, or
    /// before the code under test when both counts are the observation.
    void reset_cublas_attempts();

    /// cudaGetDeviceProperties calls attempted since the last reset.
    ///
    /// A function that queries a device property and discards the answer pays for a driver
    /// round-trip and reports nothing. The field such a query used to guard was the same literal
    /// zero whether the query succeeded or failed, so no result of the call can reveal it; the
    /// property that requires HealthMonitor::get_health_snapshot() to issue no query counts the
    /// calls here. cuda_runtime_api.h maps the public cudaGetDeviceProperties name onto the
    /// versioned cudaGetDeviceProperties_v2 symbol, so both the wrapper and property_fixes' link
    /// option name _v2. Only property_fixes passes the wrap, so the __real reference is declared
    /// weak and nova-tests, which links this translation unit without the flag, still links.
    ///
    /// Counted per thread: the call the property forbids is the one the snapshot makes on the
    /// caller's thread, and a query from a sampling thread must not decide the property.
    int device_properties_attempts();

    /// Zeroes the cudaGetDeviceProperties counter. Call immediately before the code under test.
    void reset_device_properties_attempts();

    /// std::memcpy calls seen with a null source or destination and a zero count, since the last
    /// reset.
    ///
    /// memcpy's pointer parameters are declared nonnull even when the count is zero, and an empty
    /// std::vector's data() is allowed to be null. Serialising an empty container therefore reached
    /// `std::memcpy(dst, empty.data(), 0)`, which copies nothing and changes no byte -- and is
    /// still undefined behaviour. Nothing crashes and nothing observes it except UBSan, so a
    /// counter in this shim is the only way a normal property can require its absence.
    ///
    /// The wrapper counts exactly that case and returns dst without calling libc; every other call
    /// goes to __real_memcpy unchanged. Only property_fixes passes --wrap=memcpy, so the __real
    /// reference is declared weak and nova-tests, which links this translation unit without that
    /// flag, still links.
    int null_memcpy_attempts();

    /// Zeroes the null-memcpy counter. Call immediately before the code under test.
    void reset_null_memcpy_attempts();

    /// NCCL group nesting depth the wrappers have seen for the calling thread.
    ///
    /// NCCL keeps its group state per thread: ncclGroupStart() raises the depth, ncclGroupEnd()
    /// lowers it, and collectives issued at depth zero run unbatched. This seam exists because the
    /// two orders are indistinguishable from their results: an all-reduce issued after
    /// ncclGroupEnd() still succeeds and still produces the reduced values, so no NcclResult and no
    /// buffer comparison can tell "inside the group" from "after the group". Only property_fixes
    /// passes --wrap for ncclGroupStart/ncclGroupEnd/ncclAllReduce, so the wrappers are inert in
    /// nova-tests and the counter stays zero there.
    int nccl_group_depth();

    /// All-reduce calls the wrapper observed at group depth <= 0 since the last reset.
    ///
    /// Process-global rather than per-thread because the probe runs one rank per thread and reads
    /// the single sum after every rank has joined. A count above zero means at least one collective
    /// was issued after the group closed -- the pre-fix order in
    /// NcclGroupHandle::execute_internal(), which called ncclGroupEnd() before the loop that
    /// queues the collectives.
    int nccl_collectives_outside_group();

    /// Zeroes the NCCL group depth and the outside-group counter. Call before the code under test.
    void reset_nccl_group_counters();

    // ---------------------------------------------------------------------------------------------
    // Output-initialisation probe: poison fresh allocations and observe what cuSPARSE reads.
    //
    // Some entries promise to overwrite a caller-provided buffer and then read it anyway.
    // nova::sparse::spmv() is one: with beta == 0 cuSPARSE overwrites y, but the
    // vector_scalar_multiply fast path it picks for small matrices loads y before scaling it by
    // beta, so a fresh cudaMalloc handed straight to it is read uninitialised. The fix is a memset
    // that changes no result, which leaves compute-sanitizer --tool initcheck as the only old
    // observation. The two arms below make the read visible in a normal build:
    //
    //   set_poison_allocations(true) fills every device allocation that succeeds from now on with
    //   0xFF bytes, so a buffer nobody wrote to cannot pass for zeroed;
    //   set_spmv_output_check(true) makes the wrapped cusparseSpMV copy y back before forwarding
    //   and count the nonzero elements it finds. A beta == 0 call promises to overwrite y, so no
    //   incoming element may be nonzero.
    //
    // Both arms are per-thread and every property disarms them through RAII. The readback runs on
    // the default stream before the forward, so a property must use a synchronous entry point:
    // spmv_async() queues the memset on its own stream and the readback would not be ordered
    // against it.
    // ---------------------------------------------------------------------------------------------

    /// Fills every succeeding device allocation on this thread with 0xFF while armed. Any caller
    /// that expects zero-filled device memory gets a recognisable non-zero pattern instead.
    void set_poison_allocations(bool armed);

    /// Arms the wrapped cusparseSpMV output check on this thread. Only property_fixes passes
    /// --wrap=cusparseSpMV, so in nova-tests the wrapper is never called and the counters stay 0.
    void set_spmv_output_check(bool armed);

    /// Disarms the output check and zeroes its counters/element record.
    void reset_spmv_output_check();

    /// beta == 0 cusparseSpMV calls the wrapper observed while armed.
    int spmv_output_checks();

    /// Observed calls whose incoming y held at least one nonzero element, or could not be inspected.
    /// Zero is the property: every one of those calls promised to overwrite y.
    int spmv_output_violations();

    /// Element count of the y vector seen by the most recent observed call; 0 before the first one.
    int64_t spmv_output_elements();

}  // namespace cuda_test
