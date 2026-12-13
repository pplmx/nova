# Formal coverage map

Generated from HEAD 0f1cc41 plus the task-48 model fixes on 2026-12-13. This is an inventory of **candidate stateful definitions**, not a claim that every invariant is proved. "Modelled" means a bounded Z3 model exists in the listed `tools/formal` module; it never means unbounded verification or full behavioural equivalence.

## Reproduce

```bash
rg -n '^\s*(class|struct)\s+[A-Za-z_][A-Za-z0-9_]*' include/cuda src --glob '*.{h,hpp,cu,cpp}'
rg -n 'static\s+[A-Za-z_].*instance\s*\(' include/cuda src --glob '*.{h,hpp,cu,cpp}'
cd tools/formal && uv run python verify.py
```

The first command finds 540 definitions (513 unique file+name candidates); the second finds 37 singleton `instance()` declarations. The tables below classify all 513 unique candidates and all 37 singleton declarations. Definitions were de-duplicated by `(file, class_name)` but not by namespace.

## Summary

| status                                               | count | meaning                                                                                    |
| ---------------------------------------------------- | ----- | ------------------------------------------------------------------------------------------ |
| modelled (bounded subset)                            | 31    | exact class has a bounded model below                                                      |
| partial (same module, class not separately modelled) | 122   | same translation unit/module has a bounded model, this definition is not separately proved |
| not modelled                                         | 360   | no bounded model; concrete reason in table                                                 |
| total candidates                                     | 513   | unique file+name class/struct definitions                                                  |

**Formal check totals:** 34 modules, **374/374 checks** — 202 bounded proofs, 41 known counterexamples, 80 witnesses/reachability checks, 18 arithmetic/formula constraints, 33 sanity mutants. The per-module rows below sum to those totals (witnesses+reachability are grouped as the harness reports them).

**Proofs are not universal.** Bounded depths, fixed graph/rank sizes and arithmetic abstractions are stated in each module docstring and in `README.md` limits; nothing here proves all possible invariants of a class.

## Per-module counts (from `verify.py`)

| module                | file                            | total | proofs | counterexamples | witnesses+reachability | arithmetic | sanity |
| --------------------- | ------------------------------- | ----- | ------ | --------------- | ---------------------- | ---------- | ------ |
| `preemption`          | `formal/preemption.py`          | 15    | 9      | 3               | 1                      | 0          | 2      |
| `retry`               | `formal/retry.py`               | 15    | 10     | 1               | 3                      | 0          | 1      |
| `timeout_ctx`         | `formal/timeout_ctx.py`         | 26    | 16     | 2               | 6                      | 0          | 2      |
| `memory_pool`         | `formal/memory_pool.py`         | 17    | 11     | 2               | 2                      | 0          | 2      |
| `nccl_importance`     | `formal/nccl_importance.py`     | 4     | 4      | 0               | 0                      | 0          | 0      |
| `kv_cache`            | `formal/kv_cache.py`            | 27    | 17     | 3               | 4                      | 0          | 3      |
| `inference_scheduler` | `formal/inference_scheduler.py` | 22    | 15     | 2               | 3                      | 0          | 2      |
| `inference_block`     | `formal/inference_block.py`     | 15    | 8      | 2               | 3                      | 0          | 2      |
| `streaming_cache`     | `formal/streaming_cache.py`     | 12    | 6      | 1               | 4                      | 0          | 1      |
| `pool_lifecycle`      | `formal/pool_lifecycle.py`      | 29    | 12     | 4               | 7                      | 0          | 6      |
| `ownership`           | `formal/ownership.py`           | 27    | 15     | 1               | 6                      | 0          | 5      |
| `fft_activation`      | `formal/fft_activation.py`      | 4     | 1      | 0               | 3                      | 0          | 0      |
| `fp8`                 | `formal/fp8.py`                 | 11    | 7      | 3               | 0                      | 0          | 1      |
| `int8_quant`          | `formal/int8_quant.py`          | 8     | 0      | 0               | 1                      | 7          | 0      |
| `pipeline`            | `formal/pipeline.py`            | 13    | 6      | 5               | 2                      | 0          | 0      |
| `nccl_topology`       | `formal/nccl_topology.py`       | 7     | 3      | 1               | 2                      | 0          | 1      |
| `timeline`            | `formal/timeline.py`            | 12    | 5      | 2               | 3                      | 0          | 2      |
| `calibrator`          | `formal/calibrator.py`          | 4     | 0      | 0               | 0                      | 4          | 0      |
| `autotuner`           | `formal/autotuner.py`           | 7     | 3      | 0               | 4                      | 0          | 0      |
| `checkpoint`          | `formal/checkpoint.py`          | 5     | 1      | 0               | 4                      | 0          | 0      |
| `cublas_priority`     | `formal/cublas_priority.py`     | 7     | 5      | 0               | 2                      | 0          | 0      |
| `graph`               | `formal/graph.py`               | 4     | 2      | 1               | 1                      | 0          | 0      |
| `comm_recovery`       | `formal/comm_recovery.py`       | 11    | 7      | 0               | 2                      | 2          | 0      |
| `graph_executor`      | `formal/graph_executor.py`      | 12    | 5      | 3               | 1                      | 0          | 3      |
| `memory_defrag_mesh`  | `formal/memory_defrag_mesh.py`  | 4     | 3      | 0               | 1                      | 0          | 0      |
| `memory_error`        | `formal/memory_error.py`        | 10    | 6      | 3               | 1                      | 0          | 0      |
| `memory_opt`          | `formal/memory_opt.py`          | 11    | 6      | 1               | 4                      | 0          | 0      |
| `metrics_health`      | `formal/metrics_health.py`      | 8     | 4      | 1               | 3                      | 0          | 0      |
| `multinode_cache`     | `formal/multinode_cache.py`     | 4     | 3      | 0               | 1                      | 0          | 0      |
| `mesh_timeline`       | `formal/mesh_timeline.py`       | 4     | 3      | 0               | 1                      | 0          | 0      |
| `optimizer`           | `formal/optimizer.py`           | 4     | 2      | 0               | 1                      | 1          | 0      |
| `observability`       | `formal/observability.py`       | 4     | 1      | 0               | 1                      | 2          | 0      |
| `ring_attention`      | `formal/ring_attention.py`      | 6     | 5      | 0               | 1                      | 0          | 0      |
| `production_async`    | `formal/production_async.py`    | 5     | 1      | 0               | 2                      | 2          | 0      |

## Singleton declarations

| file:line                                               | status                    | module/reason                                                       |
| ------------------------------------------------------- | ------------------------- | ------------------------------------------------------------------- |
| `include/cuda/tools/timeline_visualizer.h:22`           | modelled (bounded subset) | mesh_timeline                                                       |
| `include/cuda/tools/timeline_visualizer.h:63`           | modelled (bounded subset) | mesh_timeline                                                       |
| `include/cuda/mesh/device_mesh.h:125`                   | modelled (bounded subset) | mesh_timeline                                                       |
| `include/cuda/tools/bank_conflict_analyzer.h:33`        | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/memory_opt/memory_optimizer.h:44`         | not modelled              | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:181`        | not modelled              | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:227`        | not modelled              | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/error/timeout.hpp:239`                    | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/degrade.hpp:150`                    | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/testing/memory_safety.h:23`               | not modelled              | test scaffolding, not a product invariant                           |
| `include/cuda/memory_error/memory_error_handler.h:53`   | modelled (bounded subset) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:102`  | modelled (bounded subset) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:138`  | modelled (bounded subset) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:160`  | modelled (bounded subset) | memory_error                                                        |
| `include/cuda/testing/layer_error_injection.h:25`       | not modelled              | test scaffolding, not a product invariant                           |
| `include/cuda/testing/fp_determinism.h:19`              | not modelled              | test scaffolding, not a product invariant                           |
| `include/cuda/distributed/common.h:54`                  | not modelled              | real collective/communicator state, not modelled                    |
| `include/cuda/observability/timeline.h:62`              | modelled (bounded subset) | timeline                                                            |
| `include/cuda/comm/comm_error_recovery.h:41`            | modelled (bounded subset) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:78`            | modelled (bounded subset) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:190`           | modelled (bounded subset) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:209`           | modelled (bounded subset) | comm_recovery                                                       |
| `include/cuda/nccl/nccl_context.h:171`                  | modelled (bounded subset) | nccl_topology                                                       |
| `include/cuda/multinode/multi_node_context.h:28`        | not modelled              | real collective/communicator state, not modelled                    |
| `include/cuda/multinode/multi_node_context.h:29`        | not modelled              | real collective/communicator state, not modelled                    |
| `include/cuda/checkpoint/checkpoint_manager.h:103`      | modelled (bounded subset) | checkpoint                                                          |
| `include/cuda/mpi/mpi_context.h:102`                    | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/fused_matmul_bias_act.h:79` | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/kernel_fusion.h:18`         | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/preemption/preemption_handler.h:42`       | modelled (bounded subset) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:74`       | modelled (bounded subset) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:123`      | modelled (bounded subset) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:179`      | modelled (bounded subset) | preemption                                                          |
| `include/cuda/performance/autotuner.h:136`              | modelled (bounded subset) | autotuner                                                           |
| `include/cuda/performance/profiler.h:31`                | not modelled              | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/nvblox_metrics.h:59`          | not modelled              | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/kernel_profiler.h:19`         | not modelled              | CUDA driver/profiling state, not modelled                           |

## Full candidate inventory

| file:line                                                     | class/struct                       | status                                               | module/reason                                                       |
| ------------------------------------------------------------- | ---------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------- |
| `include/cuda/algo/flash_attention.h:14`                      | `FlashAttentionConfig`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/flash_attention.h:30`                      | `FlashAttention`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/flash_attention.h:83`                      | `alignas`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/kernel_launcher.h:35`                      | `KernelLauncher`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sample_sort.h:14`                          | `SortResult`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sample_sort.h:28`                          | `SampleSortConfig`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/segmented_sort.h:40`                       | `SegmentedSortConfig`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sort.h:21`                                 | `KeyValuePair`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sort.h:28`                                 | `TopKResult`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sort.h:37`                                 | `BinarySearchResult`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/spmv.h:28`                                 | `SpMVConfig`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sssp.h:17`                                 | `RunStats`                         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sssp.h:38`                                 | `SSSPResult`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/algo/sssp.h:52`                                 | `SSSPConfig`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/async/async_copy.h:22`                          | `CopyContext`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/async/pinned_memory.h:18`                       | `PinnedMemoryAllocationError`      | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/async/pinned_memory.h:31`                       | `PinnedMemory`                     | modelled (bounded subset)                            | production_async (bounded model)                                    |
| `include/cuda/async/pinned_memory.h:135`                      | `PinnedBuffer`                     | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/async/stream_manager.h:19`                      | `StreamConfig`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/async/stream_manager.h:24`                      | `PriorityRange`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/async/stream_manager.h:52`                      | `StreamManager`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/benchmark.h:22`                       | `BenchmarkResult`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/benchmark.h:33`                       | `BenchmarkOptions`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/benchmark.h:48`                       | `Benchmark`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:22`                            | `MemoryDomain`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:26`                            | `DeviceDomain`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:30`                            | `AlgoDomain`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:34`                            | `DistributedDomain`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:38`                            | `BenchmarkDomain`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/benchmark/nvtx.h:43`                            | `ScopedRange`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/checkpoint/checkpoint_manager.h:13`             | `StorageBackend`                   | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:46`             | `FileStorageBackend`               | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:69`             | `Impl`                             | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:73`             | `SerializedTensor`                 | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:81`             | `CheckpointManifest`               | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:94`             | `CheckpointInfo`                   | partial (same module, class not separately modelled) | checkpoint                                                          |
| `include/cuda/checkpoint/checkpoint_manager.h:101`            | `CheckpointManager`                | modelled (bounded subset)                            | checkpoint (bounded model)                                          |
| `include/cuda/comm/comm_error_recovery.h:28`                  | `CommError`                        | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:39`                  | `HealthMonitor`                    | modelled (bounded subset)                            | comm_recovery (bounded model)                                       |
| `include/cuda/comm/comm_error_recovery.h:57`                  | `HealthStatus`                     | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:72`                  | `Impl`                             | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:76`                  | `RetryHandler`                     | modelled (bounded subset)                            | comm_recovery (bounded model)                                       |
| `include/cuda/comm/comm_error_recovery.h:80`                  | `RetryConfig`                      | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:88`                  | `State`                            | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:188`                 | `ErrorClassifier`                  | partial (same module, class not separately modelled) | comm_recovery                                                       |
| `include/cuda/comm/comm_error_recovery.h:207`                 | `CommErrorRecovery`                | modelled (bounded subset)                            | comm_recovery (bounded model)                                       |
| `include/cuda/device/cublas_context.h:16`                     | `CublasContext`                    | modelled (bounded subset)                            | cublas_priority (bounded handle-owned model)                        |
| `include/cuda/device/error.h:13`                              | `CudaException`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/device/error.h:29`                              | `CublasException`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/device/error.h:76`                              | `OperationContext`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/device/error.h:83`                              | `CudaExceptionWithContext`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/distributed/all_gather.h:45`                    | `DistributedAllGather`             | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/barrier.h:51`                       | `MeshBarrier`                      | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/broadcast.h:41`                     | `DistributedBroadcast`             | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/common.h:48`                        | `MeshStreams`                      | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/matmul.h:44`                        | `DistributedMatmulOptions`         | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/matmul.h:91`                        | `DistributedMatmul`                | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/reduce.h:49`                        | `DistributedReduce`                | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/sequence_parallel.h:31`             | `SequenceParallelConfig`           | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/sequence_parallel.h:51`             | `SequenceParallelAttention`        | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/distributed/sequence_parallel.h:85`             | `RingSequenceParallelism`          | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/error/cublas_error.hpp:49`                      | `cublas_error_info`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cublas_error.hpp:88`                      | `cublas_error_category`            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cublas_error.hpp:163`                     | `cublas_exception`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cublas_error.hpp:203`                     | `cublas_error_guard`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cuda_error.hpp:41`                        | `cuda_error_info`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cuda_error.hpp:87`                        | `cuda_error_category`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cuda_error.hpp:162`                       | `cuda_exception`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/cuda_error.hpp:205`                       | `cuda_error_guard`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/degrade.hpp:98`                           | `degradation_event`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/degrade.hpp:123`                          | `quality_threshold`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/degrade.hpp:144`                          | `degradation_manager`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/retry.hpp:53`                             | `retry_config`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/retry.hpp:75`                             | `circuit_breaker_config`           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/retry.hpp:102`                            | `circuit_breaker`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/retry.hpp:181`                            | `retry_executor`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/timeout.hpp:70`                           | `timeout_error_category`           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/timeout.hpp:158`                          | `timeout_config`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/timeout.hpp:177`                          | `operation_context`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/timeout.hpp:233`                          | `timeout_manager`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/error/timeout_context.hpp:38`                   | `timeout_context`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/fft/fft.h:20`                                   | `FFTPlan`                          | modelled (bounded subset)                            | fft_activation (bounded model)                                      |
| `include/cuda/fft/fft_types.h:48`                             | `Complex`                          | partial (same module, class not separately modelled) | fft_activation                                                      |
| `include/cuda/fft/fft_types.h:63`                             | `FFTConfig`                        | partial (same module, class not separately modelled) | fft_activation                                                      |
| `include/cuda/gnn/attention.hpp:45`                           | `GraphAttention`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/gnn/message_passing.hpp:47`                     | `MessagePassing`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/gnn/sampling.hpp:32`                            | `GraphSampler`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/gnn/sampling.hpp:45`                            | `SampledNeighbors`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/graph/bfs.h:7`                                  | `BFSResult`                        | modelled (bounded subset)                            | graph (bounded model)                                               |
| `include/cuda/graph/csr_graph.h:12`                           | `CSRGraph`                         | partial (same module, class not separately modelled) | graph                                                               |
| `include/cuda/graph/pagerank.h:11`                            | `PageRankResult`                   | not modelled                                         | PageRank arithmetic-only rows removed (AUDIT_4 G-01)                |
| `include/cuda/graph/pagerank.h:84`                            | `PageRankOptions`                  | partial (same module, class not separately modelled) | graph                                                               |
| `include/cuda/inference/beam_search.h:38`                     | `BeamSearchConfig`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/beam_search.h:77`                     | `TopKSampler`                      | not modelled                                         | arithmetic-only model removed; no top-k transition (AUDIT_3)        |
| `include/cuda/inference/beam_search.h:104`                    | `TopPSampler`                      | not modelled                                         | arithmetic-only model removed; no top-p transition (AUDIT_3)        |
| `include/cuda/inference/beam_search.h:131`                    | `BeamSearchManager`                | not modelled                                         | arithmetic-only model removed; no beam transition (AUDIT_3)         |
| `include/cuda/inference/beam_search.h:52`                     | `BeamHypothesis`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/beam_search.h:63`                     | `BeamSearchTraceEntry`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/beam_search.h:176`                    | `TraceStats`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/block_manager.h:16`                   | `Sequence`                         | partial (same module, class not separately modelled) | inference_block                                                     |
| `include/cuda/inference/block_manager.h:30`                   | `BlockManagerConfig`               | partial (same module, class not separately modelled) | inference_block                                                     |
| `include/cuda/inference/block_manager.h:44`                   | `BlockManager`                     | modelled (bounded subset)                            | inference_block (bounded model)                                     |
| `include/cuda/inference/scheduler.h:17`                       | `SchedulerConfig`                  | partial (same module, class not separately modelled) | inference_scheduler                                                 |
| `include/cuda/inference/scheduler.h:50`                       | `SequenceManager`                  | partial (same module, class not separately modelled) | inference_scheduler                                                 |
| `include/cuda/inference/scheduler.h:81`                       | `Scheduler`                        | modelled (bounded subset)                            | inference_scheduler (bounded model)                                 |
| `include/cuda/inference/speculative_decoding.h:16`            | `SpeculativeDecodingConfig`        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:39`            | `DraftToken`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:46`            | `VerificationResult`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:52`            | `LogProbEntry`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:59`            | `LogProbTracker`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:79`            | `SpeculativeDecodingRunner`        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/inference/speculative_decoding.h:138`           | `KVCacheSnapshot`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/linalg/linalg.h:39`                             | `SVDResult`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/linalg/linalg.h:47`                             | `EVDResult`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/linalg/linalg.h:53`                             | `QRResult`                         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/linalg/linalg.h:58`                             | `CholeskyResult`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/memory/buffer-inl.h:144`                        | `Buffer`                           | partial (same module, class not separately modelled) | ownership                                                           |
| `include/cuda/memory/buffer.h:13`                             | `Buffer`                           | modelled (bounded subset)                            | ownership (bounded model)                                           |
| `include/cuda/memory/distributed_pool.h:14`                   | `OwnershipRecord`                  | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/memory/distributed_pool.h:21`                   | `DevicePoolMetrics`                | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/memory/distributed_pool.h:39`                   | `DistributedMemoryPool`            | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/memory/distributed_pool.h:41`                   | `Config`                           | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/memory/distributed_pool.h:100`                  | `DeviceMemory`                     | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/memory/kv_cache_allocator.h:22`                 | `KVCacheBlock`                     | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:37`                 | `KVCacheAllocatorConfig`           | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:55`                 | `KVCacheStats`                     | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:87`                 | `KVCacheAllocator`                 | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:129`                | `PrefixMatch`                      | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:177`                | `FragmentationReport`              | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:207`                | `ChunkedPrefill`                   | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/kv_cache_allocator.h:235`                | `PrefixCacheEntry`                 | partial (same module, class not separately modelled) | kv_cache                                                            |
| `include/cuda/memory/memory_pool.h:14`                        | `MemoryPool`                       | modelled (bounded subset)                            | memory_pool + memory_defrag_mesh (bounded models)                   |
| `include/cuda/memory/memory_pool.h:16`                        | `Config`                           | partial (same module, class not separately modelled) | memory_pool                                                         |
| `include/cuda/memory/memory_pool.h:23`                        | `PoolMetrics`                      | partial (same module, class not separately modelled) | memory_pool                                                         |
| `include/cuda/memory/memory_pool.h:132`                       | `Block`                            | partial (same module, class not separately modelled) | memory_pool                                                         |
| `include/cuda/memory/memory_pool.h:143`                       | `AllocationInfo`                   | partial (same module, class not separately modelled) | memory_pool                                                         |
| `include/cuda/memory/memory_pool.h:169`                       | `ScopedMemoryPool`                 | partial (same module, class not separately modelled) | memory_pool                                                         |
| `include/cuda/memory/streaming_cache_manager.h:14`            | `StreamingCacheConfig`             | partial (same module, class not separately modelled) | streaming_cache                                                     |
| `include/cuda/memory/streaming_cache_manager.h:22`            | `PrefetchRequest`                  | partial (same module, class not separately modelled) | streaming_cache                                                     |
| `include/cuda/memory/streaming_cache_manager.h:28`            | `StreamingCacheManager`            | modelled (bounded subset)                            | streaming_cache (bounded model)                                     |
| `include/cuda/memory/unique_ptr.h:25`                         | `unique_ptr`                       | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_error/memory_error_handler.h:16`         | `MemoryError`                      | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:51`         | `DeviceHealthMonitor`              | modelled (bounded subset)                            | memory_error (bounded model)                                        |
| `include/cuda/memory_error/memory_error_handler.h:55`         | `DeviceHealth`                     | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:96`         | `Impl`                             | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:100`        | `MemoryErrorHandler`               | modelled (bounded subset)                            | memory_error (bounded model)                                        |
| `include/cuda/memory_error/memory_error_handler.h:117`        | `Telemetry`                        | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:136`        | `CudaErrorDetector`                | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_error/memory_error_handler.h:158`        | `DegradationManager`               | partial (same module, class not separately modelled) | memory_error                                                        |
| `include/cuda/memory_opt/memory_optimizer.h:12`               | `CompressionConfig`                | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:42`               | `CheckpointCompressor`             | modelled (bounded subset)                            | memory_opt/compression (bounded model)                              |
| `include/cuda/memory_opt/memory_optimizer.h:94`               | `GradientAccumulator`              | modelled (bounded subset)                            | memory_opt/accum (bounded model)                                    |
| `include/cuda/memory_opt/memory_optimizer.h:114`              | `MemoryBlock`                      | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:121`              | `MemoryDefragmenter`               | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:165`              | `MemoryOptimizationStats`          | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:179`              | `MemoryOptimizationManager`        | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:216`              | `PoolTuningConfig`                 | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:225`              | `AdaptiveMemoryPoolTuner`          | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/memory_opt/memory_optimizer.h:247`              | `TuningStats`                      | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/mesh/device_mesh.h:43`                          | `PeerInfo`                         | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/mesh/device_mesh.h:69`                          | `PeerCapabilityMap`                | not modelled                                         | raw peer-matrix rows removed (AUDIT_4 M-01)                         |
| `include/cuda/mesh/device_mesh.h:119`                         | `DeviceMesh`                       | modelled (bounded subset)                            | mesh_timeline + memory_defrag_mesh init lifecycle (bounded models)  |
| `include/cuda/mesh/device_mesh.h:193`                         | `ScopedDevice`                     | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/mesh/peer_copy.h:53`                            | `PeerCopy`                         | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/mpi/mpi_context.h:51`                           | `MpiException`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/mpi/mpi_context.h:80`                           | `MpiConfig`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/mpi/mpi_context.h:100`                          | `MpiContext`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/multinode/multi_node_context.h:26`              | `MultiNodeContext`                 | modelled (bounded subset)                            | multinode_cache (bounded config/lifecycle model)                    |
| `include/cuda/multinode/multi_node_context.h:31`              | `NodeConfig`                       | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/multinode/multi_node_context.h:84`              | `HierarchicalAllReduce`            | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/multinode/multi_node_context.h:99`              | `HierarchicalBarrier`              | not modelled                                         | real collective/communicator state, not modelled                    |
| `include/cuda/nccl/nccl_all_gather.h:42`                      | `NcclAllGather`                    | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_all_reduce.h:46`                      | `NcclAllReduce`                    | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_barrier.h:37`                         | `NcclBarrier`                      | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_broadcast.h:40`                       | `NcclBroadcast`                    | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_collective.h:47`                      | `NcclCollective`                   | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_context.h:75`                         | `NcclException`                    | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_context.h:129`                        | `NcclContextConfig`                | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_context.h:165`                        | `NcclContext`                      | modelled (bounded subset)                            | nccl_importance (bounded model)                                     |
| `include/cuda/nccl/nccl_error.h:61`                           | `NcclResult`                       | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_group.h:50`                           | `NcclGroupHandle`                  | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_ops.h:39`                             | `NcclOps`                          | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_reduce_scatter.h:40`                  | `NcclReduceScatter`                | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_types.h:32`                           | `ncclComm_v2`                      | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_validation.h:38`                      | `VersionInfo`                      | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/nccl/nccl_validation.h:77`                      | `ValidationResult`                 | partial (same module, class not separately modelled) | nccl_topology                                                       |
| `include/cuda/neural/activations.h:7`                         | `ActivationOptions`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/fused_matmul_bias_act.h:14`       | `MatmulBiasActConfig`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/fused_matmul_bias_act.h:22`       | `FusedMatmulBiasAct`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/fused_matmul_bias_act.h:68`       | `FusionPolicy`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/fused_matmul_bias_act.h:77`       | `FusionPolicyManager`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/kernel_fusion.h:8`                | `FusionConfig`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/kernel_fusion.h:16`               | `FusionKernelRegistry`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/fusion/kernel_fusion.h:43`               | `FusedLayerNormSoftmax`            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/layer_norm.h:15`                         | `LayerNormResult`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/layer_norm.h:54`                         | `LayerNormParams`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/layer_norm.h:139`                        | `LayerNorm`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:11`                | `CrossEntropyConfig`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:92`                | `FocalLossConfig`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:102`               | `ContrastiveLossConfig`            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:117`               | `LossFunction`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:125`               | `CrossEntropyLossFunction`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:138`               | `FocalLossFunction`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/loss/loss_functions.h:151`               | `ContrastiveLossFunction`          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/matmul.h:8`                              | `MatmulOptions`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/optimizers/optimizers.h:13`              | `OptimizerConfig`                  | partial (same module, class not separately modelled) | optimizer                                                           |
| `include/cuda/neural/optimizers/optimizers.h:22`              | `AdamWOptimizer`                   | modelled (bounded subset)                            | optimizer (bounded model)                                           |
| `include/cuda/neural/optimizers/optimizers.h:73`              | `LAMBConfig`                       | partial (same module, class not separately modelled) | optimizer                                                           |
| `include/cuda/neural/optimizers/optimizers.h:83`              | `LAMBOptimizer`                    | modelled (bounded subset)                            | optimizer (bounded model)                                           |
| `include/cuda/neural/optimizers/optimizers.h:118`             | `GradientClipConfig`               | partial (same module, class not separately modelled) | optimizer                                                           |
| `include/cuda/neural/optimizers/optimizers.h:128`             | `GradientClipper`                  | partial (same module, class not separately modelled) | optimizer                                                           |
| `include/cuda/neural/softmax.h:7`                             | `SoftmaxResult`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/sync_batch_norm.h:7`                     | `SyncBatchNormParams`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/sync_batch_norm.h:14`                    | `SyncBatchNorm`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_attention.h:53`          | `TensorParallelMultiHeadAttention` | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_block.h:48`              | `TransformerBlock`                 | not modelled                                         | thread/atomic/callback scheduling, outside Z3 model                 |
| `include/cuda/neural/tensor_parallel_layers.h:51`             | `ColumnParallelLayer`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_layers.h:190`            | `RowParallelLayer`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_layers.h:320`            | `TensorParallelMLP`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_matmul.h:58`             | `TensorParallelMatmul`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_profile.h:21`            | `TensorParallelProfile`            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/tensor_parallel_profile.h:42`            | `TensorParallelProfiler`           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/training.h:53`                           | `MicroTrainer`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/training_transformer.h:50`               | `TransformerTrainer`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/transformer/attention.h:9`               | `MultiHeadAttentionConfig`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/transformer/attention.h:17`              | `MultiHeadAttention`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/transformer/attention.h:57`              | `PositionalEncodingConfig`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/neural/transformer/attention.h:64`              | `PositionalEncoding`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/numeric/numeric.h:19`                           | `MonteCarloResult`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/numeric/numeric.h:27`                           | `IntegrationResult`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/numeric/numeric.h:51`                           | `RootFindingResult`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/numeric/numeric.h:61`                           | `InterpolationResult`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/observability/bandwidth_tracker.h:10`           | `BandwidthResult`                  | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/bandwidth_tracker.h:17`           | `BandwidthTracker`                 | modelled (bounded subset)                            | observability (bounded model)                                       |
| `include/cuda/observability/bandwidth_tracker.h:40`           | `DeviceMemoryBandwidth`            | modelled (bounded subset)                            | observability (bounded model)                                       |
| `include/cuda/observability/inference_nvtx.h:9`               | `InferenceNVTXDomain`              | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/inference_nvtx.h:64`              | `ScopedPrefill`                    | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/inference_nvtx.h:70`              | `ScopedDecode`                     | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/inference_nvtx.h:76`              | `ScopedAttention`                  | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/inference_nvtx.h:82`              | `ScopedScheduling`                 | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/kernel_stats.h:12`                | `KernelStats`                      | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/kernel_stats.h:36`                | `KernelStatsCollector`             | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/kernel_stats.h:58`                | `ScopedKernelTiming`               | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/kernel_stats.h:92`                | `OccupancyMetrics`                 | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/nvtx_extensions.h:63`             | `NVTXDomains`                      | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/nvtx_extensions.h:93`             | `ScopedRange`                      | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/nvtx_extensions.h:135`            | `NullScopedRange`                  | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/occupancy_analyzer.h:10`          | `OccupancyRecommendation`          | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/occupancy_analyzer.h:18`          | `OccupancyAnalysis`                | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/occupancy_analyzer.h:33`          | `OccupancyAnalyzer`                | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/occupancy_analyzer.h:55`          | `BlockSizeFeedback`                | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/timeline.h:36`                    | `TimelineEvent`                    | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/timeline.h:45`                    | `ChromeTraceEvent`                 | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/timeline.h:58`                    | `ProcessIdTag`                     | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/timeline.h:60`                    | `TimelineExporter`                 | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/observability/timeline.h:111`                   | `ScopedTimelineEvent`              | partial (same module, class not separately modelled) | timeline                                                            |
| `include/cuda/performance/autotuner.h:16`                     | `AutotuneConfig`                   | partial (same module, class not separately modelled) | autotuner                                                           |
| `include/cuda/performance/autotuner.h:27`                     | `AutotuneResult`                   | partial (same module, class not separately modelled) | autotuner                                                           |
| `include/cuda/performance/autotuner.h:34`                     | `Autotuner`                        | modelled (bounded subset)                            | autotuner (bounded model)                                           |
| `include/cuda/performance/autotuner.h:128`                    | `TunedParameters`                  | partial (same module, class not separately modelled) | autotuner                                                           |
| `include/cuda/performance/autotuner.h:134`                    | `AutotuneRegistry`                 | partial (same module, class not separately modelled) | autotuner                                                           |
| `include/cuda/performance/bandwidth/cache_analyzer.h:13`      | `CacheMetrics`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/cache_analyzer.h:21`      | `CacheAnalyzer`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/cache_analyzer.h:38`      | `BandwidthAnalysis`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/roofline_model.h:11`      | `RooflinePoint`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/roofline_model.h:20`      | `DevicePeaks`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/roofline_model.h:29`      | `RooflineModel`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/roofline_model.h:100`     | `BandwidthSample`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/bandwidth/roofline_model.h:107`     | `BandwidthUtilizationTracker`      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:12`  | `DashboardConfig`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:20`  | `DashboardData`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:21`  | `Header`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:29`  | `RooflineSection`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:39`  | `FusionSection`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:48`  | `BandwidthSection`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:56`  | `KernelSection`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:77`  | `DashboardExporter`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/dashboard_exporter.h:112` | `DashboardGenerator`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/flame_graph.h:12`         | `FlameGraphNode`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/flame_graph.h:21`         | `ChromeTraceEvent`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/flame_graph.h:31`         | `FlameGraphGenerator`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/dashboard/flame_graph.h:58`         | `NVTraceParser`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/device_info.h:17`                   | `DeviceProperties`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/fusion_patterns.h:9`         | `FusionPatterns`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/fusion_profitability.h:12`   | `FusionProfitabilityConfig`        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/fusion_profitability.h:19`   | `FusionProfitabilityModel`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/fusion_profitability.h:36`   | `FusionRecommendation`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/fusion_profitability.h:73`   | `FusionRecommendationEngine`       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/kernel_fusion_analyzer.h:16` | `Operation`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/kernel_fusion_analyzer.h:28` | `FusionPattern`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/kernel_fusion_analyzer.h:35` | `FusionOpportunity`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/fusion/kernel_fusion_analyzer.h:56` | `KernelFusionAnalyzer`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/kernel_profiler.h:13`               | `KernelRecord`                     | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/kernel_profiler.h:15`               | `KernelProfiler`                   | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/kernel_profiler.h:57`               | `ScopedKernelProfile`              | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/kernel_profiler.h:78`               | `OccupancyCalculator`              | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/memory_metrics.h:16`                | `MemoryMetrics`                    | modelled (bounded subset)                            | metrics_health (bounded snapshot arithmetic)                        |
| `include/cuda/performance/metric_aggregators.h:12`            | `AggregatedMetric`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/metric_aggregators.h:21`            | `ArithmeticIntensityAggregator`    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/metric_aggregators.h:35`            | `FLOPsAggregator`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/metric_aggregators.h:75`            | `BandwidthAggregator`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/metric_aggregators.h:111`           | `MetricAggregatorPipeline`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/nvblox_metrics.h:15`                | `KernelMetrics`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/nvblox_metrics.h:31`                | `MetricSample`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/nvblox_metrics.h:36`                | `NVBloxMetricsCollector`           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/performance/profiler.h:12`                      | `Profiler`                         | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/profiler.h:14`                      | `ScopedTimer`                      | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/profiler.h:40`                      | `KernelMetrics`                    | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/profiler.h:47`                      | `CollectiveMetrics`                | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/profiler.h:77`                      | `ActiveTimer`                      | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/performance/profiler.h:85`                      | `MemoryBandwidthTracker`           | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `include/cuda/pipeline/activation_buffer.h:36`                | `ActivationBuffer`                 | partial (same module, class not separately modelled) | pipeline                                                            |
| `include/cuda/pipeline/p2p_primitives.h:34`                   | `P2PSendRecv`                      | partial (same module, class not separately modelled) | pipeline                                                            |
| `include/cuda/pipeline/pipeline_comm.h:32`                    | `PipelineCommunicators`            | partial (same module, class not separately modelled) | pipeline                                                            |
| `include/cuda/pipeline/pipeline_scheduler.h:53`               | `PipelineScheduler`                | modelled (bounded subset)                            | pipeline (bounded model)                                            |
| `include/cuda/pipeline/stage_balance.h:52`                    | `StageBalanceValidator`            | partial (same module, class not separately modelled) | pipeline                                                            |
| `include/cuda/preemption/preemption_handler.h:15`             | `ShutdownConfig`                   | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:40`             | `SignalHandler`                    | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:53`             | `HandlerState`                     | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:68`             | `Impl`                             | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:72`             | `ShutdownCoordinator`              | modelled (bounded subset)                            | preemption (bounded model)                                          |
| `include/cuda/preemption/preemption_handler.h:121`            | `ResumeValidator`                  | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:133`            | `ValidationResult`                 | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:158`            | `RecoveryResult`                   | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:177`            | `PreemptionManager`                | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/preemption/preemption_handler.h:201`            | `Status`                           | partial (same module, class not separately modelled) | preemption                                                          |
| `include/cuda/production/algo_wrapper.h:15`                   | `GraphReduceWrapper`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/algo_wrapper.h:45`                   | `GraphScanWrapper`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/algo_wrapper.h:79`                   | `GraphSortWrapper`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/algo_wrapper.h:111`                  | `GraphAlgoContext`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/algo_wrapper.h:141`                  | `AlgoEntry`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/async_error_tracker.h:15`            | `AsyncError`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/async_error_tracker.h:23`            | `AsyncErrorTracker`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/async_error_tracker.h:48`            | `ScopedErrorTracking`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/error_injection.h:25`                | `ErrorInjector`                    | not modelled                                         | injector raw/history rows removed (AUDIT_4 P-01)                    |
| `include/cuda/production/error_injection.h:48`                | `InjectionConfig`                  | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/production/error_injection.h:65`                | `ScopedErrorInjection`             | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/production/error_injection.h:83`                | `MemoryPressureTest`               | not modelled                                         | only arithmetic CAS formula remains, no transition                  |
| `include/cuda/production/error_injection.h:99`                | `StressTestConfig`                 | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/production/graph_executor.h:17`                 | `GraphNode`                        | partial (same module, class not separately modelled) | graph_executor                                                      |
| `include/cuda/production/graph_executor.h:32`                 | `ParameterNode`                    | partial (same module, class not separately modelled) | graph_executor                                                      |
| `include/cuda/production/graph_executor.h:44`                 | `GraphExecutor`                    | modelled (bounded subset)                            | graph_executor (bounded model)                                      |
| `include/cuda/production/graph_executor.h:98`                 | `ScopedCapture`                    | partial (same module, class not separately modelled) | graph_executor                                                      |
| `include/cuda/production/health_metrics.h:10`                 | `HealthMetrics`                    | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/production/health_metrics.h:27`                 | `MemorySnapshot`                   | partial (same module, class not separately modelled) | production_async                                                    |
| `include/cuda/production/health_metrics.h:41`                 | `HealthMonitor`                    | not modelled                                         | health history removed; only arithmetic formula remains             |
| `include/cuda/production/l2_persistence.h:18`                 | `L2PersistenceManager`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/l2_persistence.h:62`                 | `ScopedL2Persistence`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/memory_node.h:20`                    | `MemoryNode`                       | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/production/memory_node.h:41`                    | `GraphMemoryManager`               | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/production/memory_node.h:79`                    | `Allocation`                       | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/production/memory_node.h:91`                    | `ScopedGraphBuffer`                | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `include/cuda/production/priority_stream.h:21`                | `PriorityStream`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/production/priority_stream.h:51`                | `PriorityStreamPool`               | modelled (bounded subset)                            | cublas_priority (bounded pool-count model)                          |
| `include/cuda/quantize/benchmark.hpp:39`                      | `BenchmarkResult`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/benchmark.hpp:62`                      | `QuantizationBenchmark`            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/benchmark.hpp:64`                      | `Config`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/calibrator.hpp:39`                     | `CalibrationResult`                | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/calibrator.hpp:79`                     | `Calibrator`                       | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/calibrator.hpp:91`                     | `MinMaxCalibrator`                 | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/calibrator.hpp:111`                    | `HistogramCalibrator`              | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/calibrator.hpp:137`                    | `MSECalibrator`                    | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/calibrator.hpp:156`                    | `PerChannelCalibrator`             | partial (same module, class not separately modelled) | calibrator                                                          |
| `include/cuda/quantize/fp8_gemm.hpp:28`                       | `FP8GEMM`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/fp8_gemm.hpp:34`                       | `Config`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/fp8_gemm.hpp:77`                       | `FP8E5M2GEMM`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/fp8_types.hpp:41`                      | `FP8E4M3`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/fp8_types.hpp:193`                     | `FP8E5M2`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/fp8_types.hpp:325`                     | `is_fp8_type`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/int8_kernels.hpp:28`                   | `QuantizationParams`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:33`                            | `LayerConfig`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:46`                            | `FakeQuantize`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:48`                            | `Config`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:85`                            | `AMPManager`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:131`                           | `SensitivityAnalyzer`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/qat.hpp:133`                           | `LayerSensitivity`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/quantize_ops.hpp:41`                   | `QuantizedMatmul`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/quantize_tensor.hpp:54`                | `QuantizationMetadata`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/quantize_tensor.hpp:73`                | `alignas`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/quantize/quantize_tensor.hpp:132`               | `QuantizedTensor`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/bvh.h:25`                              | `BVHNode`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/bvh.h:70`                              | `BVHBuildOptions`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/bvh.h:111`                             | `BVHStats`                         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/bvh.h:118`                             | `BVHTraversalResult`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:10`                       | `Vec3`                             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:40`                       | `Ray`                              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:59`                       | `AABB`                             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:92`                       | `BoxHit`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:186`                      | `Sphere`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:200`                      | `SphereHit`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/raytrace/primitives.h:269`                      | `IntersectionStats`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/signal/signal_processing.h:26`                  | `ConvolutionResult`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/signal/signal_processing.h:31`                  | `WaveletResult`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/signal/signal_processing.h:36`                  | `FIRFilterResult`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/cusparse_context.hpp:52`                 | `CusparseContext`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/hyb_matrix.hpp:36`                       | `SparseMatrixHYB`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:57`                           | `SolverResult`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:74`                           | `SolverConfig`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:137`                          | `KrylovSolver`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:155`                          | `ConjugateGradient`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:290`                          | `GMRES`                            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:532`                          | `GMRESGPU`                         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/krylov.hpp:757`                          | `BiCGSTAB`                         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/matrix.hpp:64`                           | `SparseMatrix`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/matrix.hpp:391`                          | `SparseMatrixCSR`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/nvtx_sparse.hpp:38`                      | `ScopedRange`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/preconditioner.hpp:43`                   | `PreconditionerError`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/preconditioner.hpp:60`                   | `Preconditioner`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/preconditioner.hpp:72`                   | `JacobiPreconditioner`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/preconditioner.hpp:169`                  | `ILUPreconditioner`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/reordering.hpp:42`                       | `ReorderingError`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/reordering.hpp:54`                       | `ReorderingResult`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/reordering.hpp:91`                       | `RCMReorderer`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:69`                         | `DevicePeaks`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:142`                        | `RooflineMetrics`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:167`                        | `RooflineAnalyzer`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:230`                        | `ClassificationConfidence`         | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:354`                        | `KernelMetrics`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:363`                        | `ScopedTimer`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/roofline.hpp:415`                        | `RooflineAnalysis`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/solver_workspace.hpp:38`                 | `SolverWorkspace`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/sparse_matrix.hpp:157`                   | `SparseMatrixCSC`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/sparse_matrix.hpp:288`                   | `SparseMatrixELL`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/sparse_matrix.hpp:377`                   | `SparseMatrixSELL`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/sparse_matrix.hpp:567`                   | `SparseMatrix`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/sparse/sparse_ops.hpp:90`                       | `SparseOps`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/stream/event.h:20`                              | `Event`                            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/stream/stream.h:27`                             | `Stream`                           | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/testing/boundary_testing.h:27`                  | `BoundaryCondition`                | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/boundary_testing.h:35`                  | `BoundaryConditionTest`            | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/boundary_testing.h:51`                  | `TestResult`                       | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/fp_determinism.h:15`                    | `FPDeterminismControl`             | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/fp_determinism.h:49`                    | `DeterminismResult`                | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/fp_determinism.h:78`                    | `ScopedDeterminism`                | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/integration.h:9`                        | `IntegrationTestCase`              | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/integration.h:16`                       | `IntegrationTestRunner`            | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/integration.h:23`                       | `TestResult`                       | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/integration.h:40`                       | `E2ERobustnessProfileResult`       | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/integration.h:50`                       | `MemorySafetyValidationResult`     | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/layer_error_injection.h:21`             | `LayerAwareErrorInjector`          | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/layer_error_injection.h:45`             | `LayerStats`                       | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/layer_error_injection.h:80`             | `ScopedLayerErrorInjection`        | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/memory_safety.h:19`                     | `MemorySafetyValidator`            | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/memory_safety.h:62`                     | `ValidationResult`                 | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/memory_safety.h:90`                     | `MemoryPoisonGuard`                | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/test_isolation.h:9`                     | `TestIsolationContext`             | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/test_isolation.h:27`                    | `ScopedTestIsolation`              | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/testing/test_isolation.h:90`                    | `CUDAContextGuard`                 | not modelled                                         | test scaffolding, not a product invariant                           |
| `include/cuda/tools/bank_conflict_analyzer.h:11`              | `BankConflictConfig`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/tools/bank_conflict_analyzer.h:18`              | `BankConflictResult`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/tools/bank_conflict_analyzer.h:31`              | `SharedMemoryAnalyzer`             | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/tools/timeline_visualizer.h:11`                 | `KernelEvent`                      | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/tools/timeline_visualizer.h:20`                 | `TimelineVisualizer`               | modelled (bounded subset)                            | mesh_timeline (bounded model)                                       |
| `include/cuda/tools/timeline_visualizer.h:38`                 | `TraceEvent`                       | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/tools/timeline_visualizer.h:61`                 | `BandwidthAnalyzer`                | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/tools/timeline_visualizer.h:67`                 | `BandwidthStats`                   | partial (same module, class not separately modelled) | mesh_timeline                                                       |
| `include/cuda/topology/topology_map.h:45`                     | `NicInfo`                          | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:54`                     | `TopologyMap`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:68`                     | `CommunicatorConfig`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:75`                     | `TopologyDetector`                 | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:88`                     | `NcclTopologyContext`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:107`                    | `AlgorithmConfig`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:114`                    | `CollectiveSelector`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:127`                    | `CollectiveProfiler`               | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `include/cuda/topology/topology_map.h:129`                    | `BenchmarkResult`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/algo/flash_attention.cpp:50`                             | `AttentionGeometry`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/algo/reduce.cu:29`                                  | `ReduceWorkspace`                  | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/checkpoint/checkpoint_manager.cpp:20`               | `FileStorageBackend`               | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/checkpoint/checkpoint_manager.cpp:148`              | `CheckpointManager`                | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/comm/comm_error_recovery.cpp:18`                    | `HealthMonitor`                    | not modelled                                         | real collective/communicator state, not modelled                    |
| `src/cuda/comm/comm_error_recovery.cpp:29`                    | `CommState`                        | not modelled                                         | real collective/communicator state, not modelled                    |
| `src/cuda/comm/comm_error_recovery.cpp:329`                   | `CommErrorRecovery`                | not modelled                                         | real collective/communicator state, not modelled                    |
| `src/cuda/distributed/matmul.cu:76`                           | `CublasHandleCache`                | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/distributed/matmul.cu:139`                          | `CublasCacheRegistration`          | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/linalg/linalg.cu:91`                                | `SymEigen`                         | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/memory/streaming_cache_manager.cpp:109`             | `Candidate`                        | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/memory_error/memory_error_handler.cpp:14`           | `DeviceHealthMonitor`              | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/memory_error/memory_error_handler.cpp:216`          | `MemoryErrorHandler`               | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/memory_error/memory_error_handler.cpp:444`          | `DegradationManager`               | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/nccl/nccl_context.cpp:105`                          | `NcclContextRegistration`          | not modelled                                         | real collective/communicator state, not modelled                    |
| `src/cuda/nccl/nccl_validation.cpp:101`                       | `statfs`                           | not modelled                                         | real collective/communicator state, not modelled                    |
| `src/cuda/neural/checkpoint_io.h:70`                          | `Writer`                           | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/neural/checkpoint_io.h:109`                         | `Reader`                           | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/neural/checkpoint_io.h:171`                         | `AdamWMomentRecord`                | not modelled                                         | allocator/IO/ownership state without a dedicated bounded model      |
| `src/cuda/neural/matmul.cu:31`                                | `StreamRestore`                    | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/neural/tensor_parallel_layers.cpp:62`               | `StreamGuard`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/neural/tensor_parallel_matmul.cpp:63`               | `StreamGuard`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/performance/nvblox_metrics.cpp:58`                  | `EventPair`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/performance/profiler.cpp:84`                        | `PendingEvents`                    | not modelled                                         | CUDA driver/profiling state, not modelled                           |
| `src/cuda/preemption/preemption_handler.cpp:58`               | `SignalHandler`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/preemption/preemption_handler.cpp:225`              | `sigaction`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/preemption/preemption_handler.cpp:292`              | `ShutdownCoordinator`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/preemption/preemption_handler.cpp:554`              | `ResumeValidator`                  | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/preemption/preemption_handler.cpp:679`              | `PreemptionManager`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:32`                          | `DeviceBufferGuard`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:107`                         | `DataGuard`                        | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:118`                         | `QuantizedGuard`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:181`                         | `OutputGuard`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:266`                         | `DeviceGuard`                      | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:519`                         | `ThroughputResources`              | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/quantize/benchmark.cpp:593`                         | `PrecisionCase`                    | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/raytrace/bvh.cu:13`                                 | `SAHBin`                           | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/raytrace/bvh.cu:18`                                 | `SAHPartition`                     | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/sparse/sparse_ops.cu:19`                            | `CusparseTraits`                   | not modelled                                         | GPU kernel/driver semantics outside the Z3 fragment                 |
| `src/cuda/tools/tools.cpp:147`                                | `PendingStart`                     | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/tools/tools.cpp:156`                                | `PendingEnd`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/tools/tools.cpp:214`                                | `EventPairGuard`                   | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/cuda/topology/topology_map.cpp:472`                      | `EventGuard`                       | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/main.cpp:11`                                             | `Timer`                            | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/observability/bandwidth_tracker.cpp:20`                  | `TransferResources`                | not modelled                                         | no dedicated model; POD/utility or requires driver/thread semantics |
| `src/testing/integration.cpp:127`                             | `AlgorithmValidation`              | not modelled                                         | test scaffolding, not a product invariant                           |
| `src/testing/test_isolation.cpp:49`                           | `CUDATestIsolationContext`         | not modelled                                         | test scaffolding, not a product invariant                           |
| `src/testing/test_isolation.cpp:104`                          | `SingletonRegistrations`           | not modelled                                         | test scaffolding, not a product invariant                           |

## Round 26 additions (removed in Round 30)

BeamSearch stopping/counts and TopK/TopP bounds briefly had bounded models in
`beam_sampling.py` (8 checks). The Round 30 audit found every row was
definitional, so the module was deleted rather than relabelled; BeamSearchManager,
TopKSampler and TopPSampler are back to not modelled.

## Round 24 additions

MemoryOptimizer GradientAccumulator and CheckpointCompressor now have bounded transition models in `memory_opt.py` (9 checks). The constructor guard is a transition path; the historical step-change reset is a concrete 4-add trace; no data-loader/tokenizer source exists in this tree.

## Round 23 additions

MultiNodeContext config/failure cleanup and StreamingCacheManager prefetch queue now have bounded models in `multinode_cache.py` (9 checks). Model-level: duplicate prefetch sequence ids are not coalesced and the pending queue is unbounded; historical zero local_size SIGFPE is replayed.

## Round 20 additions

Memory metrics snapshots and DeviceHealthMonitor threshold transitions now have bounded models in `metrics_health.py` (8 checks). Zero-total division is documented only as an arithmetic limitation; historical inverted thresholds (`f41524d`) are a transition trace.

## Round 19 additions

CublasContext handle ownership and PriorityStreamPool lifecycle now have bounded models in `cublas_priority.py` (7 checks). No workspace API exists in the cuBLAS wrapper; the model covers handle ownership only. PriorityStreamPool counts/cleanup are modeled, not real CUDA stream priority or synchronization.

## Round 18 additions

MemoryPool defragmentation and DeviceMesh init lifecycle now have bounded models in `memory_defrag_mesh.py` (8 checks). The defrag old-loop counterexample is historical (`eb4937c`/`19f0481`). DeviceMesh has no stream/event creation API, so stream/event pairing remains **not modelled**; only CAS initialization/fallback are covered.

## Round 26 audit remediation

The independent audit in `AUDIT.md` found these model-level issues; all are addressed:

- `kv_cache`: pre-`8704f06` fork-free/prefix-off double-free are relabelled historical; a current prefix-off double free witness was added.
- `fp8`: E5M2 subnormal decode/encode are historical (pre-`a9999f2`); the current decoder has its subnormal branch; specials are checked as FP inf/NaN, not a table against itself.
- `graph_executor`: model aligned with fixed source `f37d3cc`; end-capture clears `instantiated`; a pre-fix recapture/launch trace and sanity mutant are retained.
- `preemption`: the vacuous "no stuck round" claim was removed; the bounded progress witness remains through explicit worker steps.
- `memory_opt` and `metrics_health`: rewritten as transition systems; the raw tautologies are gone.
- `pipeline`: StageBalance old mean corrected to 6.667 ms for the three-slot scenario; the literal negative-stage counterexample was removed.
- `memory_pool`: caller-size result is explicitly labelled Int -8 vs C++ `size_t` wrap.
- README counts/table now match `verify.py`.

## Round 27 follow-up audit remediation

`AUDIT_FOLLOWUP.md` N-01..N-09 are addressed:

- memory_opt: reset step is 0; signed values/steps are accepted; readiness runs `check_ready` at max_steps=2; codec has no `compressed<=input` bound; refusal leaves the ratio unchanged and is witnessed; constructor failure is an explicit error transition, not a guard query.
- metrics_health: defaults 0.9/0.95; failed get_metrics is a throwing/error transition with no snapshot return; invalid thresholds are an error transition keeping the prior defaults, not a guard query.
- pipeline: ActivationBuffer has allocation-success and pong-failure transitions; the old_leak failure is a transition, not an initial state.
- fp8: docstring/README describe current E5M2 branches; unmodelled E4M3 carry/subnormal encoder history is no longer claimed.
- README/COVERAGE counts regenerated to 465/273/83/76/33.

## Round 29 AUDIT_2 remediation

High-risk fake-proof rows were removed or rewritten:

- retry: vacuous liveness row removed; literal `calculate_backoff(0)`/rejection rows removed; no liveness claim.
- checkpoint: arithmetic/definitional rows and literal history replaced by a byte-offset decoder transition system (5 checks: one bounds proof, four error/empty witnesses).
- fft_activation: tautological mapping/zero/alpha rows replaced by plan-creation and launch transitions (4 checks); unbounded-Int overflow row removed and documented as a limitation.
- streaming_cache: old weighted branch now frees `freed_blocks`, not the whole pool; queue identities are labelled abstract ghost bookkeeping; weighted witness added.
- timeout/ownership: negative timeout, cancellation, empty release, count-0 constructor and reset-from-live/arbitrary-pointer paths are explicit README limitations; qualifying proof names added.
- comm_recovery/int8_quant: historical literal rows removed; comm delay and INT8 formula rows are classified as arithmetic constraints, not source proofs.
- Counts after that round: 446 checks, 251 proofs, 73 counterexamples, 80 witnesses/reachability, 9 arithmetic constraints, 33 sanity. Superseded by the Round 30 counts below.

## Round 30 AUDIT_3 remediation

- pool_lifecycle: fixed defragment now tracks `high_water`, sets `size=real=high_water`, resets high, recomputes total; idle witness expects 1000, not BLOCK_SIZE. Historical buggy variant remains separate.
- beam_sampling: removed entirely; all rows were definitional. Its 3 classes are back to not modelled.
- calibrator: histogram/inner raw contradictions and all five literal histories removed; four formula rows remain as arithmetic.
- memory_defrag_mesh: defrag raw rows removed; only DeviceMesh init transitions remain (4 checks).
- observability: untimed/DDR definitional proofs and historical literals removed; kernel-stats transition proof/witness plus two formula rows remain.
- autotuner: SENTINEL is exact FLT_MAX; zero-measurement/duplicate/malformed-cache literals removed.
- Counts: 419 checks, 232 proofs, 59 counterexamples, 80 witnesses, 15 arithmetic, 33 sanity, 44 components; 34 modules.

## Round 31 AUDIT_4 remediation

- cublas_priority: pool capacity is per priority (each 8, total 24); per-pool proof and 24-stream witness added; duplicate-release literal removed.
- mesh_timeline: five raw peer-matrix rows removed; DeviceMesh init remains in memory_defrag_mesh; TimelineVisualizer rows retained.
- multinode_cache: sync/threshold/clamp/duplicate/zero-local rows removed; node init/failure/retry transitions retained.
- nccl_importance: four ordering definition rows removed; NcclContext transitions retained.
- nccl_topology: selection/NIC/communicator raw/formula rows removed; NcclGroup transitions retained.
- production_async: injector/health raw/history rows removed; two health/pressure formulas and PinnedMemory retained.
- optimizer/graph/ring_attention: literal/raw history and PageRank rows removed; transition cores retained.
- Counts: 374 checks, 202 proofs, 41 counterexamples, 80 witnesses, 18 arithmetic, 33 sanity; 41 components, 34 modules; candidates 31 modelled + 122 partial + 360 not modelled.

## Highest-value next candidates

1. `NcclContext` live communicator state: init failure cleanup, broken rebuild, rank fallback. Current `nccl_importance` covers flags/rank only, not NCCL handles.
2. `MemoryPool`/`KVCacheAllocator` allocator internals beyond the existing pool count/lifecycle models: fragmentation, defrag block state and concurrent allocate/free.
3. `StreamingCacheManager` importance path beyond ordering: prefetch queue, async eviction ratio and duplicate sequence ids under free/evict races.
4. `DeviceMesh`/`TimelineVisualizer`: stream/event creation-destroy pairing and export ordering; current models cover peer matrix and begin/end counts only.
5. `MultiNodeContext` retry/callback and thread/atomic state: requires scheduler or lock semantics outside the current finite-state fragment.

## Not claimed

- No unbounded proof, refinement proof against C++ semantics, or GPU/driver execution is claimed.
- A class listed as partial/modelled may still contain unmodelled fields, failures, concurrency or exceptional paths; see module limitations.
- Existing tests/property mutations are maintained by another agent and are not coverage evidence here.
