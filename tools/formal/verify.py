#!/usr/bin/env python3
"""Single entry point for the Nova implicit-invariant bounded model checks.

Run from ``tools/formal``:

    uv run python verify.py

Exit code 0 means every intended safety proof was UNSAT (within the unrolling
bound), every known counterexample was reproduced as SAT, and every deliberately
broken mutant was reported SAT (so the harness itself is not vacuous).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import z3

from formal import (
    autotuner,
    beam_sampling,
    calibrator,
    checkpoint,
    comm_recovery,
    cublas_priority,
    fft_activation,
    fp8,
    graph,
    graph_executor,
    inference_block,
    inference_scheduler,
    int8_quant,
    kv_cache,
    memory_defrag_mesh,
    memory_error,
    memory_opt,
    memory_pool,
    mesh_timeline,
    metrics_health,
    multinode_cache,
    nccl_importance,
    nccl_topology,
    observability,
    optimizer,
    ownership,
    pipeline,
    pool_lifecycle,
    preemption,
    production_async,
    retry,
    ring_attention,
    streaming_cache,
    timeline,
    timeout_ctx,
)
from formal.bmc import Check

MODULES = (
    preemption,
    retry,
    timeout_ctx,
    memory_pool,
    nccl_importance,
    kv_cache,
    inference_scheduler,
    inference_block,
    streaming_cache,
    pool_lifecycle,
    ownership,
    fft_activation,
    fp8,
    int8_quant,
    pipeline,
    nccl_topology,
    timeline,
    calibrator,
    autotuner,
    beam_sampling,
    checkpoint,
    cublas_priority,
    graph,
    comm_recovery,
    graph_executor,
    memory_defrag_mesh,
    memory_error,
    memory_opt,
    metrics_health,
    multinode_cache,
    mesh_timeline,
    optimizer,
    observability,
    ring_attention,
    production_async,
)

SHORT_COMPONENT = {
    "ShutdownCoordinator::extend_timeout": "preemption",
    "retry_executor backoff/attempts": "error/retry",
    "timeout_context/timeout_manager": "error/timeout",
    "memory/MemoryPool": "memory/pool",
    "memory/KVCacheAllocator": "memory/kvcache",
    "inference/Scheduler": "inference/sched",
    "inference/BlockManager": "inference/block",
    "memory/StreamingCacheManager": "memory/stream",
    "memory/MemoryPool lifecycle": "memory/lifecycle",
    "memory/MemoryPool move": "memory/move",
    "memory/Buffer": "memory/buffer",
    "memory/unique_ptr": "memory/unique",
    "quantize/FP8": "quantize/fp8",
    "quantize/INT8": "quantize/int8",
    "pipeline/PipelineScheduler": "pipeline",
    "distributed/NCCL+topology": "nccl/topology",
    "observability/Timeline": "observability/timeline",
    "quantize/calibrator": "quantize/calib",
    "performance/Autotuner": "autotuner",
    "checkpoint/manifest": "checkpoint",
    "graph/BFS+PageRank": "graph/bfs+pr",
    "comm/CommErrorRecovery+CIRCUIT": "comm/recovery",
    "production/GraphExecutor": "production/graph-exec",
    "memory_error/handler+health": "memory_error",
    "neural/AdamW+moments": "optimizer",
    "observability/bandwidth+kernel_stats": "observability/stats",
    "distributed/ring-attention": "distributed/ring",
    "production/error_injection+health": "production/health",
    "async/PinnedMemory": "async/pinned",
    "fft/plan-mapping": "fft/plan",
    "quantize/fp8-activation": "quantize/activation",
    "mesh/DeviceMesh+peer": "mesh/device",
    "tools/TimelineVisualizer": "tools/timeline",
    "streaming/importance-eviction": "streaming/evict",
    "nccl/context-lifecycle": "nccl/context",
    "memory/defragment": "memory/defrag",
    "mesh/init-lifecycle": "mesh/lifecycle",
    "device/CublasContext": "device/cublas",
    "production/PriorityStreamPool": "production/priority-stream",
    "memory/metrics-snapshot": "memory/metrics",
    "memory/health-thresholds": "memory/health-thresholds",
    "multinode/config-lifecycle": "multinode/config",
    "memory/prefetch-queue": "memory/prefetch",
    "memory_opt/GradientAccumulator": "memory_opt/accum",
    "memory_opt/CheckpointCompressor": "memory_opt/compression",
    "inference/BeamSearch": "inference/beam",
    "inference/TopK+TopP": "inference/sampling",
}

TRACE_KINDS = ("counterexample", "sanity")


def _short(check: Check) -> str:
    return SHORT_COMPONENT.get(check.component, check.component)


def _print_table(checks: Sequence[Check]) -> None:
    header = f"{'component':<16} {'check':<62} {'kind':<14} {'expect':<6} {'actual':<7} status"
    print(header)
    print("-" * len(header))
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(
            f"{_short(check):<16} {check.name:<62} {check.kind:<14} "
            f"{check.expected:<6} {check.verdict.status:<7} {status}"
        )


def _print_traces(checks: Sequence[Check]) -> None:
    traced = [check for check in checks if check.trace and check.kind in TRACE_KINDS]
    if not traced:
        return
    print("\nCounterexample traces (SAT models of the failed query)")
    print("=" * 78)
    for check in traced:
        print(f"\n[{_short(check)}] {check.name}")
        if check.evidence:
            print(f"  evidence: {check.evidence}")
        for line in check.trace:
            print(line)


def _print_evidence(checks: Sequence[Check]) -> None:
    lines = [check for check in checks if check.evidence and check.kind not in TRACE_KINDS]
    if not lines:
        return
    print("\nWitness evidence")
    print("=" * 78)
    for check in lines:
        print(f"[{_short(check)}] {check.name}")
        print(f"  {check.evidence}")


def _summary(checks: Sequence[Check]) -> int:
    total = len(checks)
    failed = [check for check in checks if not check.passed]
    proofs = [check for check in checks if check.kind == "proof"]
    known = [check for check in checks if check.kind == "counterexample"]
    sanity = [check for check in checks if check.kind == "sanity"]
    witnesses = [check for check in checks if check.kind in ("witness", "reachability")]
    arithmetic = [check for check in checks if check.kind == "arithmetic"]
    passed_proofs = [check for check in proofs if check.passed]
    passed_sanity = [check for check in sanity if check.passed]

    print("\nSummary")
    print("=" * 78)
    print(f"bounded proofs (UNSAT expected):        {len(passed_proofs)}/{len(proofs)} passed")
    print(f"known counterexamples reproduced (SAT): {sum(c.passed for c in known)}/{len(known)}")
    print(f"reachability / witness checks:          {sum(c.passed for c in witnesses)}/{len(witnesses)}")
    print(f"arithmetic/formula constraints:         {sum(c.passed for c in arithmetic)}/{len(arithmetic)}")
    print(f"harness sanity mutants reported SAT:    {len(passed_sanity)}/{len(sanity)}")
    print(f"total checks:                           {total - len(failed)}/{total} passed")

    if not sanity:
        print("FAIL: no sanity mutants were included; the harness could be vacuous")
        return 1
    if failed:
        print("\nFAILED checks")
        for check in failed:
            print(f"  [{_short(check)}] {check.name}: expected {check.expected}, got {check.verdict.status}")
        return 1
    print("\nResult: PASS")
    return 0


def main() -> int:
    checks: list[Check] = []
    for module in MODULES:
        checks.extend(module.checks())

    print("Nova implicit-invariant bounded model checking")
    max_depth = max(getattr(module, "PROOF_DEPTH", 0) for module in MODULES)
    components = {check.component for check in checks}
    print(
        f"z3 {z3.get_version_string()}, "
        f"{len(checks)} queries across {len(components)} real components, "
        f"bound depth <= {max_depth} steps"
    )
    print()
    _print_table(checks)
    _print_traces(checks)
    _print_evidence(checks)
    return _summary(checks)


if __name__ == "__main__":
    sys.exit(main())
