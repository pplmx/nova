"""Bounded models of ``cuda::memory::StreamingCacheManager`` bookkeeping.

Source of truth (line numbers from the tree at verification time, HEAD 397d5ea):

* ``include/cuda/memory/streaming_cache_manager.h:14-20`` -- streaming config
  (prefetch cap, async eviction, eviction policy).
* ``include/cuda/memory/streaming_cache_manager.h:48-78`` -- prefetch queue,
  importance map and the eviction entry points.
* ``src/cuda/memory/streaming_cache_manager.cpp:55-71`` -- ``prefetch_async``:
  no-op when disabled; otherwise pushes one request with
  ``min(tokens/block + 1, prefetch_ahead_blocks) * block`` tokens.
* ``src/cuda/memory/streaming_cache_manager.cpp:76-140`` --
  ``evict_importance_weighted``: validates the count, ranks the sequences that
  actually hold blocks, frees whole sequences until the request is met, then
  lets the allocator's LRU evict the remainder.  Commit ``c37dbdd`` documents
  the old path that only saw explicitly weighted sequences: with no weights it
  freed nothing and reported success.
* ``src/cuda/memory/streaming_cache_manager.cpp:145-156`` --
  ``should_evict_async`` is ``enable_async_eviction && free / total < 0.1``.
* ``src/cuda/memory/streaming_cache_manager.cpp:180-200`` -- ``sync_prefetch``
  runs each queued request once and clears the whole queue;
  ``pending_prefetch_count`` is the queue size.

The eviction model is deliberately a count abstraction: it tracks the allocator's
free/allocated block totals, not sequence identities or importance ordering.  A
fixed eviction may free more than the request because whole sequences are
evicted, so the model allows any increase between ``n`` and ``total - free``; that
is the guarantee the code's caller can rely on.  The old path is represented by
"free nothing when no sequence has an explicit weight", which is the minimal
counterexample from commit ``c37dbdd``.

The queue counters ``requests/completed/pending`` are model ghost state, not
members of the source class (which only keeps ``pending_prefetch_``); they are
labelled abstract-queue bookkeeping and are not a source-queue proof.
"""

from __future__ import annotations

from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    concrete_path,
    eval_expr,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "memory/StreamingCacheManager"
TOTAL_BLOCKS = 4
PROOF_DEPTH = 5

QUEUE_LAST_NONE = 0
QUEUE_LAST_PREFETCH = 1
QUEUE_LAST_DISABLED = 2
QUEUE_LAST_SYNC = 3

EVICT_LAST_NONE = 0
EVICT_LAST_FIXED = 1
EVICT_LAST_OLD = 2

CHECK_LAST_NONE = 0
CHECK_LAST_CHECK = 1


def build_queue_system() -> TransitionSystem:
    enabled = z3.Bool("prefetch_enabled")
    system = TransitionSystem(
        name="streaming_prefetch_queue",
        init={
            "enabled": enabled,
            "pending": z3.IntVal(0),
            "completed": z3.IntVal(0),
            "requests": z3.IntVal(0),
            "last": z3.IntVal(QUEUE_LAST_NONE),
            "prev_pending": z3.IntVal(0),
            "prev_completed": z3.IntVal(0),
            "prev_requests": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_pending": state["pending"],
            "prev_completed": state["completed"],
            "prev_requests": state["requests"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def prefetch(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            pending=state["pending"] + 1,
            requests=state["requests"] + 1,
            last=z3.IntVal(QUEUE_LAST_PREFETCH),
        )

    def disabled(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(QUEUE_LAST_DISABLED))

    def sync(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            completed=state["completed"] + state["pending"],
            pending=z3.IntVal(0),
            last=z3.IntVal(QUEUE_LAST_SYNC),
        )

    system.add_action("prefetch", prefetch, guard=lambda state, _params: state["enabled"])
    system.add_action("prefetch_disabled", disabled, guard=lambda state, _params: z3.Not(state["enabled"]))
    system.add_action("sync_prefetch", sync)
    return system


def queue_display(state: State) -> dict[str, Any]:
    return {
        "pending": state["pending"],
        "completed": state["completed"],
        "requests": state["requests"],
        "enabled": state["enabled"],
    }


def _inv_queue_accounting(state: State, _step: int) -> Any:
    return z3.And(
        state["pending"] >= 0,
        state["completed"] >= 0,
        state["requests"] == state["pending"] + state["completed"],
    )


def _inv_sync_drains(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == QUEUE_LAST_SYNC,
        z3.And(
            state["pending"] == 0,
            state["completed"] == state["prev_completed"] + state["prev_pending"],
        ),
    )


def _inv_disabled_noop(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == QUEUE_LAST_DISABLED,
        z3.And(
            state["pending"] == state["prev_pending"],
            state["completed"] == state["prev_completed"],
            state["requests"] == state["prev_requests"],
        ),
    )


def build_eviction_system(variant: Literal["fixed", "old"] = "fixed") -> TransitionSystem:
    total = z3.IntVal(TOTAL_BLOCKS)
    system = TransitionSystem(
        name=f"streaming_eviction[{variant}]",
        init={
            "total": total,
            "free": z3.IntVal(0),
            "weighted": z3.Bool("has_weighted_sequence"),
            "last": z3.IntVal(EVICT_LAST_NONE),
            "last_n": z3.IntVal(0),
            "prev_free": z3.IntVal(0),
            "prev_weighted": z3.Bool("has_weighted_sequence"),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {"prev_free": state["free"], "prev_weighted": state["weighted"]}
        return system.updated(state, **{**ghosts, **updates})

    def allocate(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, free=state["free"] + params["k"], last=z3.IntVal(EVICT_LAST_NONE))

    def evict_fixed(state: State, params: dict[str, Any]) -> dict[str, Any]:
        request = params["n"]
        extra = params["extra"]
        return successor(
            state,
            free=state["free"] + request + extra,
            last=z3.IntVal(EVICT_LAST_FIXED),
            last_n=request,
        )

    def evict_old(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # Abstract old weighted path: a weighted sequence frees its own block
        # run, not the whole pool; with no scored sequence nothing is freed.
        freed = params["freed_blocks"]
        return successor(
            state,
            free=z3.If(
                state["weighted"],
                z3.If(state["free"] + freed <= state["total"], state["free"] + freed, state["total"]),
                state["free"],
            ),
            last=z3.IntVal(EVICT_LAST_OLD),
            last_n=params["n"],
        )

    system.add_action(
        "allocate",
        allocate,
        guard=lambda state, params: z3.And(
            params["k"] >= 1,
            state["free"] + params["k"] <= state["total"],
        ),
        params=(("k", z3.IntSort()),),
    )
    if variant == "fixed":
        system.add_action(
            "evict",
            evict_fixed,
            guard=lambda state, params: z3.And(
                params["n"] >= 0,
                params["extra"] >= 0,
                state["free"] + params["n"] <= state["total"],
                state["free"] + params["n"] + params["extra"] <= state["total"],
            ),
            params=(("n", z3.IntSort()), ("extra", z3.IntSort())),
        )
    else:
        system.add_action(
            "evict",
            evict_old,
            guard=lambda _state, params: z3.And(params["n"] >= 0, params["freed_blocks"] >= 0),
            params=(("n", z3.IntSort()), ("freed_blocks", z3.IntSort())),
        )
    return system


def eviction_display(state: State) -> dict[str, Any]:
    return {
        "free": state["free"],
        "total": state["total"],
        "weighted": state["weighted"],
        "requested": state["last_n"],
    }


def _inv_free_bounds(state: State, _step: int) -> Any:
    return z3.And(state["free"] >= 0, state["free"] <= state["total"])


def _inv_evict_fulfills(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == EVICT_LAST_FIXED,
        z3.And(
            state["free"] >= state["prev_free"] + state["last_n"],
            state["free"] <= state["total"],
        ),
    )


def _inv_old_evict_fulfills(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == EVICT_LAST_OLD,
        state["free"] >= state["prev_free"] + state["last_n"],
    )


def build_threshold_system() -> TransitionSystem:
    total = z3.Int("eviction_total_blocks")
    enabled = z3.Bool("async_eviction_enabled")
    system = TransitionSystem(
        name="streaming_should_evict",
        init={
            "total": total,
            "enabled": enabled,
            "free": z3.IntVal(0),
            "async": z3.BoolVal(False),
            "last": z3.IntVal(CHECK_LAST_NONE),
        },
        assumptions=(total > 0,),
    )

    def check(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            **{
                "async": z3.And(state["enabled"], z3.IntVal(10) * state["free"] < state["total"]),
                "last": z3.IntVal(CHECK_LAST_CHECK),
            },
        )

    def allocate(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # A change in free blocks invalidates the previously reported answer;
        # should_evict_async() is computed on demand, not cached.
        return system.updated(
            state,
            free=state["free"] + params["k"],
            last=z3.IntVal(CHECK_LAST_NONE),
        )

    system.add_action("check", check)
    system.add_action(
        "allocate",
        allocate,
        guard=lambda state, params: z3.And(
            params["k"] >= 1,
            state["free"] + params["k"] <= state["total"],
        ),
        params=(("k", z3.IntSort()),),
    )
    return system


def threshold_display(state: State) -> dict[str, Any]:
    return {
        "free": state["free"],
        "total": state["total"],
        "enabled": state["enabled"],
        "async": state["async"],
    }


def _inv_threshold(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == CHECK_LAST_CHECK,
        state["async"] == z3.And(state["enabled"], z3.IntVal(10) * state["free"] < state["total"]),
    )


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def checks() -> list[Check]:
    results: list[Check] = []
    queue_path = symbolic_path(build_queue_system(), PROOF_DEPTH)
    fixed_evict_path = symbolic_path(build_eviction_system("fixed"), PROOF_DEPTH)
    old_evict_path = symbolic_path(build_eviction_system("old"), PROOF_DEPTH)
    threshold_path = symbolic_path(build_threshold_system(), PROOF_DEPTH)

    results.append(
        run_check(
            queue_path,
            component=DESCRIPTION,
            name="prefetch queue: requests = pending + completed",
            kind="proof",
            expected="unsat",
            query=negated_invariant(queue_path, _inv_queue_accounting),
            detail="streaming_cache_manager.cpp:55-71,180-200",
            display=queue_display,
        )
    )
    results.append(
        run_check(
            queue_path,
            component=DESCRIPTION,
            name="prefetch queue: sync_prefetch drains every pending request",
            kind="proof",
            expected="unsat",
            query=negated_invariant(queue_path, _inv_sync_drains),
            detail="streaming_cache_manager.cpp:180-195",
            display=queue_display,
        )
    )
    results.append(
        run_check(
            queue_path,
            component=DESCRIPTION,
            name="prefetch queue: disabled prefetch is a no-op",
            kind="proof",
            expected="unsat",
            query=negated_invariant(queue_path, _inv_disabled_noop),
            detail="streaming_cache_manager.cpp:57-60",
            display=queue_display,
        )
    )
    queue_run = concrete_path(
        build_queue_system(),
        [("prefetch", {}), ("prefetch", {}), ("sync_prefetch", {})],
        extra=(z3.Bool("prefetch_enabled") == z3.BoolVal(True),),
    )
    results.append(
        run_check(
            queue_run,
            component=DESCRIPTION,
            name="queue witness: two prefetches then sync clears the queue",
            kind="witness",
            expected="sat",
            query=z3.And(
                queue_run.states[-1]["pending"] == 0,
                queue_run.states[-1]["completed"] == 2,
                queue_run.states[-1]["requests"] == 2,
            ),
            detail="streaming_cache_manager.cpp:192-194",
            display=queue_display,
            evidence=lambda model: (
                f"pending={_state_value(queue_run, model, -1, 'pending')}, "
                f"completed={_state_value(queue_run, model, -1, 'completed')}"
            ),
        )
    )

    results.append(
        run_check(
            fixed_evict_path,
            component=DESCRIPTION,
            name="eviction: fixed path frees at least the requested blocks",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_evict_path, _inv_evict_fulfills),
            detail="streaming_cache_manager.cpp:89-139",
            display=eviction_display,
        )
    )
    results.append(
        run_check(
            fixed_evict_path,
            component=DESCRIPTION,
            name="eviction: fixed path keeps free in [0, total]",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_evict_path, _inv_free_bounds),
            detail="streaming_cache_manager.cpp:125-139",
            display=eviction_display,
        )
    )
    results.append(
        run_check(
            old_evict_path,
            component=DESCRIPTION,
            name="sanity: old eviction breaks the request guarantee",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_evict_path, _inv_old_evict_fulfills),
            detail="commit c37dbdd: unweighted sequences were invisible to eviction",
            display=eviction_display,
        )
    )
    old_evict_run = concrete_path(
        build_eviction_system("old"),
        [("evict", {"n": 1, "freed_blocks": 0})],
        extra=(z3.Bool("has_weighted_sequence") == z3.BoolVal(False),),
    )
    results.append(
        run_check(
            old_evict_run,
            component=DESCRIPTION,
            name="historical eviction bug: requesting 1 block with no weights frees 0",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_evict_run.states[-1]["free"] == 0,
                old_evict_run.states[-1]["last_n"] == 1,
                old_evict_run.states[-1]["weighted"] == z3.BoolVal(False),
            ),
            detail="commit c37dbdd measured evict_importance_weighted(8) freeing nothing at 32/32 allocated",
            display=eviction_display,
            evidence=lambda model: (
                f"free={_state_value(old_evict_run, model, -1, 'free')}, "
                f"requested={_state_value(old_evict_run, model, -1, 'last_n')}, "
                f"weighted={_state_value(old_evict_run, model, -1, 'weighted')}"
            ),
        )
    )
    fixed_evict_run = concrete_path(
        build_eviction_system("fixed"),
        [("evict", {"n": 1, "extra": 2})],
    )
    results.append(
        run_check(
            fixed_evict_run,
            component=DESCRIPTION,
            name="fixed eviction witness: whole-sequence overshoot frees 3 for a 1-block request",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_evict_run.states[-1]["free"] == 3,
                fixed_evict_run.states[-1]["last_n"] == 1,
            ),
            detail="streaming_cache_manager.cpp:125-139 (whole sequences, then LRU remainder)",
            display=eviction_display,
            evidence=lambda model: (
                f"free={_state_value(fixed_evict_run, model, -1, 'free')}, "
                f"requested={_state_value(fixed_evict_run, model, -1, 'last_n')}"
            ),
        )
    )

    results.append(
        run_check(
            threshold_path,
            component=DESCRIPTION,
            name="should_evict_async matches free/total < 10%",
            kind="proof",
            expected="unsat",
            query=negated_invariant(threshold_path, _inv_threshold),
            detail="streaming_cache_manager.cpp:145-156",
            display=threshold_display,
        )
    )
    threshold_run = concrete_path(
        build_threshold_system(),
        [("check", {})],
        extra=(
            z3.Int("eviction_total_blocks") == 8,
            z3.Bool("async_eviction_enabled") == z3.BoolVal(True),
        ),
    )
    results.append(
        run_check(
            threshold_run,
            component=DESCRIPTION,
            name="threshold witness: 0/8 free requests eviction",
            kind="witness",
            expected="sat",
            query=z3.And(
                threshold_run.states[-1]["free"] == 0,
                threshold_run.states[-1]["async"] == z3.BoolVal(True),
            ),
            detail="streaming_cache_manager.cpp:150-155",
            display=threshold_display,
            evidence=lambda model: (
                f"free={_state_value(threshold_run, model, -1, 'free')}, "
                f"total={_state_value(threshold_run, model, -1, 'total')}, "
                f"async={_state_value(threshold_run, model, -1, 'async')}"
            ),
        )
    )
    weighted_run = concrete_path(
        build_eviction_system("old"),
        [("allocate", {"k": 2}), ("evict", {"n": 1, "freed_blocks": 2})],
        extra=(z3.Bool("has_weighted_sequence") == z3.BoolVal(True),),
    )
    results.append(
        run_check(
            weighted_run,
            component=DESCRIPTION,
            name="historical weighted branch frees the scored sequence only (abstract)",
            kind="witness",
            expected="sat",
            query=z3.And(
                weighted_run.states[-1]["free"] == 4,
                weighted_run.states[-1]["total"] == 4,
            ),
            detail="old ranked sequences; model frees freed_blocks, not all total blocks",
            display=eviction_display,
            evidence=lambda _model: "2 allocated + 2 scored blocks -> free 4; not all 4 merely because a weight exists",
        )
    )
    return results
