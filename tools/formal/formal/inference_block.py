"""Bounded model of ``cuda::inference::BlockManager`` slot/block-table accounting.

Source of truth (line numbers from the tree at verification time, HEAD 397d5ea):

* ``include/cuda/inference/block_manager.h:16-28`` -- ``Sequence`` with
  ``num_tokens``, ``max_tokens`` and ``block_table``.
* ``include/cuda/inference/block_manager.h:60-74`` -- the GPU block table is
  ``num_cpu_blocks`` slots of ``ceil(max_model_len / block_size)`` ints; a
  published table longer than its slot overwrites the next row.
* ``src/cuda/inference/block_manager.cpp:60-97`` -- ``create_sequence``:
  sizes and allocates the whole table from ``max_tokens``; allocates KV blocks
  before committing to the maps; reuses a freed ``free_indices_`` slot first,
  otherwise takes ``num_allocated_sequences_``.
* ``src/cuda/inference/block_manager.cpp:99-124`` -- ``append_tokens``: throws
  when ``num_tokens + n > max_tokens``; grows the table only when the block
  count rises (never in the normal create-from-``max_tokens`` lifecycle).
* ``src/cuda/inference/block_manager.cpp:144-163`` -- ``free_sequence`` pushes
  the slot into ``free_indices_``, frees the KV blocks and erases both maps.
  Commit ``db6f447`` documents the old ever-increasing index / decrement bug
  that double-booked a slot.
* ``src/cuda/inference/block_manager.cpp:246-285`` -- ``update_block_table_gpu``:
  rejects a table longer than the slot at publication; commit ``bdacdeb``
  documents the old copy that silently overwrote the next row.

Abstraction: two block-table slots, three sequence ids, 4 KV blocks,
``block_size = 16`` tokens, ``max_model_len = 32`` tokens (a slot holds two
blocks). Creating a sequence allocates ``ceil(max_tokens / 16)`` KV blocks and a
table of the same length; appending within ``max_tokens`` does not grow the
table. The fresh-slot/free-pool choice is modelled as "any slot in the free
pool, otherwise the next fresh slot"; the code picks ``free_indices_.back()``
(LIFO), which the safety invariants do not depend on. KV allocation failure is
not modelled as a transition; a create whose blocks do not fit the pool is
simply disabled (the real call throws and rolls back).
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

DESCRIPTION = "inference/BlockManager"
SEQ_SLOTS = 3
NUM_SLOTS = 2
KV_POOL = 4
BLOCK_TOKENS = 16
SLOT_CAP = 2  # max_model_len 32 / block_size 16
PROOF_DEPTH = 6

LAST_NONE = 0
LAST_CREATE = 1
LAST_FREE = 2
LAST_APPEND = 3
LAST_FORWARD = 4

Variant = Literal["fixed", "old_slots", "old_forward"]


def field_at(state: State, field: str, index: Any) -> Any:
    return z3.If(
        index == 0,
        state[f"{field}0"],
        z3.If(index == 1, state[f"{field}1"], state[f"{field}2"]),
    )


def blocks_for(tokens: Any) -> Any:
    return (tokens + (BLOCK_TOKENS - 1)) / BLOCK_TOKENS


def live_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"exists{seq}"], z3.IntVal(1), z3.IntVal(0)) for seq in range(SEQ_SLOTS)])


def kv_used(state: State) -> Any:
    return z3.Sum([z3.If(state[f"exists{seq}"], state[f"kv_blocks{seq}"], z3.IntVal(0)) for seq in range(SEQ_SLOTS)])


def kv_blocks_at(state: State, seq: Any) -> Any:
    return field_at(state, "kv_blocks", seq)


def seq_successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_kv_free": state["kv_free"],
        "prev_next_fresh": state["next_fresh"],
    }
    return system.updated(state, **{**ghosts, **updates})


def build_system(variant: Variant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"block_manager[{variant}]",
        init={
            "exists0": z3.BoolVal(False),
            "exists1": z3.BoolVal(False),
            "exists2": z3.BoolVal(False),
            "slot0": z3.IntVal(-1),
            "slot1": z3.IntVal(-1),
            "slot2": z3.IntVal(-1),
            "num_tokens0": z3.IntVal(0),
            "num_tokens1": z3.IntVal(0),
            "num_tokens2": z3.IntVal(0),
            "max_tokens0": z3.IntVal(0),
            "max_tokens1": z3.IntVal(0),
            "max_tokens2": z3.IntVal(0),
            "table0": z3.IntVal(0),
            "table1": z3.IntVal(0),
            "table2": z3.IntVal(0),
            "kv_blocks0": z3.IntVal(0),
            "kv_blocks1": z3.IntVal(0),
            "kv_blocks2": z3.IntVal(0),
            "slot_free0": z3.BoolVal(False),
            "slot_free1": z3.BoolVal(False),
            "next_fresh": z3.IntVal(0),
            "kv_free": z3.IntVal(KV_POOL),
            "last": z3.IntVal(LAST_NONE),
            "last_seq": z3.IntVal(-1),
            "last_blocks": z3.IntVal(0),
            "last_total": z3.IntVal(0),
            "prev_kv_free": z3.IntVal(KV_POOL),
            "prev_next_fresh": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return seq_successor(system, state, **updates)

    def slot_free_at(state: State, slot: Any) -> Any:
        return z3.If(slot == 0, state["slot_free0"], z3.If(slot == 1, state["slot_free1"], z3.BoolVal(False)))

    def no_live_owner(state: State, slot: Any) -> Any:
        return z3.And(*[z3.Implies(state[f"exists{seq}"], state[f"slot{seq}"] != slot) for seq in range(SEQ_SLOTS)])

    def create(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        slot = params["slot"]
        max_tokens = params["max_tokens"]
        blocks = blocks_for(max_tokens)
        has_free = z3.Or(state["slot_free0"], state["slot_free1"])
        fresh_choice = z3.And(z3.Not(has_free), slot == state["next_fresh"], state["next_fresh"] < NUM_SLOTS)
        updates: dict[str, Any] = {
            "kv_free": state["kv_free"] - blocks,
            "last": z3.IntVal(LAST_CREATE),
            "last_seq": seq,
            "last_blocks": blocks,
            "last_total": z3.IntVal(0),
        }
        updates["exists0"] = z3.If(seq == 0, z3.BoolVal(True), state["exists0"])
        updates["exists1"] = z3.If(seq == 1, z3.BoolVal(True), state["exists1"])
        updates["exists2"] = z3.If(seq == 2, z3.BoolVal(True), state["exists2"])
        for seq_slot in range(SEQ_SLOTS):
            selected = seq == seq_slot
            updates[f"slot{seq_slot}"] = z3.If(selected, slot, state[f"slot{seq_slot}"])
            updates[f"num_tokens{seq_slot}"] = z3.If(selected, z3.IntVal(0), state[f"num_tokens{seq_slot}"])
            updates[f"max_tokens{seq_slot}"] = z3.If(selected, max_tokens, state[f"max_tokens{seq_slot}"])
            updates[f"table{seq_slot}"] = z3.If(selected, blocks, state[f"table{seq_slot}"])
            updates[f"kv_blocks{seq_slot}"] = z3.If(selected, blocks, state[f"kv_blocks{seq_slot}"])
        if variant == "old_slots":
            updates["next_fresh"] = state["next_fresh"] + 1
        else:
            updates["next_fresh"] = z3.If(fresh_choice, state["next_fresh"] + 1, state["next_fresh"])
            updates["slot_free0"] = z3.If(
                z3.And(z3.Not(fresh_choice), slot == 0),
                z3.BoolVal(False),
                state["slot_free0"],
            )
            updates["slot_free1"] = z3.If(
                z3.And(z3.Not(fresh_choice), slot == 1),
                z3.BoolVal(False),
                state["slot_free1"],
            )
        return successor(state, **updates)

    def create_guard(state: State, params: dict[str, Any]) -> Any:
        seq = params["seq"]
        slot = params["slot"]
        max_tokens = params["max_tokens"]
        blocks = blocks_for(max_tokens)
        basic = z3.And(
            seq >= 0,
            seq < SEQ_SLOTS,
            z3.Not(field_at(state, "exists", seq)),
            max_tokens >= 0,
            blocks <= KV_POOL,
            blocks <= state["kv_free"],
            slot >= 0,
            slot < NUM_SLOTS,
        )
        if variant == "old_slots":
            slot_ok = z3.And(slot == state["next_fresh"], state["next_fresh"] < NUM_SLOTS)
        else:
            has_free = z3.Or(state["slot_free0"], state["slot_free1"])
            # The code uses the free pool when non-empty, otherwise the fresh
            # monotonic index; the two branches are mutually exclusive.
            slot_ok = z3.Or(
                z3.And(
                    has_free,
                    z3.Or(
                        z3.And(slot == 0, state["slot_free0"]),
                        z3.And(slot == 1, state["slot_free1"]),
                    ),
                ),
                z3.And(
                    z3.Not(has_free),
                    slot == state["next_fresh"],
                    state["next_fresh"] < NUM_SLOTS,
                ),
            )
        return z3.And(basic, slot_ok)

    def free_sequence(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        old_slot = field_at(state, "slot", seq)
        freed_blocks = field_at(state, "kv_blocks", seq)
        updates: dict[str, Any] = {
            "exists0": z3.If(seq == 0, z3.BoolVal(False), state["exists0"]),
            "exists1": z3.If(seq == 1, z3.BoolVal(False), state["exists1"]),
            "exists2": z3.If(seq == 2, z3.BoolVal(False), state["exists2"]),
            "kv_free": state["kv_free"] + freed_blocks,
            "last": z3.IntVal(LAST_FREE),
            "last_seq": seq,
            "last_blocks": freed_blocks,
            "last_total": z3.IntVal(0),
        }
        for seq_slot in range(SEQ_SLOTS):
            selected = seq == seq_slot
            updates[f"slot{seq_slot}"] = z3.If(selected, z3.IntVal(-1), state[f"slot{seq_slot}"])
            updates[f"num_tokens{seq_slot}"] = z3.If(selected, z3.IntVal(0), state[f"num_tokens{seq_slot}"])
            updates[f"max_tokens{seq_slot}"] = z3.If(selected, z3.IntVal(0), state[f"max_tokens{seq_slot}"])
            updates[f"table{seq_slot}"] = z3.If(selected, z3.IntVal(0), state[f"table{seq_slot}"])
            updates[f"kv_blocks{seq_slot}"] = z3.If(selected, z3.IntVal(0), state[f"kv_blocks{seq_slot}"])
        if variant == "old_slots":
            updates["next_fresh"] = state["next_fresh"] - 1
        else:
            updates["slot_free0"] = z3.If(old_slot == 0, z3.BoolVal(True), state["slot_free0"])
            updates["slot_free1"] = z3.If(old_slot == 1, z3.BoolVal(True), state["slot_free1"])
        return successor(state, **updates)

    def append_tokens(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        count = params["n"]
        old_tokens = field_at(state, "num_tokens", seq)
        old_table = field_at(state, "table", seq)
        new_total = old_tokens + count
        needed = blocks_for(new_total)
        growth = z3.If(needed > old_table, needed - old_table, z3.IntVal(0))
        updates: dict[str, Any] = {
            "kv_free": state["kv_free"] - growth,
            "last": z3.IntVal(LAST_APPEND),
            "last_seq": seq,
            "last_blocks": growth,
            "last_total": new_total,
        }
        for seq_slot in range(SEQ_SLOTS):
            selected = seq == seq_slot
            updates[f"num_tokens{seq_slot}"] = z3.If(selected, new_total, state[f"num_tokens{seq_slot}"])
            updates[f"table{seq_slot}"] = z3.If(selected, old_table + growth, state[f"table{seq_slot}"])
            updates[f"kv_blocks{seq_slot}"] = z3.If(
                selected, state[f"kv_blocks{seq_slot}"] + growth, state[f"kv_blocks{seq_slot}"]
            )
        return successor(state, **updates)

    def append_guard(state: State, params: dict[str, Any]) -> Any:
        seq = params["seq"]
        count = params["n"]
        return z3.And(
            seq >= 0,
            seq < SEQ_SLOTS,
            field_at(state, "exists", seq),
            count >= 1,
            field_at(state, "num_tokens", seq) + count <= field_at(state, "max_tokens", seq),
            z3.If(
                blocks_for(field_at(state, "num_tokens", seq) + count) > field_at(state, "table", seq),
                blocks_for(field_at(state, "num_tokens", seq) + count) - field_at(state, "table", seq)
                <= state["kv_free"],
                z3.BoolVal(True),
            ),
        )

    def forward(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            last=z3.IntVal(LAST_FORWARD),
            last_seq=params["seq"],
            last_blocks=z3.IntVal(0),
            last_total=z3.IntVal(0),
        )

    def forward_guard(state: State, params: dict[str, Any]) -> Any:
        seq = params["seq"]
        basic = z3.And(
            seq >= 0,
            seq < SEQ_SLOTS,
            field_at(state, "exists", seq),
            field_at(state, "slot", seq) >= 0,
            field_at(state, "slot", seq) < NUM_SLOTS,
        )
        if variant == "fixed":
            return z3.And(basic, field_at(state, "table", seq) <= SLOT_CAP)
        return basic

    system.add_action(
        "create_sequence",
        create,
        guard=create_guard,
        params=(
            ("seq", z3.IntSort()),
            ("slot", z3.IntSort()),
            ("max_tokens", z3.IntSort()),
        ),
    )
    system.add_action(
        "free_sequence",
        free_sequence,
        guard=lambda state, params: z3.And(
            params["seq"] >= 0,
            params["seq"] < SEQ_SLOTS,
            field_at(state, "exists", params["seq"]),
        ),
        params=(("seq", z3.IntSort()),),
    )
    system.add_action(
        "append_tokens",
        append_tokens,
        guard=append_guard,
        params=(("seq", z3.IntSort()), ("n", z3.IntSort())),
    )
    system.add_action(
        "forward_batch",
        forward,
        guard=forward_guard,
        params=(("seq", z3.IntSort()),),
    )
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "live": live_count(state),
        "next": state["next_fresh"],
        "kv_free": state["kv_free"],
        "slot0": state["slot0"],
        "slot1": state["slot1"],
        "slot2": state["slot2"],
        "table0": state["table0"],
        "table1": state["table1"],
        "table2": state["table2"],
        "free0": state["slot_free0"],
        "free1": state["slot_free1"],
    }


def _inv_slots(state: State, _step: int) -> Any:
    clauses = []
    for first in range(SEQ_SLOTS):
        clauses.append(
            z3.Implies(
                state[f"exists{first}"],
                z3.And(state[f"slot{first}"] >= 0, state[f"slot{first}"] < NUM_SLOTS),
            )
        )
        for second in range(first + 1, SEQ_SLOTS):
            clauses.append(
                z3.Implies(
                    z3.And(state[f"exists{first}"], state[f"exists{second}"]),
                    state[f"slot{first}"] != state[f"slot{second}"],
                )
            )
    for slot in range(NUM_SLOTS):
        owner = z3.Or(*[z3.And(state[f"exists{seq}"], state[f"slot{seq}"] == slot) for seq in range(SEQ_SLOTS)])
        free = state[f"slot_free{slot}"]
        clauses.append(z3.Implies(free, z3.Not(owner)))
        clauses.append(z3.Implies(z3.And(z3.Not(owner), slot < state["next_fresh"]), free))
        clauses.append(z3.Implies(owner, slot < state["next_fresh"]))
    return z3.And(*clauses, state["next_fresh"] >= 0, state["next_fresh"] <= NUM_SLOTS)


def _inv_kv_conservation(state: State, _step: int) -> Any:
    return z3.And(
        state["kv_free"] >= 0,
        state["kv_free"] <= KV_POOL,
        state["kv_free"] + kv_used(state) == KV_POOL,
    )


def _inv_sequence_tables(state: State, _step: int) -> Any:
    clauses = []
    for seq in range(SEQ_SLOTS):
        clauses.append(
            z3.Implies(
                state[f"exists{seq}"],
                z3.And(
                    state[f"table{seq}"] == state[f"kv_blocks{seq}"],
                    state[f"table{seq}"] >= blocks_for(state[f"num_tokens{seq}"]),
                    state[f"table{seq}"] >= blocks_for(state[f"max_tokens{seq}"]),
                    state[f"table{seq}"] <= KV_POOL,
                    state[f"num_tokens{seq}"] >= 0,
                    state[f"num_tokens{seq}"] <= state[f"max_tokens{seq}"],
                    state[f"max_tokens{seq}"] >= 0,
                ),
            )
        )
        clauses.append(
            z3.Implies(
                z3.Not(state[f"exists{seq}"]),
                z3.And(
                    state[f"slot{seq}"] == -1,
                    state[f"table{seq}"] == 0,
                    state[f"kv_blocks{seq}"] == 0,
                    state[f"num_tokens{seq}"] == 0,
                ),
            )
        )
    return z3.And(*clauses)


def _inv_forward_fits(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_FORWARD,
        z3.And(
            field_at(state, "exists", state["last_seq"]),
            field_at(state, "table", state["last_seq"]) <= SLOT_CAP,
        ),
    )


def _inv_create_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_CREATE,
        z3.And(
            field_at(state, "exists", state["last_seq"]),
            state["kv_free"] == state["prev_kv_free"] - state["last_blocks"],
            field_at(state, "table", state["last_seq"]) == state["last_blocks"],
            field_at(state, "num_tokens", state["last_seq"]) == 0,
        ),
    )


def _inv_free_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_FREE,
        z3.And(
            z3.Not(field_at(state, "exists", state["last_seq"])),
            state["kv_free"] == state["prev_kv_free"] + state["last_blocks"],
        ),
    )


def _inv_append_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_APPEND,
        z3.And(
            field_at(state, "exists", state["last_seq"]),
            field_at(state, "num_tokens", state["last_seq"]) == state["last_total"],
            field_at(state, "num_tokens", state["last_seq"]) <= field_at(state, "max_tokens", state["last_seq"]),
            state["kv_free"] == state["prev_kv_free"] - state["last_blocks"],
        ),
    )


def _inv_all_freed(state: State, _step: int) -> Any:
    return z3.Implies(
        live_count(state) == 0,
        z3.And(
            state["kv_free"] == KV_POOL,
            state["next_fresh"] <= NUM_SLOTS,
        ),
    )


def _inv_old_slot_collision(state: State, _step: int) -> Any:
    return z3.Not(
        z3.And(
            state["exists1"],
            state["exists2"],
            state["slot1"] == state["slot2"],
        )
    )


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _create(seq: int, slot: int, max_tokens: int) -> tuple[str, dict[str, int]]:
    return ("create_sequence", {"seq": seq, "slot": slot, "max_tokens": max_tokens})


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_system("fixed"), PROOF_DEPTH)
    old_slots_path = symbolic_path(build_system("old_slots"), PROOF_DEPTH)
    old_forward_path = symbolic_path(build_system("old_forward"), PROOF_DEPTH)

    for name, invariant, detail in [
        ("live sequences have unique block-table slots", _inv_slots, "block_manager.cpp:60-97,144-163"),
        ("KV blocks are conserved and never negative", _inv_kv_conservation, "block_manager.cpp:225-238"),
        (
            "table length is blocks(num_tokens)..blocks(max_tokens)",
            _inv_sequence_tables,
            "block_manager.cpp:70-71,114-121",
        ),
        ("a published table fits its GPU slot", _inv_forward_fits, "block_manager.cpp:246-285"),
        ("create allocates exactly table blocks", _inv_create_step, "block_manager.cpp:60-97,225-238"),
        ("free returns exactly the sequence's blocks", _inv_free_step, "block_manager.cpp:144-163"),
        ("append stays within max_tokens", _inv_append_step, "block_manager.cpp:99-124"),
        ("freeing everything recovers the slot and KV pools", _inv_all_freed, "block_manager.cpp:144-163"),
    ]:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=display,
            )
        )

    # Historical slot-index bug db6f447: freeing decremented a counter that was
    # already in use, so the next create double-booked a slot.
    old_slot_run = concrete_path(
        build_system("old_slots"),
        [
            _create(0, 0, 16),
            _create(1, 1, 16),
            ("free_sequence", {"seq": 0}),
            _create(2, 1, 16),
        ],
    )
    results.append(
        run_check(
            old_slot_run,
            component=DESCRIPTION,
            name="historical slot bug: create reuses a live block-table slot",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_slot_run.states[-1]["exists1"] == z3.BoolVal(True),
                old_slot_run.states[-1]["exists2"] == z3.BoolVal(True),
                old_slot_run.states[-1]["slot1"] == 1,
                old_slot_run.states[-1]["slot2"] == 1,
            ),
            detail="commit db6f447: free decremented num_allocated_sequences_, the next create reused a live index",
            display=display,
            evidence=lambda model: (
                f"seq1 slot={_state_value(old_slot_run, model, -1, 'slot1')}, "
                f"seq2 slot={_state_value(old_slot_run, model, -1, 'slot2')}"
            ),
        )
    )
    results.append(
        run_check(
            old_slots_path,
            component=DESCRIPTION,
            name="sanity: old slot counter double-books an index",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_slots_path, _inv_old_slot_collision),
            detail="the unique-slot proof must reject the old index bookkeeping",
            display=display,
        )
    )

    fixed_slot_run = concrete_path(
        build_system("fixed"),
        [
            _create(0, 0, 16),
            _create(1, 1, 16),
            ("free_sequence", {"seq": 0}),
            _create(2, 0, 16),
        ],
    )
    results.append(
        run_check(
            fixed_slot_run,
            component=DESCRIPTION,
            name="fixed slot pool reuses the freed index instead of a live one",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_slot_run.states[-1]["slot2"] == 0,
                fixed_slot_run.states[-1]["slot1"] == 1,
                fixed_slot_run.states[-1]["slot_free0"] == z3.BoolVal(False),
            ),
            detail="block_manager.cpp:89-94,156-159",
            display=display,
            evidence=lambda model: (
                f"seq1 slot={_state_value(fixed_slot_run, model, -1, 'slot1')}, "
                f"seq2 slot={_state_value(fixed_slot_run, model, -1, 'slot2')}"
            ),
        )
    )

    # Historical block-table overrun bdacdeb: a 3-block table under a 2-block slot.
    old_forward_run = concrete_path(
        build_system("old_forward"),
        [_create(0, 0, 48), ("forward_batch", {"seq": 0})],
    )
    results.append(
        run_check(
            old_forward_run,
            component=DESCRIPTION,
            name="historical block-table overrun: 3-block table published into 2-block slot",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_forward_run.states[-1]["exists0"] == z3.BoolVal(True),
                old_forward_run.states[-1]["table0"] == 3,
                old_forward_run.states[-1]["last"] == LAST_FORWARD,
            ),
            detail="commit bdacdeb: the copy checked the starting slot, not the table length",
            display=display,
            evidence=lambda model: (
                f"table={_state_value(old_forward_run, model, -1, 'table0')} blocks, slot holds {SLOT_CAP}"
            ),
        )
    )
    results.append(
        run_check(
            old_forward_path,
            component=DESCRIPTION,
            name="sanity: old forward publication breaks the slot bound",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_forward_path, _inv_forward_fits),
            detail="the fixed forward-fits proof must reject the old copy guard",
            display=display,
        )
    )
    fixed_forward_run = concrete_path(
        build_system("fixed"),
        [_create(0, 0, 32), ("forward_batch", {"seq": 0})],
    )
    results.append(
        run_check(
            fixed_forward_run,
            component=DESCRIPTION,
            name="fixed publication accepts a table that fits its slot",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_forward_run.states[-1]["table0"] == SLOT_CAP,
                fixed_forward_run.states[-1]["last"] == LAST_FORWARD,
            ),
            detail="block_manager.cpp:276-280",
            display=display,
            evidence=lambda model: (
                f"table={_state_value(fixed_forward_run, model, -1, 'table0')} blocks, "
                f"last={_state_value(fixed_forward_run, model, -1, 'last')}"
            ),
        )
    )

    # Free the whole churn: slots return to the pool and the KV pool is full.
    churn = concrete_path(
        build_system("fixed"),
        [
            _create(0, 0, 32),
            _create(1, 1, 16),
            ("free_sequence", {"seq": 0}),
            ("free_sequence", {"seq": 1}),
        ],
    )
    results.append(
        run_check(
            churn,
            component=DESCRIPTION,
            name="freeing all sequences restores the slot and KV pools",
            kind="witness",
            expected="sat",
            query=z3.And(
                churn.states[-1]["kv_free"] == KV_POOL,
                live_count(churn.states[-1]) == 0,
                churn.states[-1]["slot_free0"] == z3.BoolVal(True),
                churn.states[-1]["slot_free1"] == z3.BoolVal(True),
            ),
            detail="block_manager.cpp:144-163",
            display=display,
            evidence=lambda model: (
                f"kv_free={_state_value(churn, model, -1, 'kv_free')}, "
                f"live={eval_expr(model, live_count(churn.states[-1]))}, "
                f"free0={_state_value(churn, model, -1, 'slot_free0')}, "
                f"free1={_state_value(churn, model, -1, 'slot_free1')}"
            ),
        )
    )
    return results
