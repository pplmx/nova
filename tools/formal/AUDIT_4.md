# Fourth independent audit: the remaining ten Nova Z3 models

**Audit date:** 2026-12-13

**Base:** `74f524b` (repository HEAD while this report was written). The models audited are
`cublas_priority`, `graph`, `mesh_timeline`, `multinode_cache`, `nccl_importance`,
`nccl_topology`, `optimizer`, `production_async`, `ring_attention`, and `timeline`. Only this
file was written; no model, product code, test, README, or COVERAGE file was changed, and no
commit was made.

**Method:** read each model and its cited C++ source; checked state variables, transitions,
guards, whether UNSAT follows from the encoded state machine rather than from the query's own
definition, and whether historical rows are old-code models or literal arithmetic. Ran the
full suite, `ruff`, `ty`, and `rumdl`. No C++ build and no GPU/ctest was run.

## Summary

- Full suite: **419/419 checks, exit 0** — 232/232 proofs, 59/59 known counterexamples,
  80/80 reachability/witness checks, 15/15 arithmetic/formula constraints, 33/33 sanity
  mutants, 44 components, 34 modules.
- Tooling: `ruff check`, `ruff format --check`, and `ty check` pass; `rumdl` passes.
- Six models contain high-risk rows that **cannot be used as proofs**:
  `cublas_priority` (priority-pool capacity is wrong), `mesh_timeline` (all peer-matrix proof
  rows are raw arithmetic), `multinode_cache` (sync/threshold proofs are raw contradictions),
  `nccl_importance` (all importance-ordering proof rows are definitions),
  `nccl_topology` (selection/communicator rows are formula restatements or raw
  contradictions), and `production_async` (injection/reset/error-count proofs are raw).
- `optimizer`, `production_async`, and `ring_attention` have credible transition/arithmetic
  cores but contain literal historical rows and/or raw proof rows that should not be cited as
  source proofs. `graph` has a credible BFS model but PageRank history/literal rows.
  `timeline` is the strongest of this batch: its transition system covers begin/end/export/
  clear and its historical variants are real old-body abstractions.
- The full suite audit is now complete across all four batches (44 components, 34 modules,
  419 checks). The suite is not vacuous, but the "proof" label is not uniformly earned; see
  the global trust summary.

## Audit table

| Model              | Main claims examined                                | Model refs                          | Source refs                                                                                                     | Verdict                                                                 |
| ------------------ | --------------------------------------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `cublas_priority`  | CublasContext ownership; priority pool cap/cleanup  | `formal/cublas_priority.py:80-256`  | `include/cuda/device/cublas_context.h:17-53`; `src/cuda/production/priority_stream.cu:61-126`                   | pool cap mismatches source; historical row literal; Cublas move omitted |
| `graph`            | BFS distances/halt; PageRank options/iterations     | `formal/graph.py:100-475`           | `src/cuda/graph/bfs.cu:180-260`; `src/cuda/graph/pagerank.cu:245-317`                                           | BFS transitions credible; PageRank history/literal rows                 |
| `mesh_timeline`    | peer matrix; TimelineVisualizer counts              | `formal/mesh_timeline.py:68-217`    | `src/cuda/mesh/device_mesh.cu:78-112`; `src/observability/timeline.cpp:27-121`                                  | mesh proof rows raw; timeline counts credible                           |
| `multinode_cache`  | config lifecycle; prefetch queue                    | `formal/multinode_cache.py:80-233`  | `src/cuda/multinode/multi_node_context.cpp:87-150`; `src/cuda/memory/streaming_cache_manager.cpp:55-70,143-200` | node transition credible; cache proof rows raw/literal                  |
| `nccl_importance`  | importance ordering; NcclContext lifecycle          | `formal/nccl_importance.py:70-189`  | `src/cuda/memory/streaming_cache_manager.cpp:117-140`; `src/cuda/nccl/nccl_context.cpp`                         | importance proof rows definitions; context transitions credible         |
| `nccl_topology`    | collective selection; communicator split; NcclGroup | `formal/nccl_topology.py:175-619`   | `src/cuda/topology/topology_map.cpp:90-143,264-370`; `src/cuda/nccl/nccl_group.cpp`                             | selection/communicator rows formula/raw; group transitions credible     |
| `optimizer`        | AdamW step/capacity; copy/resume                    | `formal/optimizer.py:100-392`       | `src/cuda/neural/optimizers/optimizers.cpp:32-147`; `training.h:120-150`                                        | transitions credible; several history/raw rows                          |
| `production_async` | error injection/health; pinned memory               | `formal/production_async.py:70-280` | `src/cuda/production/error_injection.cu:10-98`; `health_metrics.cu:9-107`; `pinned_memory.h`                    | injection proof/history rows raw; pinned transitions credible           |
| `ring_attention`   | shard/grid; ring steps; normalizer                  | `formal/ring_attention.py:100-276`  | `src/cuda/distributed/ring_attention.cu:20-151`; `sequence_parallel.h:460-517`                                  | arithmetic/step core credible; historical rows literal                  |
| `timeline`         | begin/end/export/clear event counts                 | `formal/timeline.py:90-446`         | `src/observability/timeline.cpp:27-121`                                                                         | transition-based; historical variants real old-body abstractions        |

## Findings

### CublasContext / PriorityStreamPool (`cublas_priority.py`)

**C-01 (model bug, high): the priority-pool capacity is the total, but the source caps each
priority pool.** The model initializes one `capacity = 8` and stores when
`low + normal + high < capacity` (`formal/cublas_priority.py:136-165`); the proof at `:199-203`
claims `low + normal + high <= capacity`. Source `PriorityStreamPool::release` checks
`pool.size() < pool_size_ * 2` **inside the selected priority pool**
(`src/cuda/production/priority_stream.cu:76-87`), with three pools. With the default
`pool_size_=4`, each of low/normal/high can hold 8, so the source can store up to 24 streams
while the model stops at 8. The proof does not establish the source per-pool cap, and the
model's "stored streams never exceed 2*pool_size" is false if read as the source's total.
Minimal trace: release eight normal streams, eight low, eight high. Source accepts all 24
(8 per pool); model refuses after 8 total.

**C-02 (model bug/wording overclaim, medium): duplicate release is not modelled, and the
historical row is a literal.** Model `release` increments a count for every release; the
source ignores a handle already in the pool (`priority_stream.cu:69-80`). The historical
"double-release" row (`formal/cublas_priority.py:237-251`) is `old_dup == 2 && old_dup > 1`; it
does not model the old pool or the duplicate guard. The fixed pool's duplicate path is not
proved, only the capacity arithmetic.

**C-03 (bounded limitation, low): Cublas move construction/assignment is not modelled.**
`build_cublas` has only construct/destructor actions (`formal/cublas_priority.py:80-115`).
Source `CublasContext` is move-only and nulls the source in both move operations
(`include/cuda/device/cublas_context.h:20-38`). The ownership proofs cover one object's
lifetime, not the move contract. The Cublas ctor/dtor proofs are otherwise transition-based
and credible; `release` dedup and per-priority cap are the main gaps.

### Graph BFS / PageRank (`graph.py`)

**G-01 (model bug/wording overclaim, medium): the PageRank historical rows are literals, not
old-code transitions.** The `410385f` row (`formal/graph.py:371-383`) is
`1 >= 1 && 0 == 0 && 0 == 0`; `2befaba` (`:404-421`) is `1 == 1 && 1 < 50 && 0 < 1e-6`;
`7cb28e6` (`:439-452`) is `4 == 4 && 4 == 4`. None models the old delta/validation/accessor
body; source history is `src/cuda/graph/pagerank.cu:245-317`. They are numeric examples, not
historical replays. The option-validation proof (`:354-369`) is a formula restatement of
`accepted`; the "at most max_iterations" row (`:423-437`) is a branch formula. These are
arithmetic checks, not source-transition proofs.

**G-02 (bounded limitation, low): the BFS model is a four-vertex path transcript.** The
transition system (`formal/graph.py:100-230`) tracks distances/expanded/level for a fixed
0->1->2->3 path; the proofs and old-one-level counterexample (`:259-341`) are credible for
that transcript. They do not model the GPU frontier/merge kernels or arbitrary graphs; source
`bfs.cu:180-260`. The BFS rows are among the stronger fourth-batch transitions.

### Mesh / TimelineVisualizer (`mesh_timeline.py`)

**M-01 (model bug, high): all peer-matrix proof rows are raw arithmetic contradictions.**

- `peer matrix has exactly n x n entries` (`formal/mesh_timeline.py:105-116`) is
  `n >= 0 && n*n < 0`; no matrix state.
- `valid devices can access themselves` (`:117-130`) is
  `n > 0 && src >= 0 && src < n && src != src`; raw.
- `out-of-range peer queries are false` (`:131-150`) defines `peer_result` by the in-range
  condition and asserts the out-of-range case plus `peer_result != 0`; definitional.
- `single-device mesh is 1x1` (`:151-162`) is `n == 1 && n*n != 1`; raw.
- `empty mesh has no peer entries` (`:163-174`) is `n == 0 && n*n != 0`; raw.

Source `PeerCapabilityMap::initialize` builds the n x n matrix and sets self-access
(`src/cuda/mesh/device_mesh.cu:32-63`); none of these rows model it. They cannot be used as
proofs of the peer matrix. The timeline part (`build_timeline`, `:68-101`) is a transition
system; its counts are credible within the count-only abstraction, though source records
names/order/JSON that are not modelled (`src/observability/timeline.cpp:27-121`).

### MultiNode / prefetch (`multinode_cache.py`)

**N-01 (model bug/wording overclaim, high): the cache proof rows are raw or literal.**

- `sync removes every queued prefetch` (`formal/multinode_cache.py:198-211`) conjoins
  `synced == 0`, `pending > 0`, and `synced != 0`; raw contradiction.
- `async eviction triggers below 10%` (`:213-227`) defines `trigger = ratio < 0.1`, then asserts
  `trigger != (ratio < 0.1)`; definitional.
- `prefetch clamp yields 1..cap` (`:160-176`) defines `blocks = min(tokens/block+1,cap)`, then
  asserts it is outside `[1,cap]`; a formula restatement, not a queue transition.
- `model-level duplicate prefetch ids` (`:178-196`) is `dup == 2 && dup > 0`; literal.
- `historical zero local_size` (`:131-149`) is `ls == 0 && ws == 4 && 0 == 0`; literal.

The `build_nodes` transition (`:80-125`) is a small credible init/failure/shutdown state machine,
but the config validation formula (`:128-150`) is arithmetic and the source's rank/stream
failure path is not modelled. Source `multi_node_context.cpp:87-150` and
`streaming_cache_manager.cpp:55-70,143-200`.

### NCCL importance / context (`nccl_importance.py`)

**I-01 (model bug, high): the importance-ordering proofs are definitions.**

- `lowest importance then id is chosen first` (`formal/nccl_importance.py:100-115`) defines
  `a_before`, then asserts `a_before && !a_before`.
- `eviction stops only after freeing target` (`:117-130`) asserts
  `freed < target && freed >= target`.
- `equal weights keep id order` (`:132-146`) fixes `id_a=3`, `id_b=4`, and asserts
  `!id_a < id_b`; raw.
- `unweighted candidate default importance` (`:148-161`) is `w == 1 && w != 1`.

None models the comparator/loop at `src/cuda/memory/streaming_cache_manager.cpp:117-140`.
These rows cannot be used as eviction proofs. The `NcclContext` transition part
(`formal/nccl_importance.py:163-189`) is transition-based; it covers init success/failure and
shutdown flags/rank, not real NCCL communicator creation.

### NCCL topology / group (`nccl_topology.py`)

**T-01 (model bug/wording overclaim, high): several selection/communicator rows are formula
restatements or raw contradictions.**

- The allreduce CollNet/Tree/Ring checks (`formal/nccl_topology.py:180-218`) define
  `allreduce_alg` and then compare it with the same condition; they are arithmetic
  restatements, not models of `CollectiveSelector::select_for_allreduce`.
- The allgather check (`:232-244`) even includes
  `broadcast_alg(size, ranks) != broadcast_alg(size, ranks)`, a raw contradiction; it cannot
  validate the source heuristic (`topology_map.cpp:351-368`).
- `communicator split partitions the rank set` (`:321-335`) is
  `local + (total - local) != total`; raw algebra, not `compute_communicator_configs`.
- Historical allgather/NIC/communicator rows (`:246-260`, `:292-318`, `:337-355`) are
  fixed literals; they are not old-body replays.

The `NcclGroupHandle` transition system (`:369-619`) is a credible state machine for
depth/queued/ran/executed and the old constructor-group history
(`src/cuda/nccl/nccl_group.cpp:15-33,130-192`). The selection rows cannot be used as source
proofs.

### AdamW / moments (`optimizer.py`)

**O-01 (model bug/wording overclaim, high/medium): several proof/history rows are literal or
raw.**

- `historical d8a6e29` (`formal/optimizer.py:223-239`) is `0 < 1 && 0 == 1-1 && 0 == 0`; no
  old step kernel.
- `historical a56a31d` (`:270-289`) is a fixed beta=0.9 factor example; not the old
  double-correction path.
- `a partial moment restore below capacity is rejected` (`:300-317`) conjoins
  `incoming > 0`, `incoming < capacity`, and `Or(incoming == 0, incoming >= capacity)`; raw
  contradiction, not a copy transition.
- `historical stale-tail` (`:308-325`) is `8==8,4==4,4<8`; literal.
- `resume must continue at K+1` (`:330-345`) is `resumed == checkpoint+1 && resumed != 11`
  with checkpoint=10; definitional; `historical wrong resume` (`:347-364`) is the matching
  literal.

The `build_system` transitions (`:88-170`) for step/capacity/copy/zero are credible and match
`src/cuda/neural/optimizers/optimizers.cpp:32-147`; the bias-factor formula proof is bounded
arithmetic. The raw/literal rows above cannot be used as source proofs or historical replays.

### Production error injection / health / pinned memory (`production_async.py`)

**P-01 (model bug, high): the error-injection proof rows are raw contradictions, and the
history rows are literals.**

- `disabled injector never fires` (`formal/production_async.py:158-165`) is
  `False && True`; raw.
- `reset clears counts and re-enables injection` (`:166-173`) is
  `0 == 0 && (0 != 0 || True != True)`; raw.
- `error count increments/reset` (`:223-235`) is
  `count >= 0 && (count + 1 <= count || 0 != 0)`; raw.
- `inject_once` (`:146-160`) is `fired_calls == 2 && >1 && 1>0`; `inject_random` (`:161-179`)
  fixes probability=2; both are literal observations, not injector transitions.
- `historical 1a01e81` (`:194-221`) is `total=81152/free=78680/used=2472`; it does not model
  the old snapshot body.

The source `error_injection.cu:10-98` and `health_metrics.cu:9-107` are not executed; only
`health snapshot used=total-free` and pressure CAS formula rows are arithmetic. The PinnedMemory
transition (`:70-125`, proof `:250-277`) is a credible small state machine for live/size/reset/
release/destructor, and the failed-reset/release witnesses match `pinned_memory.h`.

### Ring attention (`ring_attention.py`)

**R-01 (model bug/wording overclaim, medium): the two historical rows are literals; the core
shard/step arithmetic is formula-level.** `historical 9f3506e empty-shard` (`:172-185`) is
`0 == 0 && block_count(0) == 0 && 0 < 1`; `historical zero normalizer` (`:259-273`) is
`normalizer == 0 && True && False == False`. Neither models the old launch/finalize body;
source `ring_attention.cu:20-151`. The step transcript (`:75-160`) is transition-based and
credible (3 blocks, 2 sends, finalize), and the empty/grid/divisibility rows are arithmetic
over `block_count(local_seq)` and `elems/hidden`. The `finalize does not divide by zero`
row (`:245-257`) is a direct formula guard, not a device kernel.

### TimelineExporter (`timeline.py`)

**TL-01 (bounded limitation, low): the model is count-based, but the transitions are real.**
The system (`formal/timeline.py:90-190`) tracks `events`, `open`, B/X/E record counts, export
snapshot and pid. The proofs at `:335-370` cover record-kind accounting, no E on the fixed
path, end closing the top record, export completeness, and clear resetting stack/pid; these
are transition invariants matching `src/observability/timeline.cpp:27-121` for counts. The
old-end, old-export and old-clear variants are actual old-body abstractions
(`:200-330`), and the witnesses for nested pairs/repeated end/clear pid are concrete. The
limitation is names/timestamps/order/JSON are replaced by counts, so it is not an event-identity
or serialization proof. No raw proof row was found; this is the strongest fourth-batch model.

## Rows that cannot be used as proofs

Without a rewrite, the following rows are **not usable as source proofs**:

- `cublas_priority`: the `stored streams never exceed 2*pool_size` proof (`:199-203`) uses a
  total cap and does not match the source's per-priority `pool_size_*2` cap
  (`priority_stream.cu:80-87`); the duplicate-release history (`:237-251`) is literal.
- `mesh_timeline`: all five peer-matrix proof rows (`:105-174`) are raw contradictions; the
  mesh has no modelled matrix state.
- `multinode_cache`: `sync`/`async threshold`/`prefetch clamp` proof rows (`:160-227`) are
  definitional/raw; the duplicate/zero-local history (`:131-149`, `:178-196`) is literal.
- `nccl_importance`: all four importance-ordering proof rows (`:100-161`) are definitions;
  they do not model the comparator/eviction loop.
- `nccl_topology`: allreduce/broadcast/allgather selection rows (`:180-244`) are
  formula restatements (with one raw `broadcast_alg != broadcast_alg`), and the communicator
  split (`:321-335`) is raw algebra; historical rows (`:246-260`, `:292-318`, `:337-355`) are
  literal. The NcclGroup transitions are separate and credible.
- `optimizer`: the step/history/partial-restore/resume rows (`:223-289`, `:300-364`) are
  literal or raw; the step/copy/zero transitions (`:88-170`) and bias-factor arithmetic
  (`:241-268`) are separate and credible.
- `production_async`: the disabled/reset/error-count/inject_once/inject_random/health-history
  rows (`:146-235`) are raw/literal; the PinnedMemory transition (`:70-125`, `:250-277`) is
  separate and credible.
- `ring_attention`: the two historical rows (`:172-185`, `:259-273`) are literal; the step
  transitions and arithmetic grid rows are separate.
- `graph`: PageRank option/history rows (`:371-452`) are formula/literal; the BFS transitions
  (`:100-341`) are separate and credible.
- `timeline`: no row is in this list; its limitation is count-only abstraction, not a raw row.

## Global trust summary across the four audit batches

This batch completes the full 44-component/34-module, 419-check suite audit. The global picture:

- **Strongest transition-based evidence:** preemption `extend_timeout`, KV current count/refcount/
  scan, MemoryPool fixed-path accounting and post-fix lifecycle, GraphExecutor recapture,
  timeout single-operation/capacity, ownership Buffer/unique_ptr lifecycle, comm circuit,
  inference scheduler/block counters, and TimelineExporter counts.
- **Credible arithmetic/formula rows (not proofs):** INT8, calibrator, autotuner sentinel,
  observability bandwidth, ring attention grid/step arithmetic, and several graph/PageRank
  option rows. These can be useful but must not be cited as source-execution or unbounded
  proofs.
- **Rows that are raw/literal and should not be cited:** beam_sampling (deleted), checkpoint's
  former rows (fixed in the current suite), memory_defrag_mesh's former rows (removed),
  calibrator/observability histories (removed), and in this batch the peer-matrix, priority-pool
  cap, prefetch queue, NCCL importance-ordering, NCCL selection/communicator, optimizer
  history/resume, injection/health, and ring historical rows.
- **High-risk current rows that remain false as stated:** the priority-pool total-vs-per-pool
  cap; any reader using the "proof" rows listed above as source evidence. These are model bugs
  or wording overclaims, not counterexamples in the product.

## Trust ranking

| Rank | Area                                                                                                                                                          | Trust                    | Why                                                                               |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------------------------------------------------------------------------- |
| 1    | `timeline` begin/end/export/clear                                                                                                                             | high within counts       | Real transition invariants and old-body variants; names/order/JSON not modelled   |
| 2    | `graph` BFS path transcript                                                                                                                                   | high for the path        | Transitions and old-one-level trace match `bfs.cu:180-260`; only a 4-vertex path  |
| 3    | `nccl_topology` NcclGroup depth/queue                                                                                                                         | high within flags        | Transitions match `nccl_group.cpp:15-33,130-192`; selection rows are not usable   |
| 4    | `optimizer` step/copy/zero transitions                                                                                                                        | high within capacity     | Transitions match `optimizers.cpp:32-147`; history/resume rows are literal        |
| 5    | `production_async` PinnedMemory                                                                                                                               | high within flags        | Transition proof/witnesses match `pinned_memory.h`; injection/health rows are raw |
| 6    | `cublas_priority` Cublas ctor/dtor                                                                                                                            | medium                   | Small transition model; move contract and pool cap are gaps                       |
| 7    | `ring_attention` step/arithmetic                                                                                                                              | medium                   | Step transcript and formula rows are correct; historical rows are literal         |
| 8    | `multinode_cache` node transitions                                                                                                                            | medium                   | Init/failure/shutdown credible; config/cache proofs are formula/raw               |
| 9    | `mesh_timeline` timeline                                                                                                                                      | medium                   | Counts only; peer-matrix rows are raw                                             |
| 10   | `nccl_importance` importance eviction, `cublas_priority` priority pool, `mesh_timeline` peer matrix, `multinode_cache` cache queue, `nccl_topology` selection | **not usable as proofs** | Raw contradictions, definitions, literal history, or a source-cap mismatch        |

## Priority fixes

1. **P0 — cublas_priority:** model per-priority caps (`pool.size() < pool_size_*2` in each of
   low/normal/high), and model the duplicate-release guard; replace the historical literal.
2. **P0 — mesh_timeline:** replace the five peer-matrix raw rows with a real n x n matrix
   transition or remove them from the proof count. Keep the timeline count model.
3. **P0 — multinode_cache / nccl_importance:** replace the raw/definitional cache and
   importance rows with actual queue/comparator transitions, or relabel them arithmetic and
   remove them from the proof count.
4. **P0 — nccl_topology:** implement the selection functions' source conditions, remove the
   `broadcast_alg != broadcast_alg` raw row, and replace the communicator formula with a
   host-count transition. Keep the NcclGroup model.
5. **P1 — optimizer/production_async/ring/graph:** remove or demote the literal historical
   and raw proof rows; keep the transition/arithmetic rows that match their source.
6. **P1 — README:** do not print PASS-status proof rows for the flagged rows; quote only the
   transition-based or explicitly arithmetic rows.

## Reproducible evidence

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed:

```text
z3 5.5.0, 419 queries across 44 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        232/232 passed
known counterexamples reproduced (SAT): 59/59
reachability / witness checks:          80/80
arithmetic/formula constraints:         15/15
harness sanity mutants reported SAT:    33/33
total checks:                           419/419 passed
Result: PASS
```

Tooling:

```bash
cd /workspace/nova/tools/formal
.venv/bin/ruff check formal verify.py
.venv/bin/ruff format --check formal verify.py
.venv/bin/ty check

cd /workspace/nova
rumdl check tools/formal/AUDIT_4.md
```

Observed: `ruff` all checks passed; `37 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

## Appendix A: check counts

| Component                       | Total | Proofs | Counterexamples | Witnesses | Sanity |
| ------------------------------- | ----- | ------ | --------------- | --------- | ------ |
| `device/cublas`                 | 3     | 2      | 0               | 1         | 0      |
| `production/priority-stream`    | 4     | 3      | 1               | 0         | 0      |
| `graph/bfs+pr`                  | 11    | 5      | 4               | 2         | 0      |
| `mesh/device`                   | 5     | 5      | 0               | 0         | 0      |
| `tools/timeline`                | 4     | 3      | 0               | 1         | 0      |
| `multinode/config`              | 5     | 3      | 1               | 1         | 0      |
| `memory/prefetch`               | 4     | 3      | 1               | 0         | 0      |
| `streaming/evict`               | 4     | 4      | 0               | 0         | 0      |
| `nccl/context`                  | 4     | 4      | 0               | 0         | 0      |
| `nccl/topology`                 | 17    | 10     | 4               | 2         | 1      |
| `optimizer`                     | 10    | 5      | 4               | 1         | 0      |
| `production/health`             | 8     | 5      | 3               | 0         | 0      |
| `async/pinned`                  | 3     | 1      | 0               | 2         | 0      |
| `distributed/ring`              | 8     | 5      | 2               | 1         | 0      |
| `observability/timeline`        | 12    | 5      | 2               | 3         | 2      |

Counts were parsed from the `verify.py` table by component and kind; some components map to
multiple source modules. The fourth-batch models cover 102 of the 419 checks.

## Appendix B: limits of this audit

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; model arithmetic was checked by Z3 only.
- The audit covers the ten requested models; other modules were audited in the earlier
  batches.
- Classifications are about whether the model supports the named property, not whether the
  C++ has a defect. Historical rows are treated as historical only when the model contains the
  old transition/body.
- Line numbers are those at `74f524b`; future source/model moves require re-checking them.
