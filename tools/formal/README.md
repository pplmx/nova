# Nova Bounded Model Checking

Self-contained Z3 project that models implicit state-machine invariants from Nova
runtime components as bounded transition systems. `unsat` means no violation up to
the configured step bound for the abstraction; it is not a proof about the compiled
binary or unbounded runs. Known historical counterexamples and deliberately broken
sanity models are replayed and must return `sat`.

## Commands

```bash
cd tools/formal
uv sync --locked
uv run ruff format
uv run ruff check
uv run ty check
uv run python verify.py
```

`verify.py` prints the result table, counterexample/witness traces, and exits non-zero
unless every expected proof, counterexample, witness, arithmetic constraint, and sanity
mutant has the expected outcome.

## Layout

- `formal/`: models for runtime components (`preemption`, `retry`, `timeout_ctx`,
  `memory_pool`, `kv_cache`, `inference_scheduler`, `inference_block`,
  `streaming_cache`, `pool_lifecycle`, `ownership`, `fp8`, `int8_quant`, `pipeline`,
  `nccl_topology`, `timeline`, `calibrator`, `autotuner`, `checkpoint`, `graph`,
  `comm_recovery`, `graph_executor`, `memory_error`, `optimizer`, `observability`,
  `ring_attention`, `fft_activation`, `memory_defrag_mesh`, `mesh_timeline`,
  `nccl_importance`, `production_async`, `cublas_priority`, `memory_opt`,
  `metrics_health`, `multinode_cache`).
- `formal/bmc.py`: bounded-model-checking helpers and trace rendering.
- `probes/fp8_probe.cpp`: host probe for FP8 encoding cases.
- `verify.py`: single entry point for all checks.

Models abstract source behavior; they do not replace the C++ tests or GPU runs.
