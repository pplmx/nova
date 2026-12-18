# Checkpoint and Restore Tutorial

## Setup

`nova::checkpoint::CheckpointManager` is a singleton. Configure its storage backend
with `initialize(backend, stream)` and its automatic save interval in steps with
`set_checkpoint_interval()`.

```cpp
#include <cuda/checkpoint/checkpoint_manager.h>

auto& manager = nova::checkpoint::CheckpointManager::instance();
auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>("checkpoints/");
manager.initialize(backend, nullptr);
manager.set_checkpoint_interval(1000);
```

## Save and Load

Model and optimizer state are represented as maps of tensor name to values.

```cpp
std::map<std::string, std::vector<float>> model_params = {
    {"layer0.weight", {0.1f, 0.2f, 0.3f}},
    {"layer0.bias", {0.01f, 0.02f}}};
std::map<std::string, std::vector<float>> optimizer_states;

manager.save_checkpoint(1000, model_params, optimizer_states);

std::map<std::string, std::vector<float>> loaded_params;
std::map<std::string, std::vector<float>> loaded_optimizer_states;
if (!manager.load_latest_checkpoint(loaded_params, loaded_optimizer_states)) {
    // nothing to resume from
}
```

`save_checkpoint()` is synchronous and stores each step under `ckpt_<step>/` in the
backend's base path. `FileStorageBackend` writes each file atomically via rename and
stores tensor blobs uncompressed; checksum validation happens on load.
`trigger_emergency_checkpoint()` saves an emergency checkpoint only when automatic
error checkpointing is enabled (the default).

`load_latest_checkpoint()` uses the latest checkpoint saved through this manager
instance. To resume in a fresh process, scan `available_checkpoints()` and call
`load_checkpoint("ckpt_<step>", model_params, optimizer_states)` for the chosen step.

## Training Loop Hook

```cpp
manager.save_checkpoint(step, model_params, optimizer_states);
manager.on_step_complete(step);
```

`on_step_complete()` saves when the configured step interval is reached, but it (and
`trigger_emergency_checkpoint()`) calls `save_checkpoint()` with empty state maps.
Call `save_checkpoint()` with the current maps when the checkpoint must contain model
and optimizer state.

## Troubleshooting

- `FileStorageBackend` creates its base path, but the parent directory must be writable.
- Use `FileStorageBackend` with a persistent path; keep previous checkpoints as backup.
- Use `set_max_checkpoints_to_keep()` to control how many old `ckpt_*` directories remain.

## Next Steps

- [Profiling Guide](04-profiling.md)
- [Architecture](../ARCHITECTURE.md)
