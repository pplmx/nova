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

`save_checkpoint()` is synchronous. `FileStorageBackend` writes atomically via
rename and stores tensor blobs uncompressed; checksum/integrity validation happens on
load. `trigger_emergency_checkpoint()` forces a save from another point in the loop.

## Training Loop Hook

```cpp
manager.on_step_complete(step);
```

`on_step_complete()` saves when the configured step interval is reached.

## Troubleshooting

- Verify the checkpoint directory exists and is writable.
- Use `FileStorageBackend` with a persistent path; keep previous checkpoints as backup.

## Next Steps

- [Profiling Guide](04-profiling.md)
- [Architecture](../ARCHITECTURE.md)
