# Checkpoint and Restore Tutorial

How to save and restore training state with Nova's CheckpointManager.

## Overview

Nova provides `CheckpointManager` for saving:

- Model weights
- Optimizer states
- RNG state (for reproducibility)
- Custom user data

## Basic Usage

```cpp
#include <cuda/checkpoint/checkpoint_manager.h>

// CheckpointManager is a singleton -- its constructor is private. Storage is supplied through
// initialize(backend, stream); the interval is in STEPS, not a duration.
auto& manager = nova::checkpoint::CheckpointManager::instance();
auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>("checkpoints/");
manager.initialize(backend, nullptr);
manager.set_checkpoint_interval(1000);  // auto-save every 1000 steps
```

## Saving State

```cpp
// Define what to save
struct TrainingState {
    std::vector<float> weights;
    std::vector<float> optimizer_state;
    int epoch;
    float loss;
};

// Parameters are passed as maps of tensor name -> values. There is no generic
// "serialize any state" entry point: the manager writes these two maps.
std::map<std::string, std::vector<float>> model_params = {
    {"layer0.weight", {0.1f, 0.2f, 0.3f}},
    {"layer0.bias", {0.01f, 0.02f}},
};
std::map<std::string, std::vector<float>> optimizer_states = {
    {"layer0.weight.m", {0.0f, 0.0f, 0.0f}},
    {"layer0.bias.m", {0.0f, 0.0f}},
};

// Save at a step; the step number is part of the checkpoint's identity and is
// what load_latest_checkpoint() sorts on.
manager.save_checkpoint(/*step=*/1000, model_params, optimizer_states);
```

## Loading State

```cpp
// Load by path. The maps are filled in place and the return value says whether
// the checkpoint was found and read.
std::map<std::string, std::vector<float>> loaded_params;
std::map<std::string, std::vector<float>> loaded_optimizer_states;
if (!manager.load_checkpoint("training_checkpoint/step_1000.ckpt", loaded_params, loaded_optimizer_states)) {
    // no such checkpoint
}

// Or take the newest one without knowing its step.
if (!manager.load_latest_checkpoint(loaded_params, loaded_optimizer_states)) {
    // nothing to resume from
}
```

## Complete Training Loop Example

```cpp
#include <cuda/checkpoint/checkpoint_manager.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>

class Trainer {
public:
    Trainer()
        : manager(nova::checkpoint::CheckpointManager::instance()) {
        // initialize() takes the backend; the interval is a step count, not a duration.
        auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>("checkpoints/");
        manager.initialize(backend, nullptr);
        manager.set_checkpoint_interval(500);
    }

    void train(int epochs) {
        for (int epoch = 0; epoch < epochs; ++epoch) {
            // ... one training step, updating model_state / optimizer_state ...

            // on_step_complete() decides whether to save; there is no should_checkpoint().
            manager.on_step_complete(epoch);
        }
    }

    void resume() {
        // load_latest_checkpoint() returns false when there is nothing to load.
        if (manager.load_latest_checkpoint(model_state, optimizer_state)) {
            std::cout << "Loaded the latest checkpoint\n";
        }
    }

private:
    nova::checkpoint::CheckpointManager& manager;
    std::map<std::string, std::vector<float>> model_state;
    std::map<std::string, std::vector<float>> optimizer_state;
};
```

## File Storage Backend

```cpp
#include <cuda/checkpoint/checkpoint_manager.h>  // FileStorageBackend lives here

// The base path is a constructor argument; there is no set_base_path() and no set_atomic_writes().
auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>("/tmp/nova_checkpoints");

manager.initialize(backend, nullptr);
```

## Key Features

### Atomic Writes

Checkpoints are written atomically to prevent corruption:

Not configurable. CheckpointManager writes each checkpoint through its
StorageBackend, and atomicity is the backend's concern rather than a per-manager
flag -- `FileStorageBackend` writes and then renames. There is no
`set_atomic_writes()` method, as the note in the previous section already said;
this block used to call it anyway.

### Compression

Not available. CheckpointManager writes the tensor blobs uncompressed, and there is no
enable_compression() method or CompressionType enum in this tree. Compressing a
checkpoint directory means compressing the files it writes, outside the manager.

### Async Saves

Not available. `save_checkpoint()` is synchronous and there is no `save_async()`
entry point. What the manager does offer, for a save you want to force from
another point in the loop, is an explicit trigger:

```cpp
manager.trigger_emergency_checkpoint();
```

This section used to show `manager.save_async("checkpoint_name", state, callback)`,
which does not exist.

## Checkpoint Metadata

Automatic metadata tracking:

```cpp
// Access checkpoint info
auto info = manager.get_checkpoint_info("training_v1");
std::cout << "Created: " << info.created_at << "\n";
std::cout << "Size: " << info.size_bytes << " bytes\n";
std::cout << "Epoch: " << info.metadata["epoch"] << "\n";
```

## Best Practices

1. **Regular saves** - Every N minutes or N batches
2. **Multiple versions** - Keep last 3-5 checkpoints
3. **Validate on load** - Check integrity before using
4. **Compression for large models** - Save disk space

## Troubleshooting

### "Checkpoint file not found"

Check:

1. Storage path is correct
2. File permissions allow read
3. Path exists: `ls -la checkpoints/`

### "Corrupt checkpoint"

- Enable atomic writes
- Use checksums: `manager.enable_checksum()`
- Keep previous checkpoint as backup

## Next Steps

- [Profiling Guide](04-profiling.md) - Benchmark your training
- [Architecture](../ARCHITECTURE.md) - Layer and module reference
