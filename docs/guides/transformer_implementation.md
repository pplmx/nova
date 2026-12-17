# Transformer Implementation Guide

Nova's transformer attention is provided by
`cuda::neural::TensorParallelMultiHeadAttention` in
`include/cuda/neural/tensor_parallel_attention.h`, together with the block layers
in `include/cuda/neural/tensor_parallel_block.h`. The earlier single-GPU
`MultiHeadAttention` and `PositionalEncoding` helpers were removed. The loss and
optimizer primitives below operate on the same device buffers.

## Loss Functions

### Cross-Entropy Loss

```cpp
#include <cuda/neural/loss/loss_functions.h>
#include <vector>

cuda::neural::loss::CrossEntropyConfig config;
config.num_classes = 10;
config.reduction_mean = true;

std::vector<float> output(batch_size);
// targets is const int* (class indices), not float: the signature is
// cross_entropy_loss(const float* predictions, const int* targets, float* output, ...)
float loss = cuda::neural::loss::cross_entropy_loss(
    predictions.data(), targets.data(), output.data(),
    batch_size, 10, config, stream
);
```

### Focal Loss

```cpp
#include <cuda/neural/loss/loss_functions.h>

cuda::neural::loss::FocalLossConfig config;
config.alpha = 1.0f;
config.gamma = 2.0f;

float loss = cuda::neural::loss::focal_loss(
    predictions.data(), targets.data(), output.data(),
    batch_size, 5, config, stream
);
```

## Optimizers

### AdamW

```cpp
#include <cuda/neural/optimizers/optimizers.h>

cuda::neural::optimizers::OptimizerConfig config;
config.learning_rate = 0.001f;
config.weight_decay = 0.01f;

cuda::neural::optimizers::AdamWOptimizer optimizer(config);
optimizer.step(params.data(), grads.data(), num_params, step, stream);
```

### LAMB

```cpp
#include <cuda/neural/optimizers/optimizers.h>

cuda::neural::optimizers::LAMBConfig config;
config.learning_rate = 0.001f;
config.use_layer_adaptation = true;

cuda::neural::optimizers::LAMBOptimizer optimizer(config);
optimizer.step(params.data(), grads.data(), num_params, step,
               &layer_norm_1, &layer_norm_2, stream);
```

### Gradient Clipping

```cpp
#include <cuda/neural/optimizers/optimizers.h>

cuda::neural::optimizers::GradientClipConfig clip_config;
clip_config.max_norm = 1.0f;
clip_config.norm_type = cuda::neural::optimizers::GradientClipConfig::NormType::L2;

cuda::neural::optimizers::GradientClipper clipper(clip_config);
float norm = clipper.clip(grads.data(), num_grads, stream);
```

## Performance Tips

1. **Use kernel fusion** for matmul + bias + activation chains
2. **Enable autotuning** to find optimal block sizes
3. **Profile with TimelineVisualizer** to identify bottlenecks
4. **Use memory pool** for frequent allocations
