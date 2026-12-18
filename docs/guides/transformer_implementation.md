# Transformer Implementation Guide

Transformer attention and blocks are provided by
`cuda::neural::TensorParallelMultiHeadAttention`
(`include/cuda/neural/tensor_parallel_attention.h`) and
`cuda::neural::TransformerBlock` (`tensor_parallel_block.h`). Loss and optimizer
primitives operate on the same device buffers.

## Losses

```cpp
#include <cuda/neural/loss/loss_functions.h>
#include <vector>

cuda::neural::loss::CrossEntropyConfig config;
config.num_classes = 10;
config.reduction_mean = true;

std::vector<float> output(batch_size);
float loss = cuda::neural::loss::cross_entropy_loss(
    predictions.data(), targets.data(), output.data(), batch_size, 10, config, stream);
```

`FocalLossConfig` configures `focal_loss` with `alpha` and `gamma`.

## Optimizers

```cpp
#include <cuda/neural/optimizers/optimizers.h>

cuda::neural::optimizers::OptimizerConfig config;
config.learning_rate = 0.001f;
config.weight_decay = 0.01f;

cuda::neural::optimizers::AdamWOptimizer optimizer(config);
optimizer.step(params.data(), grads.data(), num_params, step, stream);

cuda::neural::optimizers::GradientClipConfig clip_config;
clip_config.max_norm = 1.0f;
cuda::neural::optimizers::GradientClipper clipper(clip_config);
float norm = clipper.clip(grads.data(), num_grads, stream);
```

`LAMBConfig` and `LAMBOptimizer` provide layer-adaptive optimization with optional
layer-norm parameters.

## Tips

- Use memory pools for repeated allocations.
- Profile tensor-parallel paths with the performance tooling.
- Keep device buffers resident across steps to avoid transfer overhead.
