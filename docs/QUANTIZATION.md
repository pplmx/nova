# Quantization Guide

Nova provides INT8 and FP8 quantization, calibration, quantized GEMM, and QAT
helpers under `include/cuda/quantize/`.

## Modes

| Mode           | Storage | Typical use               |
| -------------- | ------- | ------------------------- |
| INT8           | 8-bit   | General inference         |
| FP8 E4M3       | 8-bit   | Activations, small values |
| FP8 E5M2       | 8-bit   | Weights, large values     |

## Calibration

Calibrators derive scale and zero-point from representative data:
`MinMaxCalibrator`, `HistogramCalibrator`, `MSECalibrator`, and
`PerChannelCalibrator`.

```cpp
#include <cuda/quantize/calibrator.hpp>

nova::quantize::MinMaxCalibrator calibrator;
auto result = calibrator.calibrate(calibration_data.data(), calibration_data.size());
```

`HistogramCalibrator` takes bin count, percentile, and symmetry at construction and
returns its result from `calibrate(data, size, stream)`.

## INT8

```cpp
#include <cuda/quantize/int8_kernels.hpp>
#include <cuda/quantize/quantize_ops.hpp>

nova::quantize::cuda::QuantizationParams params(
    calibration_result.scale, calibration_result.zero_point, /*symmetric=*/false);
nova::quantize::cuda::quantize_f32_to_int8(
    float_data.data(), int8_data.data(), size, params, stream);
```

`QuantizedMatmul::forward(a, b, output, m, k, n)` performs INT8 GEMM with
`QuantizedInt8` operands.

## FP8

`nova::quantize::FP8E4M3` and `FP8E5M2` provide conversion helpers (`float_to_fp8`,
`fp8_to_float`, `from_bits`) and an explicit `operator float()`. They do not define
arithmetic operators.
`FP8GEMM::Config(scale_a, scale_b, scale_out)` configures `FP8GEMM::forward`;
`FP8GEMM::get_workspace_size(m, k, n, config)` reports scratch requirements.

```cpp
#include <cuda/quantize/fp8_gemm.hpp>

nova::quantize::FP8GEMM::Config config(scale_activation, scale_weights, scale_output);
nova::quantize::FP8GEMM::forward(a, b, output, m, k, n, config);
```

## QAT

`nova::quantize::FakeQuantize` simulates quantization during training. Configure its
`Config` with the target `Precision` and `quant_bits`; see `qat.hpp`. INT8 uses a
symmetric range derived from `quant_bits` (2-16), FP16 rounds to half precision, and FP8
modes round through the software FP8 formats. The scalar API rejects `per_channel = true`
because per-channel quantization needs a channel axis; use the per-channel calibrator for
that case.

## Best Practices

- Use representative calibration data, including outliers and edge cases.
- Prefer per-channel scales for weights and per-tensor scales for activations unless
  measurements show otherwise.
- Validate accuracy after quantization; use QAT when post-training accuracy degrades.
