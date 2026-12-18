# Production Hardening Guide

## Timeout Management

```cpp
#include <cuda/error/timeout.hpp>

nova::error::timeout_guard guard("matmul", std::chrono::seconds{30});
// run operation
if (guard.is_expired()) {
    // handle timeout
}
```

The watchdog is configured with `timeout_config` and
`timeout_manager::instance().set_config(config)`; callbacks receive the operation id
and a `std::error_code` from `timeout_category()`. `make_timeout_error(code)`
creates category error codes.

## Retry and Circuit Breaker

`nova::error::retry_executor` retries a callable with exponential backoff and
optional jitter according to `retry_config`. `nova::error::circuit_breaker` tracks
consecutive failures, opens for `reset_timeout`, and probes in half-open state after
`half_open_success_threshold` successes.

```cpp
#include <cuda/error/retry.hpp>

nova::error::retry_config config;
config.max_attempts = 5;
nova::error::retry_executor executor(config);
auto result = executor.execute([] { return 0; });  // replace with the operation
```

## Graceful Degradation

`nova::error::degradation_manager` tracks `precision_level` (`high`, `medium`, `low`),
quality thresholds, and degradation events. Configure a `quality_threshold` for the
minimum score, retry count, and acceptable precision.

## Defaults

| Parameter                 | Default   |
| ------------------------- | --------- |
| Default timeout           | 30 s      |
| Watchdog interval         | 100 ms    |
| Retry base delay          | 100 ms    |
| Retry multiplier          | 2.0       |
| Max retry attempts        | 5         |
| Circuit breaker threshold | 5         |
| Circuit reset timeout     | 30 s      |

## Error Categories

Use `CUDA_CHECK`/`CUBLAS_CHECK` for runtime calls and `std::error_code` for
structured timeout/retry handling; categories live in `cuda/error/`.
