# Performance Tooling Guide

## Components

| Component                     | Header                                             | Purpose                                     |
| ----------------------------- | -------------------------------------------------- | ------------------------------------------- |
| `Profiler`                    | `cuda/performance/profiler.h`                      | CUDA-event kernel timing                    |
| `OccupancyCalculator`         | `cuda/performance/occupancy_calculator.h`          | Theoretical occupancy and block size        |
| `NVBloxMetricsCollector`      | `cuda/performance/nvblox_metrics.h`                | Kernel-metrics registry and JSON/CSV export |
| `KernelFusionAnalyzer`        | `cuda/performance/fusion/kernel_fusion_analyzer.h` | Fusion opportunity analysis                 |
| `FusionProfitabilityModel`    | `cuda/performance/fusion/fusion_profitability.h`   | Profitability and confidence scoring        |
| `RooflineModel`               | `cuda/performance/bandwidth/roofline_model.h`      | Arithmetical-intensity classification       |
| `BandwidthUtilizationTracker` | `cuda/performance/bandwidth/roofline_model.h`      | Measured-vs-peak bandwidth tracking         |
| `CacheAnalyzer`               | `cuda/performance/bandwidth/cache_analyzer.h`      | L1/L2 hit-rate queries                      |
| `DashboardExporter`           | `cuda/performance/dashboard/dashboard_exporter.h`  | JSON/CSV dashboard export                   |
| `FlameGraphGenerator`         | `cuda/performance/dashboard/flame_graph.h`         | Chrome-trace parsing and flame graphs       |

## Quick Start

```cpp
#include <cuda/performance/nvblox_metrics.h>
#include <cuda/performance/bandwidth/roofline_model.h>
#include <cuda/performance/dashboard/dashboard_exporter.h>
#include <string>

auto& collector = cuda::performance::NVBloxMetricsCollector::instance();
collector.register_metric("latency", cuda::performance::MetricType::Latency);
collector.add_sample("latency", 1.5);

cuda::performance::bandwidth::RooflineModel roofline;
roofline.add_point("matmul", 1024, 64, 1000);

cuda::performance::dashboard::DashboardExporter exporter;
exporter.add_roofline_data(roofline);
std::string json = exporter.to_json();
```

## Profiler and Occupancy

```cpp
#include <cuda/performance/profiler.h>
#include <cuda/performance/occupancy_calculator.h>

auto& profiler = cuda::performance::Profiler::instance();
profiler.enable();
profiler.start_timer("kernel");
profiler.stop_timer("kernel");
auto metrics = profiler.get_kernel_metrics();
float occupancy = cuda::performance::OccupancyCalculator::calculate_theoretical_occupancy(256, 32, 0);
```

## Roofline and Bandwidth

`RooflineModel` records `(name, flops, bytes, elapsed_ns)` points. `classify_point()`
returns memory-bound, compute-bound, or unknown (within +/-10% of the ridge), while
`get_memory_bound_points()` and `get_compute_bound_points()` partition points at the
ridge. `BandwidthUtilizationTracker` records H2D, D2H, and D2D measurements and
compares each direction against peaks set with `set_peak_bandwidth()`; its default
peaks are placeholders and it does not query the device. `CacheAnalyzer` reports
unavailable counters rather than inventing hit rates when the device does not expose
them.

## Dashboard and Flame Graphs

`DashboardExporter` combines roofline, fusion, bandwidth, and kernel-count data into
JSON or CSV. `DashboardGenerator::generate_json()` combines multiple exporters.
`FlameGraphGenerator` parses Chrome trace JSON, builds a call tree, and exports JSON
or Chrome trace documents.

## CMake Usage

```cmake
find_package(CUDAToolkit REQUIRED)
find_package(nova REQUIRED)
target_link_libraries(your_target PRIVATE Nova::cuda_impl)
```

See [PRODUCTION.md](PRODUCTION.md), [build-performance.md](build-performance.md), and
`include/cuda/performance/`.
