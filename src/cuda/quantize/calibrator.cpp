#include <cuda/quantize/calibrator.hpp>
#include <cuda/quantize/int8_kernels.hpp>
#include <cuda/quantize/fp8_types.hpp>
#include "cuda/device/error.h"
#include "cuda/memory/unique_ptr.h"
#include <fstream>
#include <limits>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

namespace nova {
    namespace quantize {

        namespace {

            /// Floor ordinary scales at 1e-6. A degenerate range (min == max) is sized from the
            /// magnitude instead, otherwise the ratio saturates int8 and does not round-trip.
            float stabilized_scale(float scale, float min_val, float max_val) {
                if (!std::isfinite(min_val) || !std::isfinite(max_val)) {
                    // NaN or infinite data cannot be represented; a unit scale keeps the
                    // output finite and the caller can see the bad input in min/max.
                    return 1.0f;
                }
                if (max_val - min_val <= 0.0f) {
                    const float magnitude = std::max(std::abs(min_val), std::abs(max_val));
                    return std::max(magnitude, 1.0f) / 127.0f;
                }
                if (!std::isfinite(scale) || scale < 1e-6f) {
                    const float magnitude = std::max(std::abs(min_val), std::abs(max_val));
                    if (std::isfinite(magnitude) && magnitude > 0.0f) {
                        return std::max(magnitude / 127.0f, 1e-6f);
                    }
                    return 1.0f;
                }
                return scale;
            }

            bool is_device_pointer(const void* ptr) {
                cudaPointerAttributes attr {};
                const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
                return attr.type == cudaMemoryTypeDevice;
            }

            void copy_to_host(const float* data, size_t n, cudaStream_t stream, std::vector<float>& out) {
                out.resize(n);
                if (is_device_pointer(data)) {
                    if (stream == nullptr) {
                        CUDA_CHECK(cudaDeviceSynchronize());
                    } else {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    CUDA_CHECK(cudaMemcpy(out.data(), data, n * sizeof(float), cudaMemcpyDeviceToHost));
                } else {
                    std::copy_n(data, n, out.data());
                }
            }

            /// Binary cache reader that validates exact payload sizes before mutating calibrator state.
            class CacheFile {
            public:
                CacheFile(const std::string& path, const char* fn)
                    : fn_(fn) {
                    file_.open(path, std::ios::binary | std::ios::ate);
                    if (!file_.is_open()) {
                        return;
                    }
                    const std::streamoff end_pos = file_.tellg();
                    if (end_pos < 0) {
                        throw std::runtime_error(std::string(fn_) + ": unable to determine cache file size");
                    }
                    remaining_ = static_cast<size_t>(end_pos);
                    file_.seekg(0, std::ios::beg);
                    if (!file_) {
                        throw std::runtime_error(std::string(fn_) + ": unable to rewind cache file");
                    }
                }

                bool is_open() const { return file_.is_open(); }
                size_t remaining() const { return remaining_; }

                void read_exact(void* destination, size_t bytes) {
                    if (bytes > remaining_) {
                        throw std::runtime_error(std::string(fn_) + ": truncated cache file");
                    }
                    if (bytes > 0) {
                        file_.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes));
                        if (!file_ || static_cast<size_t>(file_.gcount()) != bytes) {
                            throw std::runtime_error(std::string(fn_) + ": truncated cache file");
                        }
                        remaining_ -= bytes;
                    }
                }

                void require_empty() const {
                    if (remaining_ != 0) {
                        throw std::runtime_error(std::string(fn_) + ": unexpected trailing bytes in cache file");
                    }
                }

            private:
                std::ifstream file_;
                const char* fn_;
                size_t remaining_ {0};
            };

        }  // namespace

        MinMaxCalibrator::MinMaxCalibrator(bool symmetric)
            : symmetric_(symmetric),
              min_val_(0.0f),
              max_val_(0.0f) {}

        CalibrationResult MinMaxCalibrator::calibrate(const float* data, size_t n, cudaStream_t stream) {
            // Reject null or empty input: calibration needs at least one sample.
            if (data == nullptr) {
                throw ::std::invalid_argument("calibrate: data must not be null");
            }
            if (n == 0) {
                throw ::std::invalid_argument("calibrate: n must be positive, got 0 (a calibration needs at least one sample)");
            }
            float d_min = 0.0f, d_max = 0.0f;
            cuda::compute_minmax(data, n, &d_min, &d_max, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            min_val_ = d_min;
            max_val_ = d_max;

            float scale, zero_point;
            if (symmetric_) {
                float abs_max = std::max(std::abs(min_val_), std::abs(max_val_));
                scale = abs_max / 127.0f;
                zero_point = 0.0f;
            } else {
                scale = (max_val_ - min_val_) / 254.0f;
                zero_point = 0.0f;
                // zero_point is derived below, once the scale has been stabilised.
            }

            // Clamp the scale before deriving the zero point.
            scale = stabilized_scale(scale, min_val_, max_val_);
            if (!symmetric_) {
                // Zero point is in value units (centre of [min, max]); it must not be
                // clamped to int8 index bounds or large-magnitude data would not
                // round-trip, so only non-finite values fall back to zero.
                zero_point = (min_val_ + max_val_) * 0.5f;
                if (!std::isfinite(zero_point)) {
                    zero_point = 0.0f;
                }
            }

            return CalibrationResult(scale, zero_point, symmetric_, min_val_, max_val_);
        }

        void MinMaxCalibrator::save_cache(const std::string& path) const {
            std::ofstream file(path, std::ios::binary);
            if (file.is_open()) {
                file.write(reinterpret_cast<const char*>(&min_val_), sizeof(float));
                file.write(reinterpret_cast<const char*>(&max_val_), sizeof(float));
            }
        }

        void MinMaxCalibrator::load_cache(const std::string& path) {
            CacheFile cache(path, "MinMaxCalibrator::load_cache");
            if (!cache.is_open()) {
                return;
            }
            if (cache.remaining() != sizeof(float) * 2) {
                throw std::runtime_error("MinMaxCalibrator::load_cache: cache file must contain two floats");
            }
            float min_val = 0.0f;
            float max_val = 0.0f;
            cache.read_exact(&min_val, sizeof(min_val));
            cache.read_exact(&max_val, sizeof(max_val));
            cache.require_empty();
            min_val_ = min_val;
            max_val_ = max_val;
        }

        HistogramCalibrator::HistogramCalibrator(int num_bins, float percentile, bool symmetric)
            : num_bins_(num_bins),
              percentile_(percentile),
              symmetric_(symmetric),
              min_val_(0.0f),
              max_val_(0.0f) {
            // Validate constructor parameters so errors point at the caller's argument.
            if (num_bins <= 0) {
                throw ::std::invalid_argument("HistogramCalibrator: num_bins must be positive, got " + ::std::to_string(num_bins));
            }
            if (!std::isfinite(percentile) || percentile <= 0.0f || percentile > 100.0f) {
                throw ::std::invalid_argument("HistogramCalibrator: percentile must be in (0, 100], got " + std::to_string(percentile));
            }
            histogram_.resize(num_bins_, 0);
        }

        CalibrationResult HistogramCalibrator::calibrate(const float* data, size_t n, cudaStream_t stream) {
            // Reject null or empty input: calibration needs at least one sample.
            if (data == nullptr) {
                throw ::std::invalid_argument("calibrate: data must not be null");
            }
            if (n == 0) {
                throw ::std::invalid_argument("calibrate: n must be positive, got 0 (a calibration needs at least one sample)");
            }
            float d_min, d_max;
            cuda::compute_minmax(data, n, &d_min, &d_max, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            min_val_ = d_min;
            max_val_ = d_max;

            // Owned by unique_ptr so throwing calls release it.
            ::cuda::memory::unique_ptr<uint32_t> d_hist(num_bins_);

            CUDA_CHECK(cudaMemset(d_hist.get(), 0, num_bins_ * sizeof(uint32_t)));

            cuda::build_histogram(data, d_hist.get(), n, min_val_, max_val_, num_bins_, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            CUDA_CHECK(cudaMemcpy(histogram_.data(), d_hist.get(), num_bins_ * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            const float range = max_val_ - min_val_;

            // Degenerate range (min == max): size the step from the data magnitude.
            if (!std::isfinite(range) || range <= 0.0f) {
                float scale;
                if (!std::isfinite(min_val_) || !std::isfinite(max_val_)) {
                    scale = 1.0f;
                    min_val_ = std::isfinite(min_val_) ? min_val_ : 0.0f;
                    max_val_ = std::isfinite(max_val_) ? max_val_ : 0.0f;
                } else {
                    const float magnitude = std::max(std::abs(min_val_), std::abs(max_val_));
                    scale = std::max(magnitude, 1.0f) / 127.0f;
                }
                scale = std::max(scale, 1e-6f);
                return CalibrationResult(scale, 0.0f, symmetric_, min_val_, max_val_);
            }

            uint64_t total = 0;
            for (uint32_t count : histogram_) {
                total += count;
            }
            const float bin_width = range / static_cast<float>(num_bins_);
            auto quantile_from_low = [&](double quantile) -> float {
                if (quantile <= 0.0) {
                    return min_val_;
                }
                if (quantile >= 100.0) {
                    return max_val_;
                }
                if (total == 0) {
                    return min_val_ + static_cast<float>(quantile / 100.0) * range;
                }
                const double target_pos = static_cast<double>(total) * quantile / 100.0;
                uint64_t target = static_cast<uint64_t>(std::ceil(target_pos));
                target = std::max<uint64_t>(target, 1);
                target = std::min(target, total);
                uint64_t cumulative = 0;
                for (int i = 0; i < num_bins_; ++i) {
                    cumulative += histogram_[static_cast<size_t>(i)];
                    if (cumulative >= target) {
                        return min_val_ + (static_cast<float>(i) + 0.5f) * bin_width;
                    }
                }
                return max_val_;
            };

            const double percentile = static_cast<double>(percentile_);
            const float upper = quantile_from_low(percentile);
            const double lower_quantile = 100.0 - percentile;
            const float lower = (lower_quantile <= 0.0) ? min_val_ : quantile_from_low(lower_quantile);

            float scale;
            float zero_point;
            if (symmetric_) {
                const float abs_max = std::max(std::abs(lower), std::abs(upper));
                scale = stabilized_scale(abs_max / 127.0f, -abs_max, abs_max);
                zero_point = 0.0f;
            } else {
                scale = stabilized_scale((upper - lower) / 254.0f, lower, upper);
                zero_point = (lower + upper) * 0.5f;
                if (!std::isfinite(zero_point)) {
                    zero_point = 0.0f;
                }
            }

            return CalibrationResult(scale, zero_point, symmetric_, min_val_, max_val_);
        }

        float HistogramCalibrator::find_threshold_percentile(float percentile) {
            uint64_t total = 0;
            for (uint32_t count : histogram_) {
                total += count;
            }

            uint64_t target = static_cast<uint64_t>(total * percentile / 100.0f);

            float range = max_val_ - min_val_;
            float bin_width = range / num_bins_;

            uint64_t cumulative = 0;
            for (int i = 0; i < num_bins_; ++i) {
                cumulative += histogram_[i];
                if (cumulative >= target) {
                    return min_val_ + (i + 0.5f) * bin_width;
                }
            }

            return max_val_;
        }

        void HistogramCalibrator::save_cache(const std::string& path) const {
            std::ofstream file(path, std::ios::binary);
            if (file.is_open()) {
                file.write(reinterpret_cast<const char*>(&num_bins_), sizeof(int));
                file.write(reinterpret_cast<const char*>(&min_val_), sizeof(float));
                file.write(reinterpret_cast<const char*>(&max_val_), sizeof(float));
                file.write(reinterpret_cast<const char*>(histogram_.data()), num_bins_ * sizeof(uint32_t));
            }
        }

        void HistogramCalibrator::load_cache(const std::string& path) {
            CacheFile cache(path, "HistogramCalibrator::load_cache");
            if (!cache.is_open()) {
                return;
            }
            if (cache.remaining() < sizeof(int) + sizeof(float) * 2) {
                throw std::runtime_error("HistogramCalibrator::load_cache: truncated cache header");
            }
            int num_bins = 0;
            float min_val = 0.0f;
            float max_val = 0.0f;
            cache.read_exact(&num_bins, sizeof(num_bins));
            cache.read_exact(&min_val, sizeof(min_val));
            cache.read_exact(&max_val, sizeof(max_val));
            if (num_bins <= 0) {
                throw std::runtime_error("HistogramCalibrator::load_cache: num_bins must be positive");
            }
            const size_t bin_count = static_cast<size_t>(num_bins);
            if (bin_count > std::numeric_limits<size_t>::max() / sizeof(uint32_t) || bin_count * sizeof(uint32_t) != cache.remaining()) {
                throw std::runtime_error("HistogramCalibrator::load_cache: bin count does not match cache file payload");
            }
            std::vector<uint32_t> histogram(bin_count);
            cache.read_exact(histogram.data(), histogram.size() * sizeof(uint32_t));
            cache.require_empty();
            num_bins_ = num_bins;
            min_val_ = min_val;
            max_val_ = max_val;
            histogram_ = std::move(histogram);
        }

        MSECalibrator::MSECalibrator(bool symmetric)
            : symmetric_(symmetric),
              min_val_(0.0f),
              max_val_(0.0f),
              best_scale_(1.0f),
              best_zero_point_(0.0f) {}

        CalibrationResult MSECalibrator::calibrate(const float* data, size_t n, cudaStream_t stream) {
            // Reject null or empty input: calibration needs at least one sample.
            if (data == nullptr) {
                throw ::std::invalid_argument("calibrate: data must not be null");
            }
            if (n == 0) {
                throw ::std::invalid_argument("calibrate: n must be positive, got 0 (a calibration needs at least one sample)");
            }
            float d_min, d_max;
            cuda::compute_minmax(data, n, &d_min, &d_max, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            min_val_ = d_min;
            max_val_ = d_max;

            // MSE evaluates samples on the host; calibrate() also accepts device buffers.
            std::vector<float> host_data;
            const float* host_ptr = data;
            if (is_device_pointer(data)) {
                copy_to_host(data, n, stream, host_data);
                host_ptr = host_data.data();
            }

            float initial_scale;
            float zero_point;
            if (symmetric_) {
                const float magnitude = std::max(std::abs(min_val_), std::abs(max_val_));
                initial_scale = stabilized_scale(magnitude / 127.0f, min_val_, max_val_);
                zero_point = 0.0f;
            } else {
                const float range = max_val_ - min_val_;
                initial_scale = stabilized_scale(std::isfinite(range) && range > 0.0f ? range / 254.0f : 0.0f, min_val_, max_val_);
                zero_point = (min_val_ + max_val_) * 0.5f;
                if (!std::isfinite(zero_point)) {
                    zero_point = 0.0f;
                }
            }
            if (!std::isfinite(initial_scale) || initial_scale <= 0.0f) {
                initial_scale = 1.0f;
            }

            const size_t sample_count = std::min(n, static_cast<size_t>(10000));
            auto mse_for = [&](float scale, float zp) -> double {
                double sum = 0.0;
                for (size_t i = 0; i < sample_count; ++i) {
                    float q = std::round((host_ptr[i] - zp) / scale);
                    // Clamp to the representable int8 indices, as the kernels do; without
                    // this the search rewards scales that saturate most of the data.
                    q = std::max(-127.0f, std::min(127.0f, q));
                    const float dequantized = q * scale + zp;
                    const double err = static_cast<double>(host_ptr[i]) - static_cast<double>(dequantized);
                    sum += err * err;
                }
                return sum / static_cast<double>(sample_count);
            };

            const float factors[] = {0.125f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f, 4.0f};
            double best_mse = std::numeric_limits<double>::infinity();
            float best_scale = initial_scale;
            float best_zero_point = zero_point;
            for (const float factor : factors) {
                const float candidate = initial_scale * factor;
                if (!std::isfinite(candidate) || candidate <= 0.0f) {
                    continue;
                }
                const double mse = mse_for(candidate, zero_point);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_scale = candidate;
                }
            }

            best_scale_ = best_scale;
            best_zero_point_ = best_zero_point;

            return CalibrationResult(best_scale_, best_zero_point_, symmetric_, min_val_, max_val_);
        }

        void MSECalibrator::save_cache(const std::string& path) const {
            std::ofstream file(path, std::ios::binary);
            if (file.is_open()) {
                file.write(reinterpret_cast<const char*>(&best_scale_), sizeof(float));
                file.write(reinterpret_cast<const char*>(&best_zero_point_), sizeof(float));
            }
        }

        void MSECalibrator::load_cache(const std::string& path) {
            CacheFile cache(path, "MSECalibrator::load_cache");
            if (!cache.is_open()) {
                return;
            }
            if (cache.remaining() != sizeof(float) * 2) {
                throw std::runtime_error("MSECalibrator::load_cache: cache file must contain two floats");
            }
            float best_scale = 0.0f;
            float best_zero_point = 0.0f;
            cache.read_exact(&best_scale, sizeof(best_scale));
            cache.read_exact(&best_zero_point, sizeof(best_zero_point));
            cache.require_empty();
            best_scale_ = best_scale;
            best_zero_point_ = best_zero_point;
        }

        PerChannelCalibrator::PerChannelCalibrator(int channel_dim, bool symmetric)
            : channel_dim_(channel_dim),
              symmetric_(symmetric) {}

        CalibrationResult PerChannelCalibrator::calibrate(const float* data, size_t n, cudaStream_t stream) {
            // Reject null or empty input: calibration needs at least one sample.
            if (data == nullptr) {
                throw ::std::invalid_argument("calibrate: data must not be null");
            }
            if (n == 0) {
                throw ::std::invalid_argument("calibrate: n must be positive, got 0 (a calibration needs at least one sample)");
            }
            float d_min, d_max;
            cuda::compute_minmax(data, n, &d_min, &d_max, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            float scale, zero_point;
            if (symmetric_) {
                float abs_max = std::max(std::abs(d_min), std::abs(d_max));
                scale = abs_max / 127.0f;
                zero_point = 0.0f;
            } else {
                scale = (d_max - d_min) / 254.0f;
                zero_point = (d_min + d_max) * 0.5f;
            }

            scale = stabilized_scale(scale, d_min, d_max);
            if (!symmetric_) {
                zero_point = (d_min + d_max) * 0.5f;
                if (!std::isfinite(zero_point)) {
                    zero_point = 0.0f;
                }
            }

            return CalibrationResult(scale, zero_point, symmetric_, d_min, d_max);
        }

        std::vector<CalibrationResult> PerChannelCalibrator::calibrate_per_channel(const float* data, const std::vector<int>& shape, cudaStream_t stream) {
            if (data == nullptr) {
                throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: data must not be null");
            }
            channel_results_.clear();

            // Validate channel_dim against the shape rank.
            if (shape.empty()) {
                throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: shape must not be empty");
            }
            if (channel_dim_ < 0 || static_cast<size_t>(channel_dim_) >= shape.size()) {
                throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: channel_dim=" + ::std::to_string(channel_dim_) + " is outside a shape of rank "
                                              + ::std::to_string(shape.size()));
            }
            // Non-channel extents must be positive.
            for (size_t i = 0; i < shape.size(); ++i) {
                if (static_cast<int>(i) == channel_dim_) {
                    continue;
                }
                if (shape[i] <= 0) {
                    throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: shape[" + ::std::to_string(i) + "]=" + ::std::to_string(shape[i])
                                                  + " must be positive");
                }
            }

            int num_channels = shape[static_cast<size_t>(channel_dim_)];
            if (num_channels <= 0) {
                throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: shape[" + ::std::to_string(channel_dim_) + "]=" + ::std::to_string(num_channels)
                                              + " must give a positive channel count");
            }
            // Compute the non-channel product in 64-bit and bound it by int.
            long long inner_size_wide = 1;
            for (size_t i = 0; i < shape.size(); ++i) {
                if (static_cast<int>(i) != channel_dim_) {
                    inner_size_wide *= shape[i];
                    if (inner_size_wide > static_cast<long long>(std::numeric_limits<int>::max())) {
                        throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: the inner extents multiply to " + ::std::to_string(inner_size_wide)
                                                      + ", past the " + ::std::to_string(std::numeric_limits<int>::max()) + " the element count is carried in");
                    }
                }
            }
            const int inner_size = static_cast<int>(inner_size_wide);

            // Total element count and channel stride in the row-major layout. The
            // channel is not necessarily the outermost or contiguous dimension.
            size_t total = 1;
            for (const int extent : shape) {
                if (extent <= 0) {
                    throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: every extent must be positive");
                }
                const size_t count = static_cast<size_t>(extent);
                if (total > std::numeric_limits<size_t>::max() / count) {
                    throw ::std::invalid_argument("PerChannelCalibrator::calibrate_per_channel: shape element count overflows size_t");
                }
                total *= count;
            }
            size_t channel_stride = 1;
            for (size_t i = static_cast<size_t>(channel_dim_) + 1; i < shape.size(); ++i) {
                channel_stride *= static_cast<size_t>(shape[i]);
            }

            std::vector<float> host_data;
            const float* host_ptr = data;
            if (is_device_pointer(data)) {
                copy_to_host(data, total, stream, host_data);
                host_ptr = host_data.data();
            }

            std::vector<std::vector<float>> buckets(static_cast<size_t>(num_channels));
            for (auto& bucket : buckets) {
                bucket.reserve(static_cast<size_t>(inner_size));
            }
            for (size_t idx = 0; idx < total; ++idx) {
                const size_t channel = (idx / channel_stride) % static_cast<size_t>(num_channels);
                buckets[channel].push_back(host_ptr[idx]);
            }

            for (int c = 0; c < num_channels; ++c) {
                const auto& bucket = buckets[static_cast<size_t>(c)];
                channel_results_.push_back(calibrate(bucket.data(), bucket.size(), stream));
            }

            return channel_results_;
        }

        void PerChannelCalibrator::save_cache(const std::string& path) const {
            std::ofstream file(path, std::ios::binary);
            if (file.is_open()) {
                int num_channels = static_cast<int>(channel_results_.size());
                file.write(reinterpret_cast<const char*>(&num_channels), sizeof(int));
                for (const auto& result : channel_results_) {
                    file.write(reinterpret_cast<const char*>(&result.scale), sizeof(float));
                    file.write(reinterpret_cast<const char*>(&result.zero_point), sizeof(float));
                }
            }
        }

        void PerChannelCalibrator::load_cache(const std::string& path) {
            CacheFile cache(path, "PerChannelCalibrator::load_cache");
            if (!cache.is_open()) {
                return;
            }
            if (cache.remaining() < sizeof(int)) {
                throw std::runtime_error("PerChannelCalibrator::load_cache: truncated cache header");
            }
            int num_channels = 0;
            cache.read_exact(&num_channels, sizeof(num_channels));
            if (num_channels < 0) {
                throw std::runtime_error("PerChannelCalibrator::load_cache: channel count must be non-negative");
            }
            const size_t channel_count = static_cast<size_t>(num_channels);
            constexpr size_t bytes_per_channel = sizeof(float) * 2;
            if (channel_count > std::numeric_limits<size_t>::max() / bytes_per_channel || channel_count * bytes_per_channel != cache.remaining()) {
                throw std::runtime_error("PerChannelCalibrator::load_cache: channel count does not match cache file payload");
            }
            std::vector<CalibrationResult> results(channel_count);
            for (size_t i = 0; i < channel_count; ++i) {
                cache.read_exact(&results[i].scale, sizeof(float));
                cache.read_exact(&results[i].zero_point, sizeof(float));
            }
            cache.require_empty();
            channel_results_ = std::move(results);
        }

    }  // namespace quantize
}  // namespace nova
