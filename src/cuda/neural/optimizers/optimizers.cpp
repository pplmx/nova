/**
 * @file optimizers.cpp
 * @brief Optimizer implementations (milestone v2.27)
 *
 * The per-element compute now runs on device (see optimizers_kernels.cu): AdamW
 * and LAMB m/v are device buffers updated by fused kernels, the gradient norm
 * uses a device reduction, and clipping scales on device — removing the D2H/H2D
 * full round-trips the host loops previously did. LAMB's layer-adaptation ratio
 * (phi_1/phi_2) is a host-computed scalar passed to the fused kernel
 * (v2.31), so the per-element update runs on device like AdamW's.
 */

#include "cuda/neural/optimizers/optimizers.h"

#include "cuda/device/error.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cuda::neural::optimizers {

    AdamWOptimizer::AdamWOptimizer(const OptimizerConfig& config)
        : config_(config),
          m_data_(),
          v_data_(),
          initialized_(false) {}

    AdamWOptimizer::~AdamWOptimizer() = default;

    void AdamWOptimizer::step(float* params, const float* grads, size_t num_elements, int step, cudaStream_t stream) {
        // The bias correction is lr * sqrt(1 - beta2^step) / (1 - beta1^step), so step 0 makes
        // the denominator exactly 0 and step < 0 makes std::pow return a value the correction
        // cannot use. Both produced a NaN scale that the device kernel applied to every
        // parameter: measured, all four elements of a buffer became NaN and
        // cudaDeviceSynchronize still returned cudaSuccess, so the caller's only signal was a
        // training run that silently diverged. Reject the argument where it is still visible.
        if (step < 1) {
            throw std::invalid_argument("AdamWOptimizer::step: step must be >= 1 (it is the bias-correction exponent)");
        }
        if (!initialized_) {
            m_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            v_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
            initialized_ = true;
        }
        // Grow guard: previous rounds only allocated on the first step, so a later
        // LARGER num_elements fed adamw_step_device a smaller m/v pair — an
        // out-of-bounds device read/write (silent corruption or SEGV)
        // plus uninitialized moment state for the grown region. Mirror LAMB's
        // reallocate-and-zero-fill so a grown parameter buffer resumes cold.
        if (m_data_->size() < num_elements) {
            m_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            v_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
        }

        float lr = config_.learning_rate;
        float beta1 = config_.beta1;
        float beta2 = config_.beta2;
        float eps = config_.epsilon;
        float wd = config_.weight_decay;

        float beta1_pow = std::pow(beta1, step);
        float beta2_pow = std::pow(beta2, step);

        // lr_t must be the plain learning rate. It used to be
        //
        //     lr * std::sqrt(1 - beta2_pow) / (1 - beta1_pow)
        //
        // while adamw_step_kernel ALSO divides by (1 - beta1_pow) and sqrt(1 - beta2_pow) when it
        // forms m_hat and v_hat -- so the bias correction was applied twice and the effective step
        // came out far too small.
        //
        // Measured with lr 0.1, beta1 0.9, beta2 0.999, constant gradient 1.0 on a single
        // parameter starting at 1.0: the first step moved the parameter to 0.968377 where the
        // textbook update moves it to 0.9, and the third landed on 0.924645 instead of 0.697303.
        // The error grows with the step count because 1 - beta1^t shrinks.
        //
        // The test did not catch it: AdamWDeviceMatchesHostFormula compares the device against
        // host_adamw() in the test file, which carried the identical double correction, so the two
        // agreed on the wrong answer. Both are corrected together.
        (void)beta2_pow;
        float lr_t = lr;

        // The update runs entirely on device (v2.27): no D2H/H2D round-trip.
        detail::adamw_step_device(params, grads, m_data_->data(), v_data_->data(), num_elements, lr_t, beta1, beta2, eps, wd, beta1_pow, beta2_pow, stream);
    }

    void AdamWOptimizer::set_learning_rate(float lr) {
        config_.learning_rate = lr;
    }

    void AdamWOptimizer::set_weight_decay(float wd) {
        config_.weight_decay = wd;
    }

    void AdamWOptimizer::zero_momentum() {
        if (m_data_) {
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
        }
    }

    size_t AdamWOptimizer::momentum_capacity() const {
        return m_data_ ? m_data_->size() : 0;
    }

    void AdamWOptimizer::copy_moments_to(float* m, float* v, size_t n, cudaStream_t stream) const {
        (void)stream;
        if (n != momentum_capacity()) {
            throw std::invalid_argument("AdamWOptimizer::copy_moments_to: n must equal the moment capacity");
        }
        if (n == 0) {
            return;
        }
        m_data_->copy_to(m, n);
        v_data_->copy_to(v, n);
    }

    void AdamWOptimizer::copy_moments_from(const float* m, const float* v, size_t n, cudaStream_t stream) {
        (void)stream;
        if (n == 0) {
            // A zero-size restore means "the saved optimizer was fresh": reset
            // whatever moments this optimizer already holds so a restored fresh
            // checkpoint leaves it cold, matching the original.
            zero_momentum();
            return;
        }
        if (momentum_capacity() > n) {
            throw std::invalid_argument(
                "AdamWOptimizer::copy_moments_from: n below the existing capacity "
                "would leave a stale tail the next step() reads");
        }
        if (!initialized_ || momentum_capacity() < n) {
            m_data_ = std::make_unique<cuda::memory::Buffer<float>>(n);
            v_data_ = std::make_unique<cuda::memory::Buffer<float>>(n);
            initialized_ = true;
            // copy_from below overwrites every element — no zero-fill needed here
            // (step()'s own fresh-allocation path still zero-fills).
        }
        m_data_->copy_from(m, n);
        v_data_->copy_from(v, n);
    }

    LAMBOptimizer::LAMBOptimizer(const LAMBConfig& config)
        : config_(config),
          m_data_(),
          v_data_(),
          initialized_(false) {}

    LAMBOptimizer::~LAMBOptimizer() {}

    void LAMBOptimizer::step(float* params, const float* grads, size_t num_elements, int step, float* layer_norm_1, float* layer_norm_2, cudaStream_t stream) {
        // Same bias-correction denominator as AdamW: step 0 divides by zero and step < 0 feeds
        // std::pow a value it cannot use, both of which reach the kernel as a NaN scale.
        if (step < 1) {
            throw std::invalid_argument("LAMBOptimizer::step: step must be >= 1 (it is the bias-correction exponent)");
        }
        if (!initialized_) {
            m_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            v_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
            initialized_ = true;
        }
        if (m_data_->size() < num_elements) {
            m_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            v_data_ = std::make_unique<cuda::memory::Buffer<float>>(num_elements);
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
        }

        // Host-computed layer-adaptation ratio (phi_1/phi_2): a scalar, passed to
        // the device kernel as an argument (v2.31 — the math itself runs on device).
        float rtw = 0.0f;
        if (config_.use_layer_adaptation && layer_norm_1 && layer_norm_2) {
            const float phi_1 = *layer_norm_1;
            const float phi_2 = *layer_norm_2;
            if (phi_1 > 0.0f && phi_2 > 0.0f) {
                rtw = phi_1 / phi_2;
            }
        }
        if (rtw == 0.0f) {
            rtw = 1.0f;
        }

        const float beta1_pow = std::pow(config_.beta1, step);
        const float beta2_pow = std::pow(config_.beta2, step);

        detail::lamb_step_device(params,
                                 grads,
                                 m_data_->data(),
                                 v_data_->data(),
                                 num_elements,
                                 config_.learning_rate,
                                 config_.beta1,
                                 config_.beta2,
                                 config_.epsilon,
                                 config_.weight_decay,
                                 beta1_pow,
                                 beta2_pow,
                                 rtw,
                                 config_.clamp_value,
                                 config_.use_layer_adaptation,
                                 stream);
    }

    void LAMBOptimizer::set_learning_rate(float lr) {
        config_.learning_rate = lr;
    }

    void LAMBOptimizer::zero_momentum() {
        if (m_data_) {
            m_data_->fill(0.0f);
            v_data_->fill(0.0f);
        }
    }

    float clip_gradients(float* grads, size_t num_elements, const GradientClipConfig& config, cudaStream_t stream) {
        float norm = compute_gradient_norm(grads, num_elements, config.norm_type, stream);

        if (norm > config.max_norm) {
            float scale = config.max_norm / norm;
            detail::clip_device(grads, num_elements, scale, stream);
        }

        return norm;
    }

    float compute_gradient_norm(const float* grads, size_t num_elements, GradientClipConfig::NormType norm_type, cudaStream_t stream) {
        // Device reduction (v2.27): no D2H of the full gradient.
        return detail::gradient_norm_device(grads, num_elements, norm_type, stream);
    }

    GradientClipper::GradientClipper(const GradientClipConfig& config)
        : config_(config) {}

    float GradientClipper::clip(float* grads, size_t num_elements, cudaStream_t stream) {
        return clip_gradients(grads, num_elements, config_, stream);
    }

    float GradientClipper::compute_norm(const float* grads, size_t num_elements, cudaStream_t stream) {
        return compute_gradient_norm(grads, num_elements, config_.norm_type, stream);
    }

    void GradientClipper::set_max_norm(float max_norm) {
        config_.max_norm = max_norm;
    }

}  // namespace cuda::neural::optimizers
