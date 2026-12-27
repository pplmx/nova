/**
 * @file pipeline_scheduler.cpp
 * @brief Pipeline scheduler implementation
 */

#include "cuda/pipeline/pipeline_scheduler.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cuda::pipeline {

    PipelineScheduler::PipelineScheduler(::cuda::nccl::NcclContext& ctx, int num_stages, int num_microbatches, int microbatch_size)
        : ctx_(ctx),
          num_stages_(num_stages),
          num_microbatches_(num_microbatches),
          microbatch_size_(microbatch_size),
          schedule_type_(ScheduleType::OneForwardOneBackward) {
        // Positive counts are required for every derived value to be meaningful.
        if (num_stages <= 0) {
            throw std::invalid_argument("PipelineScheduler: num_stages must be positive, got " + std::to_string(num_stages));
        }
        if (num_microbatches <= 0) {
            throw std::invalid_argument("PipelineScheduler: num_microbatches must be positive, got " + std::to_string(num_microbatches));
        }
        if (microbatch_size <= 0) {
            throw std::invalid_argument("PipelineScheduler: microbatch_size must be positive, got " + std::to_string(microbatch_size));
        }
        CUDA_CHECK(cudaGetDevice(&device_));
        CUDA_CHECK(cudaEventCreate(&completion_event_));
    }

    PipelineScheduler::~PipelineScheduler() {
        // Not using CUDA_CHECK here: throwing in a destructor is undefined behavior.
        int previous_device = -1;
        const bool have_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        if (!have_previous) {
            (void)cudaGetLastError();
        }
        bool switched = false;
        if (have_previous && previous_device != device_) {
            if (cudaSetDevice(device_) == cudaSuccess) {
                switched = true;
            } else {
                (void)cudaGetLastError();
            }
        }
        if (completion_event_ != nullptr && cudaEventDestroy(completion_event_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (switched && cudaSetDevice(previous_device) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }

    void PipelineScheduler::set_forward_fn(ForwardFn fn) {
        forward_fn_ = std::move(fn);
    }

    void PipelineScheduler::set_backward_fn(BackwardFn fn) {
        backward_fn_ = std::move(fn);
    }

    void PipelineScheduler::set_schedule_type(ScheduleType type) {
        schedule_type_ = type;
    }

    void PipelineScheduler::run() {
        completed_ = false;
        if (schedule_type_ == ScheduleType::OneForwardOneBackward) {
            schedule_1f1b();
        } else {
            schedule_interleaved();
        }

        // Callbacks run on the caller's active device. Record the completion event on that
        // device so wait() synchronizes the stream where the pipeline work actually ran.
        int execution_device = -1;
        CUDA_CHECK(cudaGetDevice(&execution_device));
        if (completion_event_ == nullptr) {
            CUDA_CHECK(cudaEventCreate(&completion_event_));
            device_ = execution_device;
        } else if (device_ != execution_device) {
            // Destroy the previous event on its owning device, then create a new one on the
            // execution device. The constructor still creates an event eagerly so allocation
            // failures surface at construction time.
            CUDA_CHECK(cudaSetDevice(device_));
            const cudaError_t destroy_status = cudaEventDestroy(completion_event_);
            completion_event_ = nullptr;
            (void)cudaGetLastError();
            CUDA_CHECK(cudaSetDevice(execution_device));
            CUDA_CHECK(destroy_status);
            CUDA_CHECK(cudaEventCreate(&completion_event_));
            device_ = execution_device;
        }
        CUDA_CHECK(cudaEventRecord(completion_event_, 0));
        completed_ = true;
    }

    void PipelineScheduler::wait() {
        if (!completed_) {
            return;
        }
        int previous_device = -1;
        CUDA_CHECK(cudaGetDevice(&previous_device));
        struct DeviceRestore {
            int previous;
            bool active;
            ~DeviceRestore() {
                if (active && cudaSetDevice(previous) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        } restore {previous_device, previous_device != device_};
        if (previous_device != device_) {
            CUDA_CHECK(cudaSetDevice(device_));
        }
        CUDA_CHECK(cudaEventSynchronize(completion_event_));
    }

    void PipelineScheduler::schedule_1f1b() {
        if (!forward_fn_ || !backward_fn_) {
            return;
        }

        int K = num_stages_;
        int M = num_microbatches_;

        // Coverage contract: every (stage, microbatch) runs forward once in
        // pipeline order and backward once in reverse.
        for (int stage = 0; stage < K; ++stage) {
            for (int mb = 0; mb < M; ++mb) {
                run_forward(stage, mb);
            }
        }
        for (int stage = K - 1; stage >= 0; --stage) {
            for (int mb = M - 1; mb >= 0; --mb) {
                run_backward(stage, mb);
            }
        }
    }

    void PipelineScheduler::schedule_interleaved() {
        if (!forward_fn_ || !backward_fn_) {
            return;
        }

        int K = num_stages_;
        int M = num_microbatches_;
        int num_chunks = K;

        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            for (int mb = chunk; mb < M; mb += num_chunks) {
                for (int stage = 0; stage < K; ++stage) {
                    run_forward(stage, mb);
                }
            }

            for (int mb = chunk; mb < M; mb += num_chunks) {
                for (int stage = K - 1; stage >= 0; --stage) {
                    run_backward(stage, mb);
                }
            }
        }
    }

    void PipelineScheduler::run_forward(int stage, int microbatch) {
        if (forward_fn_ && stage >= 0 && stage < num_stages_ && microbatch >= 0 && microbatch < num_microbatches_) {
            forward_fn_(stage, microbatch);
        }
    }

    void PipelineScheduler::run_backward(int stage, int microbatch) {
        if (backward_fn_ && stage >= 0 && stage < num_stages_ && microbatch >= 0 && microbatch < num_microbatches_) {
            backward_fn_(stage, microbatch);
        }
    }

    int PipelineScheduler::num_stages() const {
        return num_stages_;
    }

    int PipelineScheduler::num_microbatches() const {
        return num_microbatches_;
    }

    int PipelineScheduler::microbatch_size() const {
        return microbatch_size_;
    }

    float PipelineScheduler::bubble_overhead_percent() const {
        if (num_stages_ <= 1) {
            return 0.0f;
        }

        int K = num_stages_;
        int M = num_microbatches_;

        float total_slots = static_cast<float>(M + K - 1);
        float bubble_slots = static_cast<float>(K - 1);
        float bubble_percent = (bubble_slots / total_slots) * 100.0f;

        return bubble_percent;
    }

    int recommend_microbatches(int num_stages) {
        constexpr int MIN_MICROBATCHES = 4;
        int recommended = num_stages * MIN_MICROBATCHES;
        return std::max(recommended, 16);
    }

}  // namespace cuda::pipeline
