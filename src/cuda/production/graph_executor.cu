#include "cuda/production/graph_executor.h"

#include <stdexcept>
#include <string>
#include <cstring>
#include <utility>

namespace cuda::production {

    GraphExecutor::GraphExecutor() {
        CUDA_CHECK(cudaGraphCreate(&graph_, 0));
    }

    GraphExecutor::GraphExecutor(unsigned int flags) {
        CUDA_CHECK(cudaGraphCreate(&graph_, flags));
    }

    GraphExecutor::~GraphExecutor() {
        cleanup_exec();
        cleanup_graph();
    }

    GraphExecutor::GraphExecutor(GraphExecutor&& other) noexcept
        : graph_(std::exchange(other.graph_, nullptr)),
          exec_(std::exchange(other.exec_, nullptr)),
          capture_owner_(std::move(other.capture_owner_)),
          capture_stream_(std::exchange(other.capture_stream_, nullptr)),
          capturing_(std::exchange(other.capturing_, false)),
          instantiated_(std::exchange(other.instantiated_, false)),
          params_(std::move(other.params_)),
          param_nodes_(std::move(other.param_nodes_)) {}

    GraphExecutor& GraphExecutor::operator=(GraphExecutor&& other) noexcept {
        if (this != &other) {
            cleanup_exec();
            cleanup_graph();

            graph_ = std::exchange(other.graph_, nullptr);
            exec_ = std::exchange(other.exec_, nullptr);
            capture_owner_ = std::move(other.capture_owner_);
            capture_stream_ = std::exchange(other.capture_stream_, nullptr);
            capturing_ = std::exchange(other.capturing_, false);
            instantiated_ = std::exchange(other.instantiated_, false);
            params_ = std::move(other.params_);
            param_nodes_ = std::move(other.param_nodes_);
        }
        return *this;
    }

    void GraphExecutor::begin_capture(cudaStream_t stream) {
        validate_state();

        if (capturing_) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }

        capture_stream_ = stream;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capturing_ = true;
    }

    void GraphExecutor::begin_capture(cuda::stream::Stream& stream) {
        begin_capture(stream.get());
    }

    void GraphExecutor::begin_capture() {
        validate_state();
        if (capturing_) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }
        // Own the capture stream so capture_stream_ does not dangle after begin_capture() returns.
        capture_owner_.emplace();
        try {
            begin_capture(*capture_owner_);
        } catch (...) {
            capture_stream_ = nullptr;
            capture_owner_.reset();
            throw;
        }
    }

    cudaGraph_t GraphExecutor::end_capture() {
        if (!capturing_) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }

        // Release any previous graph before cudaStreamEndCapture() overwrites graph_.
        // Clear the flag even when EndCapture rejects an invalidated capture, or the
        // executor remains permanently stuck in the capturing state.
        cudaGraph_t captured = nullptr;
        const cudaError_t end_status = cudaStreamEndCapture(capture_stream_, &captured);
        capturing_ = false;
        if (end_status != cudaSuccess) {
            if (captured != nullptr) {
                (void)cudaGraphDestroy(captured);
            }
            CUDA_CHECK(end_status);
        }

        cleanup_exec();
        cleanup_graph();

        graph_ = captured;
        return graph_;
    }

    void GraphExecutor::instantiate() {
        if (instantiated_) {
            cleanup_exec();
        }

        if (graph_ == nullptr) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }

        CUDA_CHECK(cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0));
        instantiated_ = true;
    }

    void GraphExecutor::launch(cudaStream_t stream) {
        if (!instantiated_) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }

        CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    }

    void GraphExecutor::launch(cuda::stream::Stream& stream) {
        launch(stream.get());
    }

    void GraphExecutor::launch() {
        cuda::stream::Stream default_stream;
        launch(default_stream);
    }

    void GraphExecutor::update_param(size_t index, const void* param, size_t size) {
        // Reject indices past MAX_PARAMS before resizing params_.
        if (index >= MAX_PARAMS) {
            throw std::out_of_range("GraphExecutor::update_param: index " + std::to_string(index) + " is outside the " + std::to_string(MAX_PARAMS)
                                    + " parameter slots this executor holds");
        }
        if (index >= params_.size()) {
            params_.resize(index + 1);
        }

        auto& p = params_[index];
        p.resize(size);
        if (param != nullptr && size > 0) {
            std::memcpy(p.data(), param, size);
        }
    }

    void GraphExecutor::reset() {
        cleanup_exec();
        cleanup_graph();

        // Release any internally-owned capture stream and its dangling alias.
        capture_owner_.reset();
        capture_stream_ = nullptr;
        params_.clear();
        param_nodes_.clear();
        capturing_ = false;
        instantiated_ = false;

        CUDA_CHECK(cudaGraphCreate(&graph_, 0));
    }

    void GraphExecutor::validate_state() const {
        if (graph_ == nullptr) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }
    }

    void GraphExecutor::cleanup_graph() {
        if (graph_ != nullptr) {
            cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
    }

    void GraphExecutor::cleanup_exec() {
        if (exec_ != nullptr) {
            cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
        // Keep instantiated_ equal to exec_'s liveness.
        instantiated_ = false;
    }

    ScopedCapture::ScopedCapture(GraphExecutor& executor, cudaStream_t stream)
        : executor_(executor) {
        executor_.begin_capture(stream);
    }

    ScopedCapture::ScopedCapture(GraphExecutor& executor)
        : executor_(executor) {
        executor_.begin_capture();
    }

    ScopedCapture::~ScopedCapture() {
        try {
            // The executor stores the captured graph; the returned handle is unused here.
            [[maybe_unused]] cudaGraph_t captured = executor_.end_capture();
            executor_.instantiate();
        } catch (...) {
            // Destructors are noexcept; status accessors report capture failure instead.
        }
    }

}  // namespace cuda::production
