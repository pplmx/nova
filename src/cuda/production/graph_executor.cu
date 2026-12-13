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
        // Own the capture stream inside the executor. A stack-local Stream here
        // would be destroyed when begin_capture() returns, leaving capture_stream_
        // dangling; end_capture() then passes a destroyed stream handle to
        // cuStreamEndCapture (use-after-free -> SIGSEGV inside libcuda).
        capture_owner_.emplace();
        begin_capture(*capture_owner_);
    }

    cudaGraph_t GraphExecutor::end_capture() {
        if (!capturing_) {
            throw device::CudaException(cudaErrorInvalidValue, __FILE__, __LINE__);
        }

        // Release the graph this executor was holding before overwriting graph_.
        // cudaStreamEndCapture() writes a NEW graph into graph_, so on a second
        // capture over the same executor (reset() creates one, and capturing twice
        // without reset() does too) the previous graph was simply dropped: the
        // destructor then destroyed only the newest one. LeakSanitizer on
        // GraphExecutorTest.ReuseAfterReset reports it as two direct leaks of 352
        // bytes, one from the constructor and one from reset().
        cudaGraph_t captured = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(capture_stream_, &captured));
        capturing_ = false;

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
        // MAX_PARAMS bounds the parameter slots this class advertises, and nothing consulted it:
        // `params_.resize(index + 1)` grew the vector to whatever the caller asked for, so an index
        // of a million allocated a million entries and an index of SIZE_MAX wrapped to a resize of
        // 0. A slot past the declared maximum is not a parameter, so it is reported rather than
        // created.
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
        // end_capture() releases the old executable before storing the new graph, but the flag
        // stayed true: is_instantiated() then reported a live executable that did not exist, and
        // launch() skipped its explicit not-instantiated guard and called cudaGraphLaunch with
        // nullptr. Keep the flag equal to the pointer's liveness here, where the pointer is
        // released, so every caller gets the same invariant.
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
            // end_capture() hands back the captured graph for the caller to use; here it is
            // released into the executor's own state and the handle has no consumer, which
            // is why it is discarded explicitly rather than left to -Wunused-result.
            [[maybe_unused]] cudaGraph_t captured = executor_.end_capture();
            executor_.instantiate();
        } catch (...) {
            // Destructors are implicitly noexcept; letting end_capture's failure escape would
            // call std::terminate. A capture that ends badly leaves the executor in a state its
            // own status accessors report, which is where the caller can see it — not through
            // an exception thrown from a scope exit.
        }
    }

}  // namespace cuda::production
