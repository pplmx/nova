#include "cuda/production/graph_executor.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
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
          param_bindings_(std::move(other.param_bindings_)) {}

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
            param_bindings_ = std::move(other.param_bindings_);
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
        param_bindings_.assign(params_.size(), std::nullopt);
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

    void GraphExecutor::ensure_param_slot(size_t index) {
        if (index >= params_.size()) {
            params_.resize(index + 1);
        }
        if (index >= param_bindings_.size()) {
            param_bindings_.resize(index + 1);
        }
    }

    void GraphExecutor::bind_kernel_param(size_t index, cudaGraphNode_t node, size_t argument_index) {
        if (index >= MAX_PARAMS) {
            throw std::out_of_range("GraphExecutor::bind_kernel_param: index " + std::to_string(index) + " is outside the " + std::to_string(MAX_PARAMS)
                                    + " parameter slots this executor holds");
        }
        validate_state();
        if (node == nullptr) {
            throw std::invalid_argument("GraphExecutor::bind_kernel_param: node must not be null");
        }

        size_t node_count = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &node_count));
        std::vector<cudaGraphNode_t> nodes(node_count);
        if (node_count > 0) {
            size_t actual_count = node_count;
            CUDA_CHECK(cudaGraphGetNodes(graph_, nodes.data(), &actual_count));
            if (std::find(nodes.begin(), nodes.begin() + static_cast<std::ptrdiff_t>(actual_count), node) == nodes.begin() + static_cast<std::ptrdiff_t>(actual_count)) {
                throw std::invalid_argument("GraphExecutor::bind_kernel_param: node does not belong to the captured graph");
            }
        } else {
            throw std::invalid_argument("GraphExecutor::bind_kernel_param: node does not belong to the captured graph");
        }

        cudaGraphNodeType node_type {};
        CUDA_CHECK(cudaGraphNodeGetType(node, &node_type));
        if (node_type != cudaGraphNodeTypeKernel) {
            throw std::invalid_argument("GraphExecutor::bind_kernel_param: node is not a kernel node");
        }

        cudaKernelNodeParams node_params {};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &node_params));
        if (node_params.func == nullptr || node_params.kernelParams == nullptr || node_params.extra != nullptr) {
            throw std::invalid_argument("GraphExecutor::bind_kernel_param: kernel node must provide kernelParams");
        }

        std::vector<size_t> argument_sizes;
        for (size_t argument = 0;; ++argument) {
            size_t offset = 0;
            size_t size = 0;
            const cudaError_t status = cudaFuncGetParamInfo(node_params.func, argument, &offset, &size);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            argument_sizes.push_back(size);
        }
        if (argument_index >= argument_sizes.size()) {
            throw std::out_of_range("GraphExecutor::bind_kernel_param: argument index " + std::to_string(argument_index) + " is outside the "
                                    + std::to_string(argument_sizes.size()) + " arguments of the bound kernel");
        }

        ParamBinding binding;
        binding.node = node;
        binding.kernel_func = node_params.func;
        binding.argument_index = argument_index;
        binding.argument_sizes = std::move(argument_sizes);
        ensure_param_slot(index);
        param_bindings_[index] = std::move(binding);
    }

    void GraphExecutor::update_param(size_t index, const void* param, size_t size) {
        // Reject indices past MAX_PARAMS before resizing params_.
        if (index >= MAX_PARAMS) {
            throw std::out_of_range("GraphExecutor::update_param: index " + std::to_string(index) + " is outside the " + std::to_string(MAX_PARAMS)
                                    + " parameter slots this executor holds");
        }

        bool bound = index < param_bindings_.size() && param_bindings_[index].has_value();
        if (!bound) {
            if (graph_ != nullptr) {
                size_t node_count = 0;
                CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &node_count));
                std::vector<cudaGraphNode_t> nodes(node_count);
                if (node_count > 0) {
                    size_t actual_count = node_count;
                    CUDA_CHECK(cudaGraphGetNodes(graph_, nodes.data(), &actual_count));
                    nodes.resize(actual_count);
                }
                std::vector<cudaGraphNode_t> kernel_nodes;
                for (cudaGraphNode_t node : nodes) {
                    cudaGraphNodeType node_type {};
                    CUDA_CHECK(cudaGraphNodeGetType(node, &node_type));
                    if (node_type == cudaGraphNodeTypeKernel) {
                        kernel_nodes.push_back(node);
                    }
                }
                if (kernel_nodes.size() == 1) {
                    try {
                        bind_kernel_param(index, kernel_nodes[0], index);
                    } catch (const std::out_of_range&) {
                        throw std::invalid_argument("GraphExecutor::update_param: cannot auto-bind slot " + std::to_string(index)
                                                    + " in a single-kernel graph; use bind_kernel_param to select a valid argument");
                    }
                } else if (!kernel_nodes.empty()) {
                    throw std::invalid_argument("GraphExecutor::update_param: parameter slot " + std::to_string(index)
                                                + " is not bound; call bind_kernel_param for multi-kernel graphs");
                }
            }
            bound = index < param_bindings_.size() && param_bindings_[index].has_value();
            if (!bound) {
                ensure_param_slot(index);
                auto& p = params_[index];
                p.resize(size);
                if (param != nullptr && size > 0) {
                    std::memcpy(p.data(), param, size);
                }
                return;
            }
        }

        const ParamBinding& binding = *param_bindings_[index];
        const size_t expected_size = binding.argument_sizes[binding.argument_index];
        if (size != expected_size) {
            throw std::invalid_argument("GraphExecutor::update_param: bound parameter " + std::to_string(index) + " expects " + std::to_string(expected_size)
                                        + " bytes but received " + std::to_string(size));
        }
        if (size > 0 && param == nullptr) {
            throw std::invalid_argument("GraphExecutor::update_param: bound parameter " + std::to_string(index) + " cannot be updated from a null pointer");
        }

        cudaKernelNodeParams current {};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(binding.node, &current));
        if (current.func != binding.kernel_func || current.kernelParams == nullptr || current.extra != nullptr) {
            throw std::invalid_argument("GraphExecutor::update_param: bound kernel node parameters are no longer compatible");
        }

        const size_t argument_count = binding.argument_sizes.size();
        std::vector<std::vector<unsigned char>> argument_storage(argument_count);
        std::vector<void*> argument_pointers(argument_count, nullptr);
        for (size_t argument = 0; argument < argument_count; ++argument) {
            const size_t argument_size = binding.argument_sizes[argument];
            argument_storage[argument].resize(argument_size);
            if (argument == binding.argument_index) {
                if (size > 0) {
                    std::memcpy(argument_storage[argument].data(), param, size);
                }
            } else if (argument_size > 0) {
                std::memcpy(argument_storage[argument].data(), current.kernelParams[argument], argument_size);
            }
            argument_pointers[argument] = argument_storage[argument].data();
        }

        cudaKernelNodeParams updated = current;
        updated.kernelParams = argument_pointers.data();
        updated.extra = nullptr;

        std::vector<unsigned char> new_params(size);
        if (size > 0) {
            std::memcpy(new_params.data(), param, size);
        }

        if (exec_ != nullptr) {
            CUDA_CHECK(cudaGraphExecKernelNodeSetParams(exec_, binding.node, &updated));
            const cudaError_t node_status = cudaGraphKernelNodeSetParams(binding.node, &updated);
            if (node_status != cudaSuccess) {
                (void)cudaGraphExecKernelNodeSetParams(exec_, binding.node, &current);
                (void)cudaGetLastError();
                throw device::CudaException(node_status, __FILE__, __LINE__);
            }
        } else {
            CUDA_CHECK(cudaGraphKernelNodeSetParams(binding.node, &updated));
        }

        params_[index].swap(new_params);
    }

    void GraphExecutor::reset() {
        cleanup_exec();
        cleanup_graph();

        // Release any internally-owned capture stream and its dangling alias.
        capture_owner_.reset();
        capture_stream_ = nullptr;
        params_.clear();
        param_bindings_.clear();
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
