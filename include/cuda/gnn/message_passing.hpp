/**
 * @file message_passing.hpp
 * @brief GNN message passing implementations
 * @defgroup message_passing Message Passing
 * @ingroup gnn
 *
 * Provides message passing primitives for Graph Neural Networks:
 * - Generic message/aggregate functions
 * - GCN aggregation and propagation
 * - GraphSAGE-style operations
 *
 * Example usage:
 * @code
 * MessagePassing mp;
 * mp.gcn_aggregate(graph, node_features, output);
 * @endcode
 *
 * @see sampling.hpp For graph sampling
 * @see attention.hpp For attention mechanisms
 */

#ifndef NOVA_CUDA_GNN_MESSAGE_PASSING_HPP
#define NOVA_CUDA_GNN_MESSAGE_PASSING_HPP

#include <cuda/gnn/graph.hpp>
#include <utility>
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nova {
    namespace gnn {

        /** @brief Message function: src_feat -> message */
        using MessageFunction = std::function<float(float src_feat, float dst_feat)>;

        /** @brief Aggregation function: messages -> aggregated value */
        using AggregateFunction = std::function<float(const std::vector<float>& messages)>;

        /**
         * @brief Message passing GNN layer
         * @class MessagePassing
         * @ingroup message_passing
         */
        class MessagePassing {
        public:
            /** @brief Default constructor */
            MessagePassing() = default;

            /** @brief Set custom message function */
            void set_message_function(MessageFunction fn) { message_fn_ = std::move(fn); }

            /** @brief Set custom aggregate function */
            void set_aggregate_function(AggregateFunction fn) { aggregate_fn_ = std::move(fn); }

            /**
             * @brief Generic message passing forward
             * @param graph Adjacency matrix
             * @param node_features Input node features
             * @param[out] output Aggregated features
             */
            void forward(const Graph& graph, const float* node_features, float* output);

            /**
             * @brief GCN-style aggregation
             *
             * Computes, for each node i:
             *
             *     output[i] = sum over neighbours j of node_features[j]
             *                 / sqrt(degree(i) + 1)
             *
             * Unlike standard GCN normalisation, the divisor uses the receiving node's degree
             * only, there is no self-loop (isolated nodes output 0), and `+ 1` is a damping
             * term. For true D^-1/2 (A + I) D^-1/2 normalisation, pre-scale the CSR matrix and
             * add the diagonal before calling.
             *
             * @param graph Adjacency matrix
             * @param node_features Input node features, one per node
             * @param[out] output Aggregated features, one per node
             */
            void gcn_aggregate(const Graph& graph, const float* node_features, float* output);

            /**
             * @brief GCN-style propagation
             *
             * Applies gcn_aggregate() @p hops times. hops=0 copies the input through
             * unchanged, and a negative count throws. See gcn_aggregate() for the
             * normalisation this uses at each step.
             *
             * @param graph Adjacency matrix
             * @param node_features Input node features, one per node
             * @param[out] output Output features, one per node
             * @param hops Number of aggregation rounds; must not be negative
             */
            void gcn_propagate(const Graph& graph, const float* node_features, float* output, int hops = 1);

        private:
            MessageFunction message_fn_;
            AggregateFunction aggregate_fn_;

            /// Rejects a graph whose column indices lie outside [0, num_rows()).
            static void require_columns_within_nodes(const Graph& graph);
        };

        inline void MessagePassing::require_columns_within_nodes(const Graph& graph) {
            const int num_nodes = graph.num_rows();
            for (int node = 0; node < num_nodes; ++node) {
                const int begin = graph.row_offsets()[node];
                const int end = graph.row_offsets()[node + 1];
                for (int idx = begin; idx < end; ++idx) {
                    const int neighbor = graph.col_indices()[idx];
                    if (neighbor < 0 || neighbor >= num_nodes) {
                        throw std::out_of_range("MessagePassing: row " + std::to_string(node) + " references column " + std::to_string(neighbor) + ", outside [0, "
                                                + std::to_string(num_nodes) + ")");
                    }
                }
            }
        }

        inline void MessagePassing::forward(const Graph& graph, const float* node_features, float* output) {
            if (node_features == nullptr || output == nullptr) {
                throw std::invalid_argument("MessagePassing::forward: node_features and output must not be null");
            }
            require_columns_within_nodes(graph);

            int num_nodes = graph.num_rows();

            for (int i = 0; i < num_nodes; ++i) {
                std::vector<float> messages;

                for (int idx = graph.row_offsets()[i]; idx < graph.row_offsets()[i + 1]; ++idx) {
                    int neighbor = graph.col_indices()[idx];
                    float msg;

                    if (message_fn_) {
                        msg = message_fn_(node_features[neighbor], node_features[i]);
                    } else {
                        msg = node_features[neighbor];
                    }

                    messages.push_back(msg);
                }

                if (aggregate_fn_ && !messages.empty()) {
                    output[i] = aggregate_fn_(messages);
                } else if (!messages.empty()) {
                    float sum = 0.0f;
                    for (float m : messages) {
                        sum += m;
                    }
                    output[i] = sum;
                } else {
                    output[i] = 0.0f;
                }
            }
        }

        inline void MessagePassing::gcn_aggregate(const Graph& graph, const float* node_features, float* output) {
            if (node_features == nullptr || output == nullptr) {
                throw std::invalid_argument("MessagePassing::gcn_aggregate: node_features and output must not be null");
            }
            require_columns_within_nodes(graph);

            int num_nodes = graph.num_rows();

            for (int i = 0; i < num_nodes; ++i) {
                float sum = 0.0f;
                int degree = graph.row_offsets()[i + 1] - graph.row_offsets()[i];

                for (int idx = graph.row_offsets()[i]; idx < graph.row_offsets()[i + 1]; ++idx) {
                    int neighbor = graph.col_indices()[idx];
                    sum += node_features[neighbor];
                }

                output[i] = (degree > 0) ? (sum / std::sqrt(static_cast<float>(degree + 1))) : 0.0f;
            }
        }

        inline void MessagePassing::gcn_propagate(const Graph& graph, const float* node_features, float* output, int hops) {
            // hops is the number of aggregation rounds; 0 copies input through unchanged.
            if (node_features == nullptr || output == nullptr) {
                throw std::invalid_argument("MessagePassing::gcn_propagate: node_features and output must not be null");
            }
            if (hops < 0) {
                throw std::invalid_argument("MessagePassing::gcn_propagate: hops must not be negative, got " + std::to_string(hops));
            }
            // Graph is unchanged between hops, so validate columns once.
            require_columns_within_nodes(graph);
            if (hops == 0) {
                std::copy(node_features, node_features + graph.num_rows(), output);
                return;
            }
            if (hops == 1) {
                gcn_aggregate(graph, node_features, output);
                return;
            }

            std::vector<float> temp(node_features, node_features + graph.num_rows());
            std::vector<float> next(graph.num_rows());

            gcn_aggregate(graph, temp.data(), next.data());

            for (int h = 2; h <= hops; ++h) {
                gcn_aggregate(graph, next.data(), temp.data());
                std::copy(temp.begin(), temp.end(), next.begin());
            }

            std::copy(next.begin(), next.end(), output);
        }

    }  // namespace gnn
}  // namespace nova

#endif  // NOVA_CUDA_GNN_MESSAGE_PASSING_HPP
