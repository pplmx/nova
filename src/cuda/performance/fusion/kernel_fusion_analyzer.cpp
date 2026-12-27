#include <cuda/performance/fusion/kernel_fusion_analyzer.h>
#include <cuda/performance/fusion/fusion_patterns.h>

#include <algorithm>
#include <cctype>
#include <cmath>

namespace cuda::performance::fusion {

    std::vector<FusionPattern> KernelFusionAnalyzer::get_known_patterns() {
        // Delegate to the single source of truth in fusion_patterns.cpp so the two
        // definitions can't drift apart. Caller gets a copy (FusionPattern is a
        // small POD-ish struct) so KernelFusionAnalyzer can still own its
        // patterns_ member safely.
        return FusionPatterns::all();
    }

    KernelFusionAnalyzer::KernelFusionAnalyzer() {
        patterns_ = get_known_patterns();
    }

    void KernelFusionAnalyzer::add_operation(const Operation& op) {
        operations_.push_back(op);
    }

    void KernelFusionAnalyzer::add_operations(const std::vector<Operation>& ops) {
        operations_.insert(operations_.end(), ops.begin(), ops.end());
    }

    void KernelFusionAnalyzer::clear() {
        operations_.clear();
    }

    std::vector<FusionOpportunity> KernelFusionAnalyzer::detect_opportunities() const {
        return detect_opportunities(operations_);
    }

    std::vector<FusionOpportunity> KernelFusionAnalyzer::detect_opportunities(const std::vector<Operation>& ops) const {
        std::vector<FusionOpportunity> opportunities;

        for (size_t i = 0; i + 1 < ops.size(); ++i) {
            const auto& op1 = ops[i];

            auto applicable_patterns = get_applicable_patterns(op1);
            for (const auto& pattern : applicable_patterns) {
                if (matches_pattern(ops, i, pattern)) {
                    opportunities.emplace_back(ops, i, pattern);
                }
            }
        }

        return opportunities;
    }

    std::vector<FusionPattern> KernelFusionAnalyzer::get_applicable_patterns(const Operation& op) const {
        std::vector<FusionPattern> applicable;

        for (const auto& pattern : patterns_) {
            if (!pattern.ops.empty() && pattern.ops[0] == op.type) {
                applicable.push_back(pattern);
            }
        }

        return applicable;
    }

    bool KernelFusionAnalyzer::matches_pattern(const std::vector<Operation>& ops, size_t start, const FusionPattern& pattern) const {
        if (pattern.ops.size() < 2) {
            return false;
        }

        // The whole pattern must be present op-for-op starting at `start`.
        if (start + pattern.ops.size() > ops.size()) {
            return false;
        }

        for (size_t k = 0; k < pattern.ops.size(); ++k) {
            if (ops[start + k].type != pattern.ops[k]) {
                return false;
            }
        }

        return true;
    }

    FusionOpportunity::FusionOpportunity(const Operation& first, const Operation& second, const FusionPattern& pattern, size_t index)
        : first_op_(first),
          second_op_(second),
          pattern_(pattern),
          location_index_(index),
          combined_latency_ns_(first.latency_ns + second.latency_ns),
          total_flops_(first.flops + second.flops),
          total_bytes_(first.bytes_accessed + second.bytes_accessed) {}

    FusionOpportunity::FusionOpportunity(const std::vector<Operation>& operations, size_t start, const FusionPattern& pattern)
        : pattern_(pattern),
          location_index_(start) {
        const size_t count = std::min(pattern.ops.size(), start < operations.size() ? operations.size() - start : size_t {0});
        if (count > 0) {
            first_op_ = operations[start];
        }
        if (count > 1) {
            second_op_ = operations[start + 1];
        }
        for (size_t k = 0; k < count; ++k) {
            combined_latency_ns_ += operations[start + k].latency_ns;
            total_flops_ += operations[start + k].flops;
            total_bytes_ += operations[start + k].bytes_accessed;
        }
    }

    uint64_t FusionOpportunity::combined_latency_ns() const {
        return combined_latency_ns_;
    }

    uint64_t FusionOpportunity::potential_latency_saved_ns() const {
        uint64_t combined = combined_latency_ns();
        double speedup = pattern_.estimated_speedup;
        if (speedup > 1.0) {
            return combined - static_cast<uint64_t>(combined / speedup);
        }
        return 0;
    }

    double FusionOpportunity::arithmetic_intensity() const {
        if (total_bytes_ == 0) {
            return 0.0;
        }
        return static_cast<double>(total_flops_) / static_cast<double>(total_bytes_);
    }

    namespace {

        /// True when `keyword` starts a word in `text`. Only the start must be a boundary so
        /// inflections like "multiply" match while "accumulate" does not.
        bool contains_word(const std::string& text, const char* keyword) {
            const std::string word(keyword);
            size_t pos = text.find(word);
            while (pos != std::string::npos) {
                // Only the START has to be a boundary; the tail is the inflection.
                if (pos == 0 || !std::isalnum(static_cast<unsigned char>(text[pos - 1]))) {
                    return true;
                }
                pos = text.find(word, pos + 1);
            }
            return false;
        }

    }  // namespace

    OpType parse_op_type(const std::string& name) {
        auto lower = name;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        if (lower.find("matmul") != std::string::npos || lower.find("gemm") != std::string::npos) {
            return OpType::Matmul;
        }
        if (lower.find("conv") != std::string::npos) {
            return OpType::Conv;
        }
        // Check activations before ElementWise: names like "tanh_backward_bias" contain both.
        const bool names_activation = lower.find("relu") != std::string::npos || lower.find("gelu") != std::string::npos  // covers leaky_relu
                                      || lower.find("silu") != std::string::npos || lower.find("sigmoid") != std::string::npos || lower.find("tanh") != std::string::npos;
        if (names_activation) {
            return OpType::Activation;
        }
        if (lower.find("softmax") != std::string::npos) {
            return OpType::Softmax;
        }

        // Test unambiguous names before "max", which otherwise shadows them:
        // reduce/sum -> Reduction, pool/avg -> Pooling, bare "max" -> Pooling.
        const bool names_reduction = lower.find("reduce") != std::string::npos || lower.find("sum") != std::string::npos;
        const bool names_pooling = lower.find("pool") != std::string::npos || lower.find("avg") != std::string::npos;
        if (names_reduction) {
            return OpType::Reduction;
        }
        if (names_pooling || lower.find("max") != std::string::npos) {
            return OpType::Pooling;
        }
        if (contains_word(lower, "add") || contains_word(lower, "mul") || contains_word(lower, "bias")) {
            return OpType::ElementWise;
        }
        if (lower.find("layernorm") != std::string::npos || lower.find("norm") != std::string::npos) {
            return OpType::LayerNorm;
        }
        if (lower.find("dropout") != std::string::npos) {
            return OpType::Dropout;
        }
        return OpType::Unknown;
    }

    std::string to_string(OpType type) {
        switch (type) {
            case OpType::Matmul:
                return "Matmul";
            case OpType::Conv:
                return "Conv";
            case OpType::Activation:
                return "Activation";
            case OpType::Pooling:
                return "Pooling";
            case OpType::Reduction:
                return "Reduction";
            case OpType::ElementWise:
                return "ElementWise";
            case OpType::Softmax:
                return "Softmax";
            case OpType::LayerNorm:
                return "LayerNorm";
            case OpType::Dropout:
                return "Dropout";
            case OpType::Unknown:
                return "Unknown";
        }
        return "Unknown";
    }

    std::string to_string(const Operation& op) {
        return op.name + " (" + to_string(op.type) + ", " + std::to_string(op.latency_ns / 1000) + "us)";
    }

}  // namespace cuda::performance::fusion
