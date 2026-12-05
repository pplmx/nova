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
            const auto& op2 = ops[i + 1];

            auto applicable_patterns = get_applicable_patterns(op1);
            for (const auto& pattern : applicable_patterns) {
                if (matches_pattern(ops, i, pattern)) {
                    opportunities.emplace_back(op1, op2, pattern, i);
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

        // The whole pattern has to be present, op for op, starting at `start`. The previous version
        // was handed only two operations and decided Matmul and Conv pairs with
        // `return op2.type == OpType::ElementWise`, ignoring the pattern entirely -- so a
        // [Matmul, ElementWise] pair claimed matmul_bias_act_relu, _gelu and _silu as well as
        // matmul_bias (measured: four opportunities for one pair), and a [Conv, ElementWise] pair
        // claimed conv_bias_act_relu and conv_bias_act_gelu, neither of which is in that input.
        // The three-activation patterns need a third operation that was never present.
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
          location_index_(index) {}

    uint64_t FusionOpportunity::combined_latency_ns() const {
        return first_op_.latency_ns + second_op_.latency_ns;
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
        size_t total_flops = first_op_.flops + second_op_.flops;
        size_t total_bytes = first_op_.bytes_accessed + second_op_.bytes_accessed;
        if (total_bytes == 0) {
            return 0.0;
        }
        return static_cast<double>(total_flops) / static_cast<double>(total_bytes);
    }

    namespace {

        /// True when `keyword` STARTS a word of `text`.
        ///
        /// The ElementWise keywords are short enough to appear inside ordinary words: "mul" is
        /// inside "accumulate" and "simulate", so those classified as element-wise operations.
        /// Requiring the match to begin at a word boundary fixes that, and only that: what follows
        /// is left free so inflected spellings still match. "multiply" is an element-wise multiply
        /// and must classify, and it does not have a separator after "mul".
        ///
        ///     mul, mul_kernel, x_mul_y, multiply, multiplied   -> match
        ///     accumulate, simulate, accumulator                -> no match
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
        // Every activation the library recognises as one is named here. "tanh" and "leakyrelu"
        // were missing, so a tanh kernel classified as Unknown and a leakyrelu kernel only
        // classified at all because "relu" happens to be inside "leaky_relu". Downstream that
        // matters: matches_pattern() compares OpType values, so an op typed Unknown cannot
        // complete any pattern ending in Activation, and the fusion was reported as absent.
        //
        // This test runs before the ElementWise branch below for the same reason: an activation
        // name that also contains "bias" or "add" is an activation ("tanh_backward_bias" measured
        // as ElementWise before this).
        const bool names_activation = lower.find("relu") != std::string::npos || lower.find("gelu") != std::string::npos  // covers leaky_relu
                                      || lower.find("silu") != std::string::npos || lower.find("sigmoid") != std::string::npos || lower.find("tanh") != std::string::npos;
        if (names_activation) {
            return OpType::Activation;
        }
        if (lower.find("softmax") != std::string::npos) {
            return OpType::Softmax;
        }

        // "max" appears in three different families and one of them is inside a word: it is
        // listed for both Pooling and Reduction, and it is a substring of "softmax". With the
        // substring tests in this order, Pooling won every time, so "max_reduce" classified as
        // Pooling and "softmax" would too (measured: max_reduce -> Pooling).
        //
        // The unambiguous names are tested first, and "max" on its own only decides between the
        // two families that claim it once the distinguishing keyword is gone:
        //   - "reduce"/"sum" present -> a reduction, whatever else the name contains
        //   - "pool"/"avg" present   -> a pooling
        //   - bare "max"             -> a pooling (global max), which is how it read before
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
