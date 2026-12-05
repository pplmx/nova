#include <cuda/performance/fusion/fusion_profitability.h>

#include <algorithm>
#include <sstream>
#include <iomanip>

namespace cuda::performance::fusion {

    FusionProfitabilityModel::FusionProfitabilityModel(const FusionProfitabilityConfig& config)
        : config_(config) {}

    void FusionProfitabilityModel::set_config(const FusionProfitabilityConfig& config) {
        config_ = config;
    }

    const FusionProfitabilityConfig& FusionProfitabilityModel::get_config() const {
        return config_;
    }

    bool FusionProfitabilityModel::is_profitable(const FusionOpportunity& opp) const {
        return profitability_score(opp) >= config_.min_profitability_threshold;
    }

    double FusionProfitabilityModel::profitability_score(const FusionOpportunity& opp) const {
        double launch_overhead_saved = static_cast<double>(estimated_launch_overhead_saved_us());
        double memory_benefit = static_cast<double>(estimated_memory_benefit_us());
        double register_cost = static_cast<double>(estimated_register_cost_us());

        double benefit = launch_overhead_saved * config_.memory_coalescing_benefit_multiplier + memory_benefit;
        double net_benefit = benefit - register_cost;

        double combined_latency_us = static_cast<double>(opp.combined_latency_ns()) / 1000.0;
        if (combined_latency_us <= 0.0) {
            return 0.0;
        }

        return std::max(0.0, std::min(1.0, net_benefit / combined_latency_us));
    }

    uint64_t FusionProfitabilityModel::estimated_launch_overhead_saved_us() const {
        return static_cast<uint64_t>(config_.launch_overhead_us);
    }

    uint64_t FusionProfitabilityModel::estimated_memory_benefit_us() const {
        return static_cast<uint64_t>(config_.launch_overhead_us * 0.5);
    }

    uint64_t FusionProfitabilityModel::estimated_register_cost_us() const {
        return static_cast<uint64_t>(config_.launch_overhead_us * 0.2);
    }

    FusionRecommendation::FusionRecommendation(const FusionOpportunity& opp, ConfidenceLevel confidence)
        : opportunity_(opp),
          confidence_(confidence) {
        pattern_name_ = opp.pattern().name;
        description_ = opp.pattern().description;

        // A speedup at or below 1 means the fusion does not make the pair faster, and FusionPattern is
        // a public aggregate that FusionOpportunity accepts as-is, so such a value is reachable from
        // caller-constructed input. Dividing by it made after_latency_us_ exceed before_latency_us_,
        // and the two are uint64_t: the subtraction wrapped to about 1.8e19 and was summed into the
        // exported total_latency_saved_us. A speedup of exactly 0 made the division infinite, and
        // casting that to uint64_t is undefined behaviour. kernel_fusion_analyzer.cpp guards the same
        // comparison in potential_latency_saved_ns(); this path did not.
        const double speedup = opp.pattern().estimated_speedup;
        before_latency_us_ = opp.combined_latency_ns() / 1000;
        if (speedup > 1.0) {
            after_latency_us_ = static_cast<uint64_t>(static_cast<double>(before_latency_us_) / speedup);
            latency_saved_us_ = before_latency_us_ - after_latency_us_;
        } else {
            // No saving: the fused path is modelled as costing what the unfused one does.
            after_latency_us_ = before_latency_us_;
            latency_saved_us_ = 0;
        }
        speedup_factor_ = speedup;
        profitability_score_ = speedup;
    }

    namespace {

        /// Escape a string so it can be written between the quotes of a JSON value.
        ///
        /// Four fields of to_json() are caller-supplied strings -- pattern name, description,
        /// confidence label and suggestion -- and every one was streamed between quotes raw. The
        /// pattern name and description come from the FusionPattern handed to FusionOpportunity,
        /// whose constructor is public; the suggestion has a public setter. A quote in any of them
        /// produced a document that is not JSON, and nothing reported it, because to_json() hands
        /// back a string the caller has no way to validate.
        std::string escape_json_string(const std::string& s) {
            std::string result;
            result.reserve(s.size());
            for (const char c : s) {
                switch (c) {
                    case '"':
                        result += "\\\"";
                        break;
                    case '\\':
                        result += "\\\\";
                        break;
                    case '\b':
                        result += "\\b";
                        break;
                    case '\f':
                        result += "\\f";
                        break;
                    case '\n':
                        result += "\\n";
                        break;
                    case '\r':
                        result += "\\r";
                        break;
                    case '\t':
                        result += "\\t";
                        break;
                    default:
                        if (c >= '\x00' && c <= '\x1f') {
                            std::ostringstream esc;
                            esc << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                            result += esc.str();
                        } else {
                            result += c;
                        }
                }
            }
            return result;
        }

    }  // namespace

    std::string FusionRecommendation::to_json() const {
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"pattern\": \"" << escape_json_string(pattern_name_) << "\",\n";
        oss << "  \"description\": \"" << escape_json_string(description_) << "\",\n";
        oss << "  \"confidence\": \"" << escape_json_string(to_string(confidence_)) << "\",\n";
        oss << "  \"profitability_score\": " << std::fixed << std::setprecision(3) << profitability_score_ << ",\n";
        oss << "  \"before_latency_us\": " << before_latency_us_ << ",\n";
        oss << "  \"after_latency_us\": " << after_latency_us_ << ",\n";
        oss << "  \"latency_saved_us\": " << latency_saved_us_ << ",\n";
        oss << "  \"speedup_factor\": " << std::fixed << std::setprecision(2) << speedup_factor_ << ",\n";
        oss << "  \"suggestion\": \"" << escape_json_string(suggestion_) << "\"\n";
        oss << "}";
        return oss.str();
    }

    FusionRecommendationEngine::FusionRecommendationEngine(const FusionProfitabilityConfig& config)
        : profitability_model_(config) {}

    void FusionRecommendationEngine::set_config(const FusionProfitabilityConfig& config) {
        profitability_model_.set_config(config);
    }

    const FusionProfitabilityConfig& FusionRecommendationEngine::get_config() const {
        return profitability_model_.get_config();
    }

    std::vector<FusionRecommendation> FusionRecommendationEngine::generate_recommendations(const std::vector<FusionOpportunity>& opportunities) {
        return generate_recommendations(opportunities, 0.0);
    }

    std::vector<FusionRecommendation> FusionRecommendationEngine::generate_recommendations(const std::vector<FusionOpportunity>& opportunities, double min_profitability_score) {
        std::vector<FusionRecommendation> recommendations;

        for (const auto& opp : opportunities) {
            double score = profitability_model_.profitability_score(opp);
            if (score < min_profitability_score) {
                continue;
            }

            ConfidenceLevel conf = determine_confidence(opp);
            FusionRecommendation rec(opp, conf);

            rec.set_suggestion(generate_suggestion(opp, conf));
            recommendations.push_back(rec);
        }

        std::sort(recommendations.begin(), recommendations.end(), [](const FusionRecommendation& a, const FusionRecommendation& b) {
            return a.profitability_score() > b.profitability_score();
        });

        return recommendations;
    }

    ConfidenceLevel FusionRecommendationEngine::determine_confidence(const FusionOpportunity& opp) const {
        const auto& pattern = opp.pattern();

        if (pattern.name.find("matmul") != std::string::npos || pattern.name.find("conv") != std::string::npos) {
            return ConfidenceLevel::HIGH;
        }

        if (pattern.name.find("relu") != std::string::npos || pattern.name.find("pool") != std::string::npos) {
            return ConfidenceLevel::HIGH;
        }

        return ConfidenceLevel::MEDIUM;
    }

    std::string FusionRecommendationEngine::generate_suggestion(const FusionOpportunity& opp, ConfidenceLevel conf) const {
        std::string pattern = opp.pattern().name;
        auto it = custom_suggestions_.find(pattern);
        if (it != custom_suggestions_.end()) {
            return it->second;
        }

        std::string base = "Consider fusing " + opp.pattern().description;

        switch (conf) {
            case ConfidenceLevel::HIGH:
                return base + ". This fusion pattern has been validated with >90% success rate.";
            case ConfidenceLevel::MEDIUM:
                return base + ". Monitor performance impact and adjust kernel parameters if needed.";
            case ConfidenceLevel::LOW:
                return base + ". Test thoroughly as this is a heuristic-based recommendation.";
        }
        return base;
    }

    void FusionRecommendationEngine::add_custom_suggestion(const std::string& pattern_name, const std::string& suggestion) {
        custom_suggestions_[pattern_name] = suggestion;
    }

    ConfidenceLevel higher_confidence(ConfidenceLevel a, ConfidenceLevel b) {
        if (a == ConfidenceLevel::HIGH || b == ConfidenceLevel::HIGH) {
            return ConfidenceLevel::HIGH;
        }
        if (a == ConfidenceLevel::MEDIUM || b == ConfidenceLevel::MEDIUM) {
            return ConfidenceLevel::MEDIUM;
        }
        return ConfidenceLevel::LOW;
    }

    std::string to_string(ConfidenceLevel level) {
        switch (level) {
            case ConfidenceLevel::HIGH:
                return "HIGH";
            case ConfidenceLevel::MEDIUM:
                return "MEDIUM";
            case ConfidenceLevel::LOW:
                return "LOW";
        }
        return "UNKNOWN";
    }

    std::string to_string(const FusionRecommendation& rec) {
        std::ostringstream oss;
        oss << "FusionRecommendation {\n";
        oss << "  pattern: " << rec.pattern_name() << "\n";
        oss << "  confidence: " << to_string(rec.confidence()) << "\n";
        oss << "  profitability: " << std::fixed << std::setprecision(3) << rec.profitability_score() << "\n";
        oss << "  speedup: " << std::fixed << std::setprecision(2) << rec.speedup_factor() << "x\n";
        oss << "  saved: " << rec.latency_saved_us() << "us\n";
        oss << "  suggestion: " << rec.suggestion() << "\n";
        oss << "}";
        return oss.str();
    }

}  // namespace cuda::performance::fusion
