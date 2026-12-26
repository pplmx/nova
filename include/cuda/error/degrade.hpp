/** @file degrade.hpp @brief Precision-level degradation management. */

#pragma once

#include <string>
#include <unordered_map>

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace nova::error {

    /**
     * @brief Numerical precision levels for algorithm degradation
     * @enum precision_level
     * @ingroup degrade
     *
     * Ordered from highest to lowest precision.
     */
    enum class precision_level : int {
        /** @brief Full precision (FP64) */
        high = 0,

        /** @brief Standard precision (FP32) */
        medium = 1,

        /** @brief Reduced precision (FP16) */
        low = 2,

        /** @brief Count of precision levels */
        count = 3
    };

    /**
     * @brief Get the next lower precision level
     * @param current Current precision level
     * @return Degraded precision level (unchanged if already at lowest)
     * @ingroup degrade
     */
    inline precision_level degrade(precision_level current) {
        auto next = static_cast<int>(current) + 1;
        if (next >= static_cast<int>(precision_level::count)) {
            return current;
        }
        return static_cast<precision_level>(next);
    }

    /**
     * @brief Get the name string for a precision level
     * @param level Precision level
     * @return Human-readable name ("FP64", "FP32", "FP16", or "unknown")
     * @ingroup degrade
     */
    inline const char* precision_level_name(precision_level level) {
        switch (level) {
            case precision_level::high:
                return "FP64";
            case precision_level::medium:
                return "FP32";
            case precision_level::low:
                return "FP16";
            default:
                // Distinguishes the count sentinel from a value outside the enum.
                return level == precision_level::count ? "count" : "unknown";
        }
    }

    /**
     * @brief Record of a precision degradation event
     * @struct degradation_event
     * @ingroup degrade
     */
    struct degradation_event {
        /** @brief Name of the degraded operation */
        std::string_view operation;

        /** @brief Previous precision level */
        precision_level from;

        /** @brief New (degraded) precision level */
        precision_level to;

        /** @brief When degradation occurred */
        std::chrono::steady_clock::time_point timestamp;

        /** @brief Reason for degradation */
        std::string_view reason;
    };

    /** @brief Callback invoked when degradation occurs */
    using degradation_callback = std::function<void(const degradation_event&)>;

    /**
     * @brief Quality thresholds for degradation decisions
     * @struct quality_threshold
     * @ingroup degrade
     */
    struct quality_threshold {
        /** @brief Minimum acceptable quality score (0.0-1.0) */
        double min_quality_score {0.8};

        /** @brief Retries before triggering degradation */
        int max_retry_before_degrade {3};

        /** @brief Lowest acceptable precision level */
        precision_level min_acceptable_precision {precision_level::medium};
    };

    /**
     * @brief Singleton manager for tracking quality and triggering degradation
     * @class degradation_manager
     * @ingroup degrade
     *
     * Monitors operation quality and triggers degradation when thresholds are breached.
     *
     * @note Use instance() to get the singleton
     * @see degrade.hpp For precision level definitions
     */
    class degradation_manager {
    public:
        /**
         * @brief Get the singleton instance
         * @return Reference to the degradation_manager singleton
         */
        static degradation_manager& instance();

        /** @brief Set callback for degradation events */
        void set_callback(degradation_callback cb);

        /** @brief Set quality thresholds */
        void set_threshold(quality_threshold threshold);

        /** @brief Get current quality thresholds */
        [[nodiscard]] quality_threshold get_threshold() const;

        /// Record the latest quality score; a new score replaces the previous one.
        void record_quality(std::string_view operation, double quality_score);

        /**
         * @brief Trigger degradation for an operation
         * @param operation Operation name
         * @param new_level New (degraded) precision level
         * @param reason Reason for degradation
         */
        void trigger_degradation(std::string_view operation, precision_level new_level, std::string_view reason);

        /**
         * @brief Get current precision level for an operation
         * @param operation Operation name
         * @return Current precision level
         */
        [[nodiscard]] precision_level get_precision(std::string_view operation) const;

        /// True when quality is below threshold or precision is above the minimum (and not Low).
        [[nodiscard]] bool should_degrade(std::string_view operation) const;
        /// Reset callback, thresholds, precision levels, and recorded scores.
        void reset();

    private:
        degradation_manager() = default;

        mutable std::mutex mutex_;
        degradation_callback callback_;
        quality_threshold threshold_;
        std::unordered_map<std::string, precision_level> precision_by_op_;
        /// Most recent quality score per operation, as recorded by record_quality().
        std::unordered_map<std::string, double> quality_by_op_;
    };

}  // namespace nova::error
