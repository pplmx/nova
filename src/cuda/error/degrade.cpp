#include "cuda/error/degrade.hpp"
#include <cstring>
#include <utility>
#include <unordered_map>

namespace nova::error {

    degradation_manager& degradation_manager::instance() {
        static degradation_manager instance;
        return instance;
    }

    void degradation_manager::set_callback(degradation_callback cb) {
        std::lock_guard<std::mutex> lock(mutex_);
        callback_ = std::move(cb);
    }
    void degradation_manager::reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        callback_ = nullptr;
        threshold_ = quality_threshold {};
        precision_by_op_.clear();
        quality_by_op_.clear();
    }

    void degradation_manager::set_threshold(quality_threshold threshold) {
        std::lock_guard<std::mutex> lock(mutex_);
        threshold_ = threshold;
    }

    quality_threshold degradation_manager::get_threshold() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return threshold_;
    }

    void degradation_manager::record_quality(std::string_view operation, double quality_score) {
        // Store the score without altering the operation's precision level.
        std::lock_guard<std::mutex> lock(mutex_);
        quality_by_op_[std::string(operation)] = quality_score;
    }

    void degradation_manager::trigger_degradation(std::string_view operation, precision_level new_level, std::string_view reason) {
        degradation_callback callback;
        degradation_event event;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto key = std::string(operation);
            auto old_level = precision_by_op_[key];
            precision_by_op_[key] = new_level;
            callback = callback_;
            event.operation = operation;
            event.from = old_level;
            event.to = new_level;
            event.timestamp = std::chrono::steady_clock::now();
            event.reason = reason;
        }
        // Invoke outside mutex_ so a re-entering callback cannot self-deadlock.
        if (callback) {
            callback(event);
        }
    }

    precision_level degradation_manager::get_precision(std::string_view operation) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = precision_by_op_.find(std::string(operation));
        if (it != precision_by_op_.end()) {
            return it->second;
        }
        return precision_level::high;
    }

    bool degradation_manager::should_degrade(std::string_view operation) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto precision_it = precision_by_op_.find(std::string(operation));
        const precision_level precision = precision_it != precision_by_op_.end() ? precision_it->second : precision_level::high;

        // At the floor no further degradation is possible.
        if (precision >= precision_level::low) {
            return false;
        }

        // A recorded score below the threshold signals degradation.
        const auto score = quality_by_op_.find(std::string(operation));
        if (score != quality_by_op_.end() && score->second < threshold_.min_quality_score) {
            return true;
        }

        // Otherwise compare levels; enum values increase as precision decreases.
        return precision > threshold_.min_acceptable_precision;
    }

}  // namespace nova::error
