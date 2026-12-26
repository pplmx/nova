#pragma once

#include <cuda_runtime.h>

#include <optional>
#include <utility>

#include "cuda/device/error.h"

namespace cuda::production {

    enum class CachePreference {
        NoPreference,
        PreferShared,
        PreferL1,
        Equal,
    };

    class L2PersistenceManager {
    public:
        L2PersistenceManager() = default;

        explicit L2PersistenceManager(size_t persistence_size);

        ~L2PersistenceManager() { restore_defaults(); }

        L2PersistenceManager(const L2PersistenceManager&) = delete;
        L2PersistenceManager& operator=(const L2PersistenceManager&) = delete;

        /// persistence_size_ moves with the rest so is_active() and size stay consistent.
        L2PersistenceManager(L2PersistenceManager&& other) noexcept
            : saved_config_(std::exchange(other.saved_config_, std::nullopt)),
              saved_limit_(std::exchange(other.saved_limit_, std::nullopt)),
              active_(std::exchange(other.active_, false)),
              persistence_size_(std::exchange(other.persistence_size_, 0)),
              device_(std::exchange(other.device_, -1)) {}

        L2PersistenceManager& operator=(L2PersistenceManager&& other) noexcept {
            if (this != &other) {
                restore_defaults();
                saved_config_ = std::exchange(other.saved_config_, std::nullopt);
                saved_limit_ = std::exchange(other.saved_limit_, std::nullopt);
                active_ = std::exchange(other.active_, false);
                persistence_size_ = std::exchange(other.persistence_size_, 0);
                device_ = std::exchange(other.device_, -1);
            }
            return *this;
        }

        void set_persistence_size(size_t bytes);
        /// Restores the saved L2 limit and cache configuration. Never throws.
        void restore_defaults() noexcept;

        [[nodiscard]] bool is_active() const { return active_; }
        [[nodiscard]] size_t persistence_size() const { return persistence_size_; }
        [[nodiscard]] size_t max_persistence_size() const;

    private:
        std::optional<cudaFuncCache> saved_config_;
        std::optional<size_t> saved_limit_;
        bool active_ = false;
        size_t persistence_size_ = 0;
        int device_ = -1;
    };

    class ScopedL2Persistence {
    public:
        explicit ScopedL2Persistence(size_t bytes);
        ~ScopedL2Persistence() { manager_.restore_defaults(); }

        ScopedL2Persistence(const ScopedL2Persistence&) = delete;
        ScopedL2Persistence& operator=(const ScopedL2Persistence&) = delete;

        ScopedL2Persistence(ScopedL2Persistence&&) = default;
        ScopedL2Persistence& operator=(ScopedL2Persistence&&) = default;

    private:
        L2PersistenceManager manager_;
    };

}  // namespace cuda::production
