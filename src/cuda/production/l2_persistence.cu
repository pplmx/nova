#include "cuda/production/l2_persistence.h"

namespace cuda::production {

    L2PersistenceManager::L2PersistenceManager(size_t persistence_size) {
        set_persistence_size(persistence_size);
    }

    void L2PersistenceManager::set_persistence_size(size_t bytes) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        if (device_ >= 0 && device_ != device && (saved_limit_.has_value() || saved_config_.has_value() || active_)) {
            restore_defaults();
        }
        device_ = device;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

        const size_t max_bytes = prop.persistingL2CacheMaxSize;
        if (max_bytes == 0) {
            // The device exposes no persisting L2 cache; leave it disabled.
            persistence_size_ = 0;
            active_ = false;
            return;
        }
        size_t config_size = bytes;
        if (config_size > max_bytes) {
            config_size = max_bytes;
        }

        if (!saved_limit_.has_value()) {
            size_t current_limit = 0;
            if (cudaDeviceGetLimit(&current_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess) {
                saved_limit_ = current_limit;
            } else {
                (void)cudaGetLastError();
                saved_limit_ = size_t {0};
            }
        }
        if (!saved_config_.has_value()) {
            cudaFuncCache current;
            if (cudaDeviceGetCacheConfig(&current) == cudaSuccess) {
                saved_config_ = current;
            } else {
                (void)cudaGetLastError();
            }
        }

        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, config_size));

        const int percent = static_cast<int>((static_cast<long double>(config_size) * 100.0L) / static_cast<long double>(max_bytes));
        cudaFuncCache cache_config;
        if (percent >= 48) {
            cache_config = cudaFuncCachePreferShared;
        } else if (percent >= 32) {
            cache_config = cudaFuncCachePreferL1;
        } else {
            cache_config = cudaFuncCachePreferNone;
        }
        CUDA_CHECK(cudaDeviceSetCacheConfig(cache_config));

        persistence_size_ = config_size;
        active_ = config_size > 0;
    }

    void L2PersistenceManager::restore_defaults() noexcept {
        if (!saved_limit_.has_value() && !saved_config_.has_value() && !active_) {
            device_ = -1;
            return;
        }

        const int target = device_;
        int caller = 0;
        const bool have_caller = cudaGetDevice(&caller) == cudaSuccess;
        bool switched = false;
        bool on_target = true;
        if (target >= 0 && have_caller && caller != target) {
            if (cudaSetDevice(target) == cudaSuccess) {
                switched = true;
            } else {
                (void)cudaGetLastError();
                on_target = false;
            }
        } else if (!have_caller) {
            (void)cudaGetLastError();
        }

        if (on_target) {
            if (saved_limit_.has_value()) {
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, saved_limit_.value()) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            } else if (active_) {
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            if (saved_config_.has_value()) {
                if (cudaDeviceSetCacheConfig(saved_config_.value()) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        }
        saved_limit_.reset();
        saved_config_.reset();
        active_ = false;
        persistence_size_ = 0;
        device_ = -1;

        if (switched) {
            if (cudaSetDevice(caller) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    size_t L2PersistenceManager::max_persistence_size() const {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        return prop.persistingL2CacheMaxSize;
    }

    ScopedL2Persistence::ScopedL2Persistence(size_t bytes)
        : manager_(bytes) {}

}  // namespace cuda::production
