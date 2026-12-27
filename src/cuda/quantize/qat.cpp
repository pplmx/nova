#include <cuda/quantize/qat.hpp>
#include <fstream>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace nova {
    namespace quantize {

        void AMPManager::save_config(const std::string& path) const {
            std::ofstream file(path, std::ios::binary);
            if (file.is_open()) {
                size_t num_layers = configs_.size();
                file.write(reinterpret_cast<const char*>(&num_layers), sizeof(size_t));

                for (const auto& pair : configs_) {
                    size_t name_len = pair.first.size();
                    file.write(reinterpret_cast<const char*>(&name_len), sizeof(size_t));
                    file.write(pair.first.c_str(), name_len);

                    int prec = static_cast<int>(pair.second.precision);
                    file.write(reinterpret_cast<const char*>(&prec), sizeof(int));
                    file.write(reinterpret_cast<const char*>(&pair.second.scale), sizeof(float));
                    file.write(reinterpret_cast<const char*>(&pair.second.zero_point), sizeof(float));
                    int trainable = pair.second.trainable ? 1 : 0;
                    file.write(reinterpret_cast<const char*>(&trainable), sizeof(int));
                }
            }
        }

        void AMPManager::load_config(const std::string& path) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) {
                return;
            }
            const std::streamoff end_pos = file.tellg();
            if (end_pos < 0) {
                throw std::runtime_error("AMPManager::load_config: unable to determine file size");
            }
            const size_t file_size = static_cast<size_t>(end_pos);
            file.seekg(0, std::ios::beg);
            if (!file) {
                throw std::runtime_error("AMPManager::load_config: unable to rewind file");
            }

            const auto read_exact = [&](void* destination, size_t bytes, size_t& remaining) {
                if (bytes > remaining) {
                    throw std::runtime_error("AMPManager::load_config: truncated config file");
                }
                if (bytes > 0) {
                    file.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes));
                    if (!file || static_cast<size_t>(file.gcount()) != bytes) {
                        throw std::runtime_error("AMPManager::load_config: truncated config file");
                    }
                    remaining -= bytes;
                }
            };

            size_t remaining = file_size;
            size_t num_layers = 0;
            read_exact(&num_layers, sizeof(num_layers), remaining);
            constexpr size_t min_layer_record = sizeof(size_t) + sizeof(int) + sizeof(float) * 2 + sizeof(int);
            if (num_layers > remaining / min_layer_record) {
                throw std::runtime_error("AMPManager::load_config: declared layer count exceeds file payload");
            }

            std::map<std::string, LayerConfig> loaded;
            for (size_t i = 0; i < num_layers; ++i) {
                size_t name_len = 0;
                read_exact(&name_len, sizeof(name_len), remaining);
                if (name_len > remaining) {
                    throw std::runtime_error("AMPManager::load_config: layer name length exceeds file payload");
                }
                std::string name(name_len, '\0');
                read_exact(name.data(), name_len, remaining);

                int prec_int = 0;
                read_exact(&prec_int, sizeof(prec_int), remaining);
                if (prec_int < static_cast<int>(Precision::FP32) || prec_int > static_cast<int>(Precision::FP8_E5M2)) {
                    throw std::runtime_error("AMPManager::load_config: invalid precision value in config file");
                }
                float scale = 0.0f;
                float zero_point = 0.0f;
                int trainable_int = 0;
                read_exact(&scale, sizeof(scale), remaining);
                read_exact(&zero_point, sizeof(zero_point), remaining);
                read_exact(&trainable_int, sizeof(trainable_int), remaining);

                LayerConfig config(name, static_cast<Precision>(prec_int));
                config.scale = scale;
                config.zero_point = zero_point;
                config.trainable = (trainable_int != 0);
                loaded[name] = config;
            }
            if (remaining != 0) {
                throw std::runtime_error("AMPManager::load_config: unexpected trailing bytes in config file");
            }
            configs_ = std::move(loaded);
        }

    }  // namespace quantize
}  // namespace nova
