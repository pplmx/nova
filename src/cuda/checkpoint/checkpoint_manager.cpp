#include "cuda/checkpoint/checkpoint_manager.h"
#include <utility>

#include <fstream>
#include <sstream>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <openssl/sha.h>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace nova::checkpoint {

    namespace fs = std::filesystem;

    namespace {
#if defined(_WIN32)
        auto current_process_id() -> long {
            return static_cast<long>(::_getpid());
        }
#else
        auto current_process_id() -> long {
            return static_cast<long>(::getpid());
        }
#endif

        /// Manifest checksum lines are "<section>/<name> <hex>", so names containing
        /// whitespace or control characters could inject or split entries.
        bool has_disallowed_tensor_name_chars(const std::string& name) {
            for (const unsigned char c : name) {
                if (std::isspace(c) != 0 || std::iscntrl(c) != 0) {
                    return true;
                }
            }
            return false;
        }
    }  // namespace

    struct FileStorageBackend::Impl {
        std::string base_path;

        std::string resolve_path(const std::string& path) const {
            fs::path p = fs::path(path);
            if (p.is_absolute()) {
                throw std::invalid_argument("Absolute paths are not allowed: " + path);
            }
            // Reject ".." path components (not substrings like "file..name.bin").
            for (const auto& component : p) {
                if (component == "..") {
                    throw std::invalid_argument("Path traversal is not allowed: " + path);
                }
            }
            if (path.empty()) {
                return base_path;
            }
            return (fs::path(base_path) / path).string();
        }

        void atomic_write(const std::string& full_path, const void* data, size_t size) {
            auto now = std::chrono::steady_clock::now();
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
            std::string temp_path = full_path + ".tmp." + std::to_string(current_process_id()) + "." + std::to_string(ns);
            std::ofstream ofs(temp_path, std::ios::binary);
            if (!ofs) {
                throw std::runtime_error("Failed to open file for writing: " + temp_path);
            }
            ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            ofs.close();
            if (!ofs) {
                fs::remove(temp_path);
                throw std::runtime_error("Failed to write file: " + temp_path);
            }
            fs::rename(temp_path, full_path);
        }
    };

    FileStorageBackend::FileStorageBackend(const std::string& base_path)
        : impl_(std::make_unique<Impl>()) {
        impl_->base_path = base_path;
        if (!fs::exists(impl_->base_path)) {
            fs::create_directories(impl_->base_path);
        }
    }

    FileStorageBackend::~FileStorageBackend() = default;

    void FileStorageBackend::write(const std::string& path, const void* data, size_t size) {
        auto full_path = impl_->resolve_path(path);
        auto dir = fs::path(full_path).parent_path();
        if (!fs::exists(dir)) {
            fs::create_directories(dir);
        }
        impl_->atomic_write(full_path, data, size);
    }

    void FileStorageBackend::read(const std::string& path, void* data, size_t size) {
        auto full_path = impl_->resolve_path(path);
        std::ifstream ifs(full_path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open file for reading: " + full_path);
        }
        ifs.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
        // A short read is a failure: the buffer must match the promised blob size.
        if (!ifs && !ifs.eof()) {
            throw std::runtime_error("Failed to read file: " + full_path);
        }
        if (ifs.eof() && size > 0 && static_cast<size_t>(ifs.gcount()) < size) {
            throw std::runtime_error("Short read from " + full_path + ": wanted " + std::to_string(size) + " bytes, got " + std::to_string(static_cast<size_t>(ifs.gcount())));
        }
    }

    size_t FileStorageBackend::size(const std::string& path) {
        const auto full_path = impl_->resolve_path(path);
        std::error_code ec;
        const auto bytes = fs::file_size(full_path, ec);
        return ec ? 0u : static_cast<size_t>(bytes);
    }

    bool FileStorageBackend::exists(const std::string& path) const {
        return fs::exists(impl_->resolve_path(path));
    }

    void FileStorageBackend::remove(const std::string& path) {
        if (path.empty()) {
            throw std::invalid_argument("Refusing to remove the storage backend root");
        }
        // Checkpoints are directories; remove recursively.
        auto full_path = impl_->resolve_path(path);
        std::error_code ec;
        fs::path full_canonical = fs::weakly_canonical(full_path, ec);
        if (ec) {
            ec.clear();
            full_canonical = fs::path(full_path).lexically_normal();
        }
        fs::path base_canonical = fs::weakly_canonical(impl_->base_path, ec);
        if (ec) {
            ec.clear();
            base_canonical = fs::path(impl_->base_path).lexically_normal();
        }
        if (full_canonical == base_canonical) {
            throw std::invalid_argument("Refusing to remove the storage backend root: " + path);
        }
        fs::remove_all(full_path, ec);
        if (ec) {
            throw std::runtime_error("Failed to remove " + full_path + ": " + ec.message());
        }
    }

    std::vector<std::string> FileStorageBackend::list(const std::string& dir) const {
        std::vector<std::string> result;
        auto full_path = impl_->resolve_path(dir);
        if (!fs::exists(full_path) || !fs::is_directory(full_path)) {
            return result;
        }
        for (const auto& entry : fs::directory_iterator(full_path)) {
            result.push_back(entry.path().filename().string());
        }
        return result;
    }

    void FileStorageBackend::create_directory(const std::string& path) {
        fs::create_directories(impl_->resolve_path(path));
    }

    std::string FileStorageBackend::resolve_path(const std::string& path) const {
        return impl_->resolve_path(path);
    }

    struct CheckpointManager::Impl {
        std::shared_ptr<StorageBackend> backend;
        cudaStream_t stream = nullptr;
        int checkpoint_interval = 1000;
        int max_checkpoints_to_keep = 3;
        bool incremental_enabled = false;
        int full_checkpoint_interval = 10;
        bool auto_checkpoint_on_error = true;
        int last_checkpoint_step = -1;
        std::string latest_checkpoint_path;
        CheckpointManager::StateProvider state_provider;
    };

    CheckpointManager& CheckpointManager::instance() {
        static CheckpointManager manager;
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<CheckpointManager::Impl>();
            return true;
        }(manager);
        (void)initialized;
        return manager;
    }

    void CheckpointManager::initialize(std::shared_ptr<StorageBackend> backend, cudaStream_t stream) {
        if (!backend) {
            throw std::invalid_argument("CheckpointManager::initialize: backend must not be null");
        }
        impl_->backend = std::move(backend);
        impl_->stream = stream;
        impl_->last_checkpoint_step = -1;
        impl_->latest_checkpoint_path.clear();
    }

    void CheckpointManager::set_state_provider(StateProvider provider) {
        impl_->state_provider = std::move(provider);
    }

    void CheckpointManager::set_checkpoint_interval(int steps) {
        // Non-positive interval would save a checkpoint on every step.
        if (steps <= 0) {
            throw std::invalid_argument("set_checkpoint_interval: interval must be positive, got " + std::to_string(steps));
        }
        impl_->checkpoint_interval = steps;
    }

    void CheckpointManager::set_max_checkpoints_to_keep(int count) {
        // Non-positive count would delete every checkpoint, including the new one.
        if (count <= 0) {
            throw std::invalid_argument("set_max_checkpoints_to_keep: count must be positive, got " + std::to_string(count));
        }
        impl_->max_checkpoints_to_keep = count;
    }

    void CheckpointManager::enable_incremental_checkpointing(bool enabled) {
        impl_->incremental_enabled = enabled;
    }

    void CheckpointManager::set_full_checkpoint_interval(int steps) {
        // Non-positive interval would save a full checkpoint on every step.
        if (steps <= 0) {
            throw std::invalid_argument("set_full_checkpoint_interval: interval must be positive, got " + std::to_string(steps));
        }
        impl_->full_checkpoint_interval = steps;
    }

    void CheckpointManager::set_auto_checkpoint_on_error(bool enabled) {
        impl_->auto_checkpoint_on_error = enabled;
    }

    std::string CheckpointManager::compute_hash(const void* data, size_t size) {
        unsigned char hash[SHA256_DIGEST_LENGTH];
        SHA256(static_cast<const unsigned char*>(data), size, hash);
        std::stringstream ss;
        for (int i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
            ss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(hash[i]);
        }
        return ss.str();
    }

    void CheckpointManager::save_checkpoint(int step,
                                            const std::map<std::string, std::vector<float>>& model_params,
                                            const std::map<std::string, std::vector<float>>& optimizer_states) {
        auto& impl = *impl_;
        if (!impl.backend) {
            throw std::runtime_error("CheckpointManager::save_checkpoint: backend is not initialized");
        }

        for (const auto& [name, data] : model_params) {
            (void)data;
            if (has_disallowed_tensor_name_chars(name)) {
                throw std::invalid_argument("CheckpointManager::save_checkpoint: model tensor name contains whitespace or control characters");
            }
        }
        for (const auto& [name, data] : optimizer_states) {
            (void)data;
            if (has_disallowed_tensor_name_chars(name)) {
                throw std::invalid_argument("CheckpointManager::save_checkpoint: optimizer tensor name contains whitespace or control characters");
            }
        }

        std::string ckpt_dir = "ckpt_" + std::to_string(step);
        impl.backend->create_directory(ckpt_dir);

        CheckpointManifest manifest;
        manifest.step = step;
        manifest.timestamp = std::chrono::system_clock::now().time_since_epoch().count();

        for (const auto& [name, data] : model_params) {
            SerializedTensor tensor;
            tensor.name = name;
            tensor.shape = {static_cast<int64_t>(data.size())};
            tensor.dtype = CUDA_R_32F;
            tensor.size_bytes = data.size() * sizeof(float);
            tensor.data.resize(tensor.size_bytes);
            if (tensor.size_bytes > 0) {
                std::memcpy(tensor.data.data(), data.data(), tensor.size_bytes);
            }

            std::string checksum = compute_hash(tensor.size_bytes > 0 ? tensor.data.data() : static_cast<const void*>(""), tensor.size_bytes);
            manifest.checksums["model/" + name] = checksum;

            manifest.model_tensors.push_back(std::move(tensor));
        }

        for (const auto& [name, data] : optimizer_states) {
            SerializedTensor tensor;
            tensor.name = name;
            tensor.shape = {static_cast<int64_t>(data.size())};
            tensor.dtype = CUDA_R_32F;
            tensor.size_bytes = data.size() * sizeof(float);
            tensor.data.resize(tensor.size_bytes);
            if (tensor.size_bytes > 0) {
                std::memcpy(tensor.data.data(), data.data(), tensor.size_bytes);
            }
            manifest.checksums["optimizer/" + name] = compute_hash(tensor.size_bytes > 0 ? tensor.data.data() : static_cast<const void*>(""), tensor.size_bytes);
            manifest.optimizer_tensors.push_back(std::move(tensor));
        }

        std::string manifest_json = std::to_string(manifest.version) + "\n" + std::to_string(manifest.step) + "\n" + std::to_string(manifest.timestamp) + "\n"
                                    + std::to_string(manifest.model_tensors.size()) + "\n" + std::to_string(manifest.optimizer_tensors.size());
        // Append per-tensor checksums as trailing "<key> <hex>" lines; leading five lines unchanged.
        for (const auto& [key, hex] : manifest.checksums) {
            manifest_json += "\n" + key + " " + hex;
        }

        impl.backend->write(ckpt_dir + "/manifest.txt", manifest_json.data(), manifest_json.size());

        size_t offset = 0;
        std::vector<char> model_file;
        for (const auto& tensor : manifest.model_tensors) {
            size_t name_size = tensor.name.size();
            model_file.resize(model_file.size() + sizeof(size_t));
            std::memcpy(model_file.data() + offset, &name_size, sizeof(size_t));
            offset += sizeof(size_t);

            model_file.insert(model_file.end(), tensor.name.begin(), tensor.name.end());
            offset += name_size;

            size_t shape_size = tensor.shape.size() * sizeof(int64_t);
            model_file.resize(model_file.size() + sizeof(size_t));
            std::memcpy(model_file.data() + offset, &shape_size, sizeof(size_t));
            offset += sizeof(size_t);

            model_file.resize(model_file.size() + shape_size);
            if (shape_size > 0) {
                std::memcpy(model_file.data() + offset, tensor.shape.data(), shape_size);
            }
            offset += shape_size;

            model_file.resize(model_file.size() + sizeof(int));
            std::memcpy(model_file.data() + offset, &tensor.dtype, sizeof(int));
            offset += sizeof(int);

            model_file.resize(model_file.size() + tensor.size_bytes);
            if (tensor.size_bytes > 0) {
                std::memcpy(model_file.data() + offset, tensor.data.data(), tensor.size_bytes);
            }
            offset += tensor.size_bytes;
        }

        size_t model_total_size = model_file.size();
        std::vector<char> model_blob(sizeof(size_t) + model_file.size());
        std::memcpy(model_blob.data(), &model_total_size, sizeof(size_t));

        // Skip memcpy on empty vectors; its pointer must be nonnull even for size 0.
        if (!model_file.empty()) {
            std::memcpy(model_blob.data() + sizeof(size_t), model_file.data(), model_file.size());
        }
        impl.backend->write(ckpt_dir + "/model.bin", model_blob.data(), model_blob.size());

        offset = 0;
        std::vector<char> optimizer_file;
        for (const auto& tensor : manifest.optimizer_tensors) {
            size_t name_size = tensor.name.size();
            optimizer_file.resize(optimizer_file.size() + sizeof(size_t));
            std::memcpy(optimizer_file.data() + offset, &name_size, sizeof(size_t));
            offset += sizeof(size_t);

            optimizer_file.insert(optimizer_file.end(), tensor.name.begin(), tensor.name.end());
            offset += name_size;

            size_t shape_size = tensor.shape.size() * sizeof(int64_t);
            optimizer_file.resize(optimizer_file.size() + sizeof(size_t));
            std::memcpy(optimizer_file.data() + offset, &shape_size, sizeof(size_t));
            offset += sizeof(size_t);

            optimizer_file.resize(optimizer_file.size() + shape_size);
            if (shape_size > 0) {
                std::memcpy(optimizer_file.data() + offset, tensor.shape.data(), shape_size);
            }
            offset += shape_size;

            optimizer_file.resize(optimizer_file.size() + sizeof(int));
            std::memcpy(optimizer_file.data() + offset, &tensor.dtype, sizeof(int));
            offset += sizeof(int);

            optimizer_file.resize(optimizer_file.size() + tensor.size_bytes);
            if (tensor.size_bytes > 0) {
                std::memcpy(optimizer_file.data() + offset, tensor.data.data(), tensor.size_bytes);
            }
            offset += tensor.size_bytes;
        }

        size_t optimizer_total_size = optimizer_file.size();
        std::vector<char> optimizer_blob(sizeof(size_t) + optimizer_file.size());
        std::memcpy(optimizer_blob.data(), &optimizer_total_size, sizeof(size_t));

        // Same empty-vector guard as the model blob above.
        if (!optimizer_file.empty()) {
            std::memcpy(optimizer_blob.data() + sizeof(size_t), optimizer_file.data(), optimizer_file.size());
        }
        impl.backend->write(ckpt_dir + "/optimizer.bin", optimizer_blob.data(), optimizer_blob.size());

        impl.last_checkpoint_step = step;
        impl.latest_checkpoint_path = ckpt_dir;

        cleanup_old_checkpoints();
    }

    namespace {

        struct ManifestChecksums {
            std::map<std::string, std::string> checksums;
            size_t declared_tensors = 0;
            bool read_ok = false;
        };

        /// Parse the "<key> <hex>" checksum lines save_checkpoint() appends to the manifest.
        ManifestChecksums read_manifest_checksums(StorageBackend& backend, const std::string& path) {
            ManifestChecksums result;
            std::string text;
            const size_t bytes = backend.size(path);
            if (bytes > 0) {
                std::vector<char> buffer(bytes);
                try {
                    backend.read(path, buffer.data(), buffer.size());
                    text.assign(buffer.begin(), buffer.end());
                } catch (const std::exception&) {
                    return result;
                }
            }
            if (text.empty()) {
                return result;
            }
            result.read_ok = true;

            std::istringstream lines(text);
            std::string line;
            int index = 0;
            while (std::getline(lines, line)) {
                const int line_index = index++;
                if (line_index < 5) {
                    if (line_index == 3 || line_index == 4) {
                        try {
                            size_t pos = 0;
                            const long long count = std::stoll(line, &pos);
                            if (pos == line.size() && count >= 0) {
                                result.declared_tensors += static_cast<size_t>(count);
                            }
                        } catch (const std::exception&) {
                            // Leave this declared count unread; checksum rows still gate validation.
                        }
                    }
                    continue;  // version, step, timestamp, model count, optimizer count
                }
                const auto space = line.find(' ');
                if (space == std::string::npos || space + 1 >= line.size()) {
                    continue;
                }
                result.checksums[line.substr(0, space)] = line.substr(space + 1);
            }
            return result;
        }

        /// True when `count` bytes at `offset` are inside `blob`.
        bool in_bounds(const std::vector<char>& blob, size_t offset, size_t count) {
            return offset <= blob.size() && count <= blob.size() - offset;
        }

        /// Decode the tensor stream, validating every length/count against the blob bounds.
        bool decode_tensor_stream(const std::vector<char>& blob, std::map<std::string, std::vector<float>>& out) {
            if (blob.size() < sizeof(size_t)) {
                return false;
            }

            size_t data_size = 0;
            std::memcpy(&data_size, blob.data(), sizeof(size_t));
            // Declared payload length must fit in the blob.
            if (!in_bounds(blob, sizeof(size_t), data_size)) {
                return false;
            }

            size_t offset = sizeof(size_t);
            const size_t end = sizeof(size_t) + data_size;

            while (offset < end) {
                size_t name_size = 0;
                if (!in_bounds(blob, offset, sizeof(size_t))) {
                    return false;
                }
                std::memcpy(&name_size, blob.data() + offset, sizeof(size_t));
                offset += sizeof(size_t);
                if (!in_bounds(blob, offset, name_size)) {
                    return false;
                }
                std::string name(blob.data() + offset, name_size);
                offset += name_size;

                size_t shape_size = 0;
                if (!in_bounds(blob, offset, sizeof(size_t))) {
                    return false;
                }
                std::memcpy(&shape_size, blob.data() + offset, sizeof(size_t));
                offset += sizeof(size_t);
                if (shape_size % sizeof(int64_t) != 0 || !in_bounds(blob, offset, shape_size)) {
                    return false;
                }
                std::vector<int64_t> shape(shape_size / sizeof(int64_t));
                if (shape_size > 0) {
                    std::memcpy(shape.data(), blob.data() + offset, shape_size);
                }
                offset += shape_size;

                int dtype = 0;
                if (!in_bounds(blob, offset, sizeof(int))) {
                    return false;
                }
                std::memcpy(&dtype, blob.data() + offset, sizeof(int));
                offset += sizeof(int);

                // Detect overflow when multiplying dimensions read from the file.
                size_t elements = 1;
                for (const auto dim : shape) {
                    if (dim < 0) {
                        return false;
                    }
                    const auto udim = static_cast<size_t>(dim);
                    if (udim != 0 && elements > std::numeric_limits<size_t>::max() / udim) {
                        return false;
                    }
                    elements *= udim;
                }
                if (elements > std::numeric_limits<size_t>::max() / sizeof(float)) {
                    return false;
                }
                const size_t bytes = elements * sizeof(float);
                if (!in_bounds(blob, offset, bytes)) {
                    return false;
                }
                std::vector<float> data(elements);
                if (bytes > 0) {
                    std::memcpy(data.data(), blob.data() + offset, bytes);
                }
                offset += bytes;

                out[name] = std::move(data);
            }

            return offset == end;
        }

    }  // namespace

    bool CheckpointManager::load_checkpoint(const std::string& path,
                                            std::map<std::string, std::vector<float>>& model_params,
                                            std::map<std::string, std::vector<float>>& optimizer_states) {
        auto& impl = *impl_;
        if (!impl.backend) {
            return false;
        }

        if (!impl.backend->exists(path + "/model.bin") || !impl.backend->exists(path + "/optimizer.bin")) {
            return false;
        }

        // Read through the backend so non-filesystem storage works.
        std::vector<char> model_file;
        std::vector<char> optimizer_file;
        try {
            // Read failures and malformed blobs return false, keeping the bool contract.
            // Validate the length prefix against the backend's actual size before resizing.
            const auto read_blob = [&](const std::string& blob_path, std::vector<char>& out) {
                const size_t actual = impl.backend->size(blob_path);
                if (actual < sizeof(size_t)) {
                    throw std::runtime_error("checkpoint blob too short to hold a length prefix: " + blob_path);
                }
                size_t declared = 0;
                impl.backend->read(blob_path, &declared, sizeof(size_t));
                if (declared != actual - sizeof(size_t)) {
                    throw std::runtime_error("checkpoint blob " + blob_path + " declares " + std::to_string(declared) + " payload bytes but holds "
                                             + std::to_string(actual - sizeof(size_t)));
                }
                out.resize(actual);
                impl.backend->read(blob_path, out.data(), out.size());
            };
            read_blob(path + "/model.bin", model_file);
            read_blob(path + "/optimizer.bin", optimizer_file);
        } catch (const std::exception&) {
            return false;
        }

        // Decode into temporaries and commit only on full success.
        std::map<std::string, std::vector<float>> decoded_model;
        std::map<std::string, std::vector<float>> decoded_optimizer;
        if (!decode_tensor_stream(model_file, decoded_model) || !decode_tensor_stream(optimizer_file, decoded_optimizer)) {
            return false;
        }

        // Every decoded tensor requires a matching checksum row; an unreadable or
        // absent manifest is not allowed to bypass verification.
        ManifestChecksums manifest;
        try {
            manifest = read_manifest_checksums(*impl.backend, path + "/manifest.txt");
        } catch (const std::exception&) {
            return false;
        }
        if (!manifest.read_ok) {
            return false;
        }
        const auto& expected = manifest.checksums;
        const auto matches = [&](const std::map<std::string, std::vector<float>>& tensors, const char* section) {
            for (const auto& [name, values] : tensors) {
                const auto it = expected.find(std::string(section) + "/" + name);
                if (it == expected.end()) {
                    return false;
                }
                const void* data = values.empty() ? static_cast<const void*>("") : static_cast<const void*>(values.data());
                if (compute_hash(data, values.size() * sizeof(float)) != it->second) {
                    return false;
                }
            }
            return true;
        };
        const size_t decoded_count = decoded_model.size() + decoded_optimizer.size();
        // The manifest must cover exactly the decoded tensor set: reject missing or extra
        // tensors instead of silently skipping tensors that lack a checksum entry.
        if (expected.size() != decoded_count || (manifest.declared_tensors > 0 && manifest.declared_tensors != decoded_count) || !matches(decoded_model, "model")
            || !matches(decoded_optimizer, "optimizer")) {
            return false;
        }

        model_params = std::move(decoded_model);
        optimizer_states = std::move(decoded_optimizer);
        return true;
    }

    bool CheckpointManager::load_latest_checkpoint(std::map<std::string, std::vector<float>>& model_params, std::map<std::string, std::vector<float>>& optimizer_states) {
        auto& impl = *impl_;

        if (!impl.backend || impl.latest_checkpoint_path.empty()) {
            return false;
        }

        return load_checkpoint(impl.latest_checkpoint_path, model_params, optimizer_states);
    }

    bool CheckpointManager::collect_state_for_checkpoint(std::map<std::string, std::vector<float>>& model_params, std::map<std::string, std::vector<float>>& optimizer_states) {
        auto& impl = *impl_;
        model_params.clear();
        optimizer_states.clear();

        if (impl.state_provider) {
            impl.state_provider(model_params, optimizer_states);
            return !(model_params.empty() && optimizer_states.empty());
        }

        // Without a provider, reuse the most recent non-empty persisted state instead of
        // overwriting real checkpoints with empty tensors.
        if (impl.latest_checkpoint_path.empty()) {
            return false;
        }
        if (!load_checkpoint(impl.latest_checkpoint_path, model_params, optimizer_states)) {
            return false;
        }
        return !(model_params.empty() && optimizer_states.empty());
    }

    void CheckpointManager::on_step_complete(int step) {
        auto& impl = *impl_;
        if (!impl.backend) {
            return;
        }

        // A backwards step counter starts a new run instead of suppressing saves.
        if (step < impl.last_checkpoint_step) {
            impl.last_checkpoint_step = -1;
        }
        if (impl.last_checkpoint_step >= 0 && step - impl.last_checkpoint_step < impl.checkpoint_interval) {
            return;
        }

        std::map<std::string, std::vector<float>> model;
        std::map<std::string, std::vector<float>> optimizer;
        if (!collect_state_for_checkpoint(model, optimizer)) {
            return;
        }
        save_checkpoint(step, model, optimizer);
    }

    void CheckpointManager::trigger_emergency_checkpoint() {
        auto& impl = *impl_;
        if (!impl.auto_checkpoint_on_error || !impl.backend) {
            return;
        }

        std::map<std::string, std::vector<float>> model;
        std::map<std::string, std::vector<float>> optimizer;
        if (!collect_state_for_checkpoint(model, optimizer)) {
            return;
        }

        int emergency_step = (impl.last_checkpoint_step >= 0) ? impl.last_checkpoint_step + 1 : 0;
        save_checkpoint(emergency_step, model, optimizer);
    }

    std::optional<CheckpointInfo> CheckpointManager::get_checkpoint_info(int step) const {
        auto& impl = *impl_;
        if (!impl.backend) {
            return std::nullopt;
        }

        std::string ckpt_dir = "ckpt_" + std::to_string(step);
        if (!impl.backend->exists(ckpt_dir)) {
            return std::nullopt;
        }

        // CheckpointInfo has no default member initialisers; set every field.
        CheckpointInfo info {};
        info.step = step;
        info.path = ckpt_dir;
        // Read the timestamp from the manifest (index 2).
        info.timestamp = 0;
        {
            const std::string manifest_path = ckpt_dir + "/manifest.txt";
            const size_t manifest_size = impl.backend->size(manifest_path);
            if (manifest_size > 0) {
                std::vector<char> buffer(manifest_size);
                try {
                    impl.backend->read(manifest_path, buffer.data(), buffer.size());
                    std::istringstream lines(std::string(buffer.begin(), buffer.end()));
                    std::string line;
                    int index = 0;
                    while (std::getline(lines, line)) {
                        if (index == 2) {  // version, step, timestamp
                            try {
                                info.timestamp = std::stoll(line);
                            } catch (const std::exception&) {
                                info.timestamp = 0;
                            }
                            break;
                        }
                        ++index;
                    }
                } catch (const std::exception&) {
                    info.timestamp = 0;
                }
            }
        }
        // Size comes from the validated length prefix; malformed or unreadable blobs report 0.
        const auto read_declared_size = [&](const std::string& blob_path) -> size_t {
            try {
                if (!impl.backend->exists(blob_path)) {
                    return 0;
                }
                const size_t actual = impl.backend->size(blob_path);
                if (actual < sizeof(size_t)) {
                    return 0;
                }
                size_t declared = 0;
                impl.backend->read(blob_path, &declared, sizeof(size_t));
                if (declared != actual - sizeof(size_t)) {
                    return 0;
                }
                return declared;
            } catch (const std::exception&) {
                return 0;
            }
        };
        const size_t model_size = read_declared_size(ckpt_dir + "/model.bin");
        const size_t optimizer_size = read_declared_size(ckpt_dir + "/optimizer.bin");
        info.size_bytes = model_size > std::numeric_limits<size_t>::max() - optimizer_size ? 0 : model_size + optimizer_size;
        return info;
    }

    std::vector<int> CheckpointManager::available_checkpoints() const {
        auto& impl = *impl_;
        if (!impl.backend) {
            return {};
        }
        std::vector<int> checkpoints;

        auto entries = impl.backend->list("");
        for (const auto& entry : entries) {
            if (entry.rfind("ckpt_", 0) != 0) {
                continue;
            }
            const std::string suffix = entry.substr(5);
            if (suffix.empty()) {
                continue;
            }
            try {
                size_t pos = 0;
                const int step = std::stoi(suffix, &pos);
                if (pos != suffix.size() || entry != "ckpt_" + std::to_string(step)) {
                    continue;  // Ignore malformed or non-canonical names.
                }
                checkpoints.push_back(step);
            } catch (...) {
                // Skip entries beginning with "ckpt_" that are not checkpoint numbers.
            }
        }

        std::sort(checkpoints.begin(), checkpoints.end());
        return checkpoints;
    }

    void CheckpointManager::cleanup_old_checkpoints() {
        auto& impl = *impl_;
        if (!impl.backend) {
            return;
        }

        auto checkpoints = available_checkpoints();
        const std::string latest_before = impl.latest_checkpoint_path;
        bool latest_alive = false;
        while (static_cast<int>(checkpoints.size()) > impl.max_checkpoints_to_keep) {
            int to_remove = checkpoints.front();
            std::string ckpt_dir = "ckpt_" + std::to_string(to_remove);
            impl.backend->remove(ckpt_dir);
            checkpoints.erase(checkpoints.begin());
        }
        if (!latest_before.empty()) {
            for (const int step : checkpoints) {
                if (latest_before == "ckpt_" + std::to_string(step)) {
                    latest_alive = true;
                    break;
                }
            }
            if (!latest_alive) {
                impl.latest_checkpoint_path = checkpoints.empty() ? std::string {} : "ckpt_" + std::to_string(checkpoints.back());
            }
        }
    }

    bool CheckpointManager::validate_checkpoint(const std::string& path) {
        auto& impl = *impl_;
        if (!impl.backend) {
            return false;
        }

        return impl.backend->exists(path + "/manifest.txt") && impl.backend->exists(path + "/model.bin") && impl.backend->exists(path + "/optimizer.bin");
    }

}  // namespace nova::checkpoint
