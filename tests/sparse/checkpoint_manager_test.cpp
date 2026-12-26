/**
 * @file checkpoint_manager_test.cpp
 * @brief Contracts for checkpoint save/load and the storage backend
 */

#include <cuda/checkpoint/checkpoint_manager.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <set>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace nova::checkpoint::test {

    namespace {

        // In-memory backend: proves the save/load path goes through the abstraction
        // rather than touching the filesystem directly.
        class InMemoryBackend : public StorageBackend {
        public:
            void write(const std::string& path, const void* data, size_t size) override {
                auto& blob = files_[path];
                const auto* bytes = static_cast<const char*>(data);
                blob.assign(bytes, bytes + size);
            }

            void read(const std::string& path, void* data, size_t size) override {
                const auto it = files_.find(path);
                if (it == files_.end()) {
                    throw std::runtime_error("missing blob: " + path);
                }
                if (it->second.size() < size) {
                    throw std::runtime_error("short blob: " + path);
                }
                std::memcpy(data, it->second.data(), size);
            }

            size_t size(const std::string& path) override {
                const auto it = files_.find(path);
                return it == files_.end() ? 0u : it->second.size();
            }

            std::vector<char> read_all(const std::string& path) const {
                const auto it = files_.find(path);
                return it == files_.end() ? std::vector<char> {} : it->second;
            }

            /// Flip one byte of a stored blob, simulating bit rot on the backup medium.
            bool corrupt_byte_at(const std::string& path, size_t offset) {
                const auto it = files_.find(path);
                if (it == files_.end() || offset >= it->second.size()) {
                    return false;
                }
                it->second[offset] ^= 0xFF;
                return true;
            }

            bool exists(const std::string& path) const override {
                if (files_.count(path) > 0 || directories_.count(path) > 0) {
                    return true;
                }
                const std::string prefix = path + "/";
                for (const auto& [blob_path, blob] : files_) {
                    (void)blob;
                    if (blob_path.rfind(prefix, 0) == 0) {
                        return true;
                    }
                }
                return false;
            }

            void remove(const std::string& path) override {
                const std::string prefix = path + "/";
                for (auto it = files_.begin(); it != files_.end();) {
                    if (it->first == path || it->first.rfind(prefix, 0) == 0) {
                        it = files_.erase(it);
                    } else {
                        ++it;
                    }
                }
                directories_.erase(path);
            }

            std::vector<std::string> list(const std::string& dir) const override {
                std::vector<std::string> result;
                const std::string prefix = dir.empty() ? "" : dir + "/";
                for (const auto& [path, blob] : files_) {
                    (void)blob;
                    std::string relative = path;
                    if (!prefix.empty() && relative.rfind(prefix, 0) == 0) {
                        relative = relative.substr(prefix.size());
                    }
                    const auto slash = relative.find('/');
                    result.push_back(slash == std::string::npos ? relative : relative.substr(0, slash));
                }
                // Deduplicate top-level entries.
                std::sort(result.begin(), result.end());
                result.erase(std::unique(result.begin(), result.end()), result.end());
                return result;
            }

            void create_directory(const std::string& path) override { directories_.insert(path); }

            std::string resolve_path(const std::string& path) const override { return path; }

            size_t blob_count() const { return files_.size(); }

            /// Drop the last `bytes` bytes of a blob, keeping its length prefix
            /// (simulates a short read from a partially written checkpoint).
            void truncate(const std::string& path, size_t bytes) {
                auto& blob = files_.at(path);
                if (bytes >= blob.size()) {
                    blob.clear();
                    return;
                }
                blob.resize(blob.size() - bytes);
            }

            /// Overwrite an 8-byte length field inside a blob, creating a stream
            /// whose prefix matches the buffer but whose inner length does not.
            void overwrite_length(const std::string& path, size_t offset, size_t value) {
                auto& blob = files_.at(path);
                if (offset > blob.size() || sizeof(value) > blob.size() - offset) {
                    throw std::out_of_range("blob offset past the end: " + path);
                }
                std::memcpy(blob.data() + offset, &value, sizeof(value));
            }

        private:
            std::map<std::string, std::vector<char>> files_;
            std::set<std::string> directories_;
        };

        std::map<std::string, std::vector<float>> sample_tensors() {
            return {
                {"weight", {1.0f, 2.0f, 3.0f, 4.0f}},
                {"bias", {0.5f, -0.5f}},
            };
        }

    }  // namespace

    // Every member dereferenced a null impl_; reaching this line is the assertion.
    TEST(CheckpointManagerTest, ConfigurationSettersDoNotCrash) {
        auto& manager = CheckpointManager::instance();

        EXPECT_NO_THROW(manager.set_checkpoint_interval(500));
        EXPECT_NO_THROW(manager.set_max_checkpoints_to_keep(2));
        EXPECT_NO_THROW(manager.enable_incremental_checkpointing(true));
        EXPECT_NO_THROW(manager.set_full_checkpoint_interval(5));
        EXPECT_NO_THROW(manager.set_auto_checkpoint_on_error(false));
        manager.set_auto_checkpoint_on_error(true);
    }

    // save_checkpoint() must work with the backend's relative paths.
    TEST(CheckpointManagerTest, SavesAndLoadsThroughTheBackend) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();

        EXPECT_NO_THROW(manager.save_checkpoint(5, model, optimizer));
        EXPECT_GT(backend->blob_count(), 0u) << "nothing was written";

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_5", loaded_model, loaded_optimizer)) << "the checkpoint just written must be loadable";

        ASSERT_EQ(loaded_model.size(), model.size());
        for (const auto& [name, values] : model) {
            ASSERT_TRUE(loaded_model.count(name)) << "missing tensor " << name;
            EXPECT_EQ(loaded_model[name], values) << "tensor " << name << " round-tripped wrong";
        }
        EXPECT_EQ(loaded_optimizer.size(), optimizer.size());
    }

    // Saving with no tensors passes an empty vector's possibly-null data() to memcpy;
    // this is UB even for a zero count and must be avoided.
    TEST(CheckpointManagerTest, SavingAnEmptyManifestIsWellDefined) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);

        const std::map<std::string, std::vector<float>> nothing;

        EXPECT_NO_THROW(manager.save_checkpoint(1, nothing, nothing)) << "an empty manifest must save without undefined behaviour";
        EXPECT_GT(backend->blob_count(), 0u) << "the checkpoint files should still be written";

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_TRUE(manager.load_checkpoint("ckpt_1", loaded_model, loaded_optimizer)) << "an empty checkpoint must load back";
        EXPECT_TRUE(loaded_model.empty());
        EXPECT_TRUE(loaded_optimizer.empty());
    }

    // A checkpoint whose bytes no longer match what was written must not be loaded.
    // load_checkpoint() must verify the per-tensor SHA-256 recorded in the manifest.
    TEST(CheckpointManagerTest, LoadRejectsACheckpointWhosePayloadNoLongerMatches) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        EXPECT_NO_THROW(manager.save_checkpoint(1, model, optimizer));

        std::map<std::string, std::vector<float>> ok_model;
        std::map<std::string, std::vector<float>> ok_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_1", ok_model, ok_optimizer)) << "the freshly written checkpoint must load";

        // Flip the last payload byte so the frame stays intact and only a value changes.
        // Corrupting earlier offsets could hit a length or shape field instead.
        const size_t length = backend->size("ckpt_1/model.bin");
        ASSERT_GT(length, sizeof(size_t) + 1) << "the blob is only a length prefix";
        ASSERT_TRUE(backend->corrupt_byte_at("ckpt_1/model.bin", length - 1)) << "could not corrupt the payload";
        // A corrupt payload can still decode; the checksum is what must catch it.
        EXPECT_FALSE(manager.load_checkpoint("ckpt_1", ok_model, ok_optimizer)) << "a payload that no longer matches its checksum must be refused";
    }

    // The length prefix sizes an allocation before decoding; it must not exceed the backend's
    // actual length.
    TEST(CheckpointManagerTest, LoadRejectsALengthPrefixThatDisagreesWithTheBlobSize) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);

        EXPECT_NO_THROW(manager.save_checkpoint(2, sample_tensors(), sample_tensors()));

        std::map<std::string, std::vector<float>> model;
        std::map<std::string, std::vector<float>> optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_2", model, optimizer)) << "the fresh checkpoint must load";

        // Rewrite only the 8-byte prefix, leaving the payload untouched.
        auto blob = backend->read_all("ckpt_2/model.bin");
        ASSERT_GT(blob.size(), sizeof(size_t));
        const size_t lie = size_t(1) << 40;  // 1 TiB, far past anything this blob could hold
        std::memcpy(blob.data(), &lie, sizeof(size_t));
        backend->write("ckpt_2/model.bin", blob.data(), blob.size());

        std::map<std::string, std::vector<float>> model_after;
        std::map<std::string, std::vector<float>> optimizer_after;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_2", model_after, optimizer_after)) << "a length prefix larger than the blob must be refused, not allocated";
    }

    TEST(CheckpointManagerTest, LoadReturnsFalseForAMissingCheckpoint) {
        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);

        std::map<std::string, std::vector<float>> model;
        std::map<std::string, std::vector<float>> optimizer;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_999", model, optimizer));
        EXPECT_TRUE(model.empty());
    }

    // timestamp and size_bytes must be initialised and reflect the manifest.
    TEST(CheckpointManagerTest, CheckpointInfoIsFullyInitialised) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.save_checkpoint(7, sample_tensors(), sample_tensors());

        const auto info = manager.get_checkpoint_info(7);
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->step, 7);
        EXPECT_EQ(info->path, "ckpt_7");
        // Assert the values actually read from the manifest; timestamp must be plausible
        // wall-clock nanoseconds.
        EXPECT_GT(info->timestamp, 0) << "the timestamp save_checkpoint() records must be read back, not replaced with 0";

        // It must be a plausible wall-clock reading for a checkpoint written moments ago, in
        // nanoseconds since the epoch like the manifest stores it.
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        EXPECT_LT(info->timestamp, now_ns + 60LL * 1000 * 1000 * 1000) << "timestamp is in the future";
        EXPECT_GT(info->timestamp, now_ns - 3600LL * 1000 * 1000 * 1000) << "timestamp is more than an hour old for a checkpoint just written";
        EXPECT_GT(info->size_bytes, 0u) << "a checkpoint with tensors has a non-zero payload";
    }

    TEST(CheckpointManagerTest, UnknownStepHasNoInfo) {
        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);

        EXPECT_FALSE(manager.get_checkpoint_info(4242).has_value());
    }

    TEST(CheckpointManagerTest, AvailableCheckpointsAreSortedAndParsed) {
        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);

        manager.save_checkpoint(20, sample_tensors(), sample_tensors());
        manager.save_checkpoint(3, sample_tensors(), sample_tensors());

        const std::vector<int> steps = manager.available_checkpoints();
        ASSERT_GE(steps.size(), 2u);
        EXPECT_TRUE(std::is_sorted(steps.begin(), steps.end())) << "checkpoints must come back in step order";
        EXPECT_NE(std::find(steps.begin(), steps.end(), 3), steps.end());
        EXPECT_NE(std::find(steps.begin(), steps.end(), 20), steps.end());
    }

    TEST(CheckpointManagerTest, ValidateRejectsAnIncompleteCheckpoint) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);

        EXPECT_FALSE(manager.validate_checkpoint("ckpt_1")) << "nothing has been written yet";

        manager.save_checkpoint(1, sample_tensors(), sample_tensors());
        EXPECT_TRUE(manager.validate_checkpoint("ckpt_1"));
    }

    TEST(CheckpointManagerTest, ComputeHashIsDeterministicAndSizeSensitive) {
        auto& manager = CheckpointManager::instance();

        const std::string payload = "nova-checkpoint";
        const std::string first = manager.compute_hash(payload.data(), payload.size());
        const std::string second = manager.compute_hash(payload.data(), payload.size());

        EXPECT_EQ(first, second);
        EXPECT_EQ(first.size(), 64u) << "SHA-256 renders as 64 hex characters";
        EXPECT_NE(first, manager.compute_hash(payload.data(), payload.size() - 1));
        // Lowercase hex, no separators.
        EXPECT_EQ(first.find_first_not_of("0123456789abcdef"), std::string::npos);
    }

    // FileStorageBackend must be constructible from another translation unit, and size()
    // must report the blob length.
    TEST(CheckpointManagerTest, BackendReportsBlobSize) {
        auto backend = std::make_shared<InMemoryBackend>();
        const char payload[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
        backend->write("blob.bin", payload, sizeof(payload));

        EXPECT_EQ(backend->size("blob.bin"), sizeof(payload)) << "a 9-byte blob must report 9";
        EXPECT_EQ(backend->size("absent.bin"), 0u) << "a missing blob has no size, and 0 says so without throwing";
    }

    TEST(FileStorageBackendTest, SizeIsTheFileLength) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_size_probe";
        std::filesystem::remove_all(path);
        FileStorageBackend backend(path.string());
        const std::string payload = "0123456789abcdef";  // 16 bytes, not just the common sizes
        backend.write("f.bin", payload.data(), payload.size());

        EXPECT_EQ(backend.size("f.bin"), payload.size());
        EXPECT_EQ(backend.size("missing.bin"), 0u) << "a missing file reports 0 rather than throwing";
    }

    TEST(FileStorageBackendTest, CanBeConstructedOutsideItsOwnSourceFile) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_backend_test";
        std::filesystem::remove_all(path);

        EXPECT_NO_THROW({
            FileStorageBackend backend(path.string());
            const std::string payload = "hello";
            backend.write("note.txt", payload.data(), payload.size());
            EXPECT_TRUE(backend.exists("note.txt"));

            std::string readback(payload.size(), '\0');
            backend.read("note.txt", readback.data(), readback.size());
            EXPECT_EQ(readback, payload);
        });

        std::filesystem::remove_all(path);
    }

    TEST(FileStorageBackendTest, RejectsAbsolutePathsAndTraversal) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_path_test";
        std::filesystem::remove_all(path);
        FileStorageBackend backend(path.string());

        EXPECT_THROW(backend.resolve_path("/etc/passwd"), std::invalid_argument) << "absolute paths escape the base directory";
        EXPECT_THROW(backend.resolve_path("../escape"), std::invalid_argument) << "traversal escapes the base directory";

        std::filesystem::remove_all(path);
    }

    // Path traversal checks must reject only whole ".." path components, not filenames
    // that merely contain two consecutive dots.
    TEST(FileStorageBackendTest, TraversalIsAPathComponentNotASubstring) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_component_test";
        std::filesystem::remove_all(path);
        FileStorageBackend backend(path.string());

        // Names that merely contain ".." must resolve.
        EXPECT_NO_THROW(backend.resolve_path("file..name.bin")) << "two dots inside a filename are not traversal";
        EXPECT_NO_THROW(backend.resolve_path("v1..2/weights.bin")) << "two dots inside a directory name are not traversal";
        EXPECT_NO_THROW(backend.resolve_path("..leading")) << "a name starting with dots is not traversal";
        EXPECT_NO_THROW(backend.resolve_path("trailing..")) << "a name ending with dots is not traversal";

        // And they must land inside the base directory.
        const std::string resolved = backend.resolve_path("file..name.bin");
        EXPECT_EQ(resolved.find(path.string()), 0u) << "resolved outside the base directory: " << resolved;

        // Real traversal is still refused, in every position.
        EXPECT_THROW(backend.resolve_path(".."), std::invalid_argument);
        EXPECT_THROW(backend.resolve_path("../escape"), std::invalid_argument);
        EXPECT_THROW(backend.resolve_path("sub/../../escape"), std::invalid_argument);
        EXPECT_THROW(backend.resolve_path("a/.."), std::invalid_argument);

        // A file with two dots in its name must survive a real write/read round trip, which is
        // the case a user actually hits (version strings in tensor names).
        const char payload[] = "weights";
        ASSERT_NO_THROW(backend.write("model..v2.bin", payload, sizeof(payload) - 1));
        char readback[sizeof(payload)] = {};
        ASSERT_NO_THROW(backend.read("model..v2.bin", readback, sizeof(payload) - 1));
        EXPECT_STREQ(readback, payload);

        std::filesystem::remove_all(path);
    }

    // read() must fail on a short file instead of leaving the buffer's tail as file content.
    TEST(FileStorageBackendTest, ShortReadIsRejected) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_short_read_test";
        std::filesystem::remove_all(path);
        FileStorageBackend backend(path.string());

        const std::string payload = "0123456789";
        backend.write("short.bin", payload.data(), payload.size());

        std::vector<char> buffer(payload.size(), '\x7f');
        EXPECT_NO_THROW(backend.read("short.bin", buffer.data(), payload.size()));

        // Ask for more than the file holds: the tail of the buffer must not be
        // silently accepted as file content.
        std::vector<char> oversized(payload.size() + 8, '\x7f');
        EXPECT_THROW(backend.read("short.bin", oversized.data(), oversized.size()), std::runtime_error);

        std::filesystem::remove_all(path);
    }

    // Rotation must remove old checkpoint directories recursively.
    TEST(CheckpointManagerTest, RotationKeepsTheNewestAndDeletesTheRest) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_rotation_test";
        std::filesystem::remove_all(path);

        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<FileStorageBackend>(path.string()), nullptr);
        manager.set_max_checkpoints_to_keep(3);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();

        for (int step = 0; step <= 5; ++step) {
            EXPECT_NO_THROW(manager.save_checkpoint(step, model, optimizer)) << "saving step " << step << " must not throw";
        }

        const std::vector<int> remaining = manager.available_checkpoints();
        std::vector<int> expected = {3, 4, 5};
        EXPECT_EQ(remaining, expected) << "the three newest checkpoints must survive rotation";

        // The survivors must still load: deleting the right directories is only half
        // the contract, and a recursive remove of the wrong one would leave
        // directories that exist but cannot be read.
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_TRUE(manager.load_checkpoint("ckpt_5", loaded_model, loaded_optimizer));
        EXPECT_EQ(loaded_model.size(), model.size());

        manager.set_max_checkpoints_to_keep(3);
        std::filesystem::remove_all(path);
    }

    // The decoder must reject internal lengths that exceed the blob's bounds, not only
    // truncated blobs caught by the backend.
    TEST(CheckpointManagerTest, InconsistentInnerLengthIsRejectedInsteadOfOverRead) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(100);

        manager.save_checkpoint(1, sample_tensors(), sample_tensors());

        // Layout: [8-byte payload length][8-byte first name length][name...]. Claim a
        // name longer than the whole blob; the decoder must refuse rather than
        // construct a string from bytes that are not there.
        backend->overwrite_length("ckpt_1/model.bin", sizeof(size_t), 1u << 20);

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_1", loaded_model, loaded_optimizer));
        EXPECT_TRUE(loaded_model.empty()) << "a rejected load must not leave partial tensors in the caller's map";
    }

    // The outer length prefix claiming more payload than the blob holds: caught by the
    // decoder's first check, before any field is read.
    TEST(CheckpointManagerTest, InconsistentPayloadLengthIsRejected) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(100);

        manager.save_checkpoint(2, sample_tensors(), sample_tensors());
        backend->overwrite_length("ckpt_2/model.bin", 0, 1u << 20);

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_2", loaded_model, loaded_optimizer));
    }

    // A truncated blob must be reported as unloadable, not thrown out of a function
    // whose contract is a bool, and it must not leave a half-decoded model behind.
    TEST(CheckpointManagerTest, TruncatedBlobIsReportedAsUnloadable) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(100);

        std::map<std::string, std::vector<float>> model;
        for (int i = 0; i < 8; ++i) {
            model["w" + std::to_string(i)] = std::vector<float>(4, static_cast<float>(i));
        }
        model["big"] = std::vector<float>(256, 7.0f);
        manager.save_checkpoint(3, model, sample_tensors());

        backend->truncate("ckpt_3/model.bin", 16);

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        bool loaded = true;
        EXPECT_NO_THROW(loaded = manager.load_checkpoint("ckpt_3", loaded_model, loaded_optimizer));
        EXPECT_FALSE(loaded) << "a truncated checkpoint must be rejected, not half-decoded";
        EXPECT_TRUE(loaded_model.empty()) << "a rejected load must not leave partial tensors in the caller's map";
        EXPECT_TRUE(loaded_optimizer.empty()) << "a rejected load must not touch the optimizer map either";
    }

    // max_checkpoints_to_keep must reject <= 0; a keep of 0 would delete every checkpoint,
    // including the one just saved, while reporting success.
    TEST(CheckpointManagerTest, ARetentionCountThatKeepsNothingIsRefused) {
        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);

        EXPECT_THROW(manager.set_max_checkpoints_to_keep(0), std::invalid_argument) << "keep 0 deletes every checkpoint, including the one just saved";
        EXPECT_THROW(manager.set_max_checkpoints_to_keep(-1), std::invalid_argument);

        // A positive count is still accepted, and the rotation it drives still works.
        EXPECT_NO_THROW(manager.set_max_checkpoints_to_keep(1));

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        manager.save_checkpoint(1, model, optimizer);
        manager.save_checkpoint(2, model, optimizer);
        EXPECT_EQ(manager.available_checkpoints(), (std::vector<int> {2})) << "keep 1 retains only the newest";
    }

    // The checkpoint interval must also reject <= 0, which would checkpoint on every step.
    TEST(CheckpointManagerTest, ACheckpointIntervalOfZeroIsRefused) {
        auto& manager = CheckpointManager::instance();
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);

        EXPECT_THROW(manager.set_checkpoint_interval(0), std::invalid_argument) << "interval 0 saves on every step";
        EXPECT_THROW(manager.set_checkpoint_interval(-5), std::invalid_argument);
        EXPECT_NO_THROW(manager.set_checkpoint_interval(100));

        // The full-checkpoint interval has the same meaning and the same hazard.
        EXPECT_THROW(manager.set_full_checkpoint_interval(0), std::invalid_argument);
        EXPECT_NO_THROW(manager.set_full_checkpoint_interval(500));
    }

    TEST(CheckpointManagerTest, OnStepCompleteRefusesToWriteEmptyStateWithoutAProvider) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_checkpoint_interval(1);
        manager.set_auto_checkpoint_on_error(true);
        manager.set_state_provider(nullptr);

        manager.on_step_complete(10);
        manager.trigger_emergency_checkpoint();

        EXPECT_TRUE(manager.available_checkpoints().empty()) << "empty dummy state must not be persisted";
        EXPECT_EQ(backend->blob_count(), 0u);
    }

    TEST(CheckpointManagerTest, OnStepCompleteUsesRegisteredStateProvider) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_checkpoint_interval(1);
        manager.set_max_checkpoints_to_keep(10);
        manager.set_auto_checkpoint_on_error(true);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        manager.set_state_provider([&](std::map<std::string, std::vector<float>>& m, std::map<std::string, std::vector<float>>& o) {
            m = model;
            o = optimizer;
        });

        manager.on_step_complete(5);
        manager.trigger_emergency_checkpoint();
        manager.set_state_provider(nullptr);

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_5", loaded_model, loaded_optimizer));
        EXPECT_EQ(loaded_model, model);
        EXPECT_EQ(loaded_optimizer, optimizer);

        std::map<std::string, std::vector<float>> emergency_model;
        std::map<std::string, std::vector<float>> emergency_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_6", emergency_model, emergency_optimizer));
        EXPECT_EQ(emergency_model, model);
        EXPECT_EQ(emergency_optimizer, optimizer);
    }

    TEST(CheckpointManagerTest, ScheduledCheckpointReusesLatestNonEmptyState) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_checkpoint_interval(50);
        manager.set_max_checkpoints_to_keep(10);
        manager.set_state_provider(nullptr);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        manager.save_checkpoint(1000, model, optimizer);
        manager.on_step_complete(10);

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_10", loaded_model, loaded_optimizer));
        EXPECT_EQ(loaded_model, model) << "a scheduled checkpoint must not replace state with empty maps";
        EXPECT_EQ(loaded_optimizer, optimizer);
    }

    // on_step_complete() must still checkpoint when step goes backwards (a restarted or
    // resumed run), not suppress saves until the counter passes the old high-water mark.
    TEST(CheckpointManagerTest, AStepCounterGoingBackwardsDoesNotStopCheckpointing) {
        auto& manager = CheckpointManager::instance();
        // Fresh backend and large keep count: the manager is a singleton, so leftover settings
        // from other cases could prune what this case writes.
        manager.initialize(std::make_shared<InMemoryBackend>(), nullptr);
        manager.set_max_checkpoints_to_keep(10);
        manager.set_checkpoint_interval(100);

        const std::map<std::string, std::vector<float>> model {{"w", {1.0f}}};
        const std::map<std::string, std::vector<float>> optimizer;

        // Establish a high-water mark at step 1000 through the public save path.
        manager.save_checkpoint(1000, model, optimizer);
        manager.set_checkpoint_interval(100);

        const auto before = manager.available_checkpoints();

        // A run that restarts and counts from a lower number must still get checkpoints.
        manager.on_step_complete(100);
        manager.on_step_complete(200);

        const auto after = manager.available_checkpoints();
        EXPECT_GT(after.size(), before.size()) << "two steps ran past the interval but no checkpoint was written: the counter went "
                                                  "backwards, `step - last` was negative, and the interval test read that as 'not due yet'";
        // Both steps after the counter went backwards must get their own checkpoint despite
        // the earlier checkpoint at step 1000 still being on disk.
        EXPECT_NE(std::find(after.begin(), after.end(), 100), after.end()) << "step 100 after the counter went backwards wrote no checkpoint";
        EXPECT_NE(std::find(after.begin(), after.end(), 200), after.end()) << "step 200 after the counter went backwards wrote no checkpoint";
    }

    TEST(CheckpointManagerTest, EmptyTensorValuesRoundTripWithoutNullCopies) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(10);

        const std::map<std::string, std::vector<float>> model {{"empty", {}}, {"full", {1.0f, 2.0f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {}}};

        EXPECT_NO_THROW(manager.save_checkpoint(41, model, optimizer));
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        ASSERT_TRUE(manager.load_checkpoint("ckpt_41", loaded_model, loaded_optimizer));
        EXPECT_EQ(loaded_model, model);
        EXPECT_EQ(loaded_optimizer, optimizer);
    }

    TEST(CheckpointManagerTest, TensorNamesWithWhitespaceOrControlCharactersAreRejected) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(10);

        const auto blobs_before = backend->blob_count();
        EXPECT_THROW(manager.save_checkpoint(50, {{"bad name", {1.0f}}}, {}), std::invalid_argument);
        EXPECT_THROW(manager.save_checkpoint(50, {{"bad\nname", {1.0f}}}, {}), std::invalid_argument);
        EXPECT_THROW(manager.save_checkpoint(50, {}, {{"bad\tname", {1.0f}}}), std::invalid_argument);
        EXPECT_EQ(backend->blob_count(), blobs_before) << "a rejected name must not write a partial checkpoint";
    }

    TEST(CheckpointManagerTest, MalformedCheckpointNamesAreIgnoredDuringCleanup) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(2);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        manager.save_checkpoint(5, model, optimizer);
        manager.save_checkpoint(10, model, optimizer);

        backend->create_directory("ckpt_5junk");
        backend->create_directory("ckpt_");
        backend->create_directory("ckpt_abc");
        backend->create_directory("ckpt_5extra");

        EXPECT_EQ(manager.available_checkpoints(), (std::vector<int> {5, 10}));
        EXPECT_NO_THROW(manager.cleanup_old_checkpoints());
        EXPECT_TRUE(backend->exists("ckpt_5")) << "malformed names must not make cleanup delete a real checkpoint";
        EXPECT_TRUE(backend->exists("ckpt_10"));
    }

    TEST(CheckpointManagerTest, LoadRejectsPayloadMissingATensor) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(10);

        const std::map<std::string, std::vector<float>> model {{"a", {1.0f}}, {"b", {2.0f, 3.0f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m", {0.5f}}};
        manager.save_checkpoint(7, model, optimizer);

        const std::string blob_path = "ckpt_7/model.bin";
        auto blob = backend->read_all(blob_path);
        ASSERT_GT(blob.size(), sizeof(size_t));
        const size_t payload = blob.size() - sizeof(size_t);
        const size_t last_record = sizeof(size_t) + 1 + sizeof(size_t) + sizeof(int64_t) + sizeof(int) + 2 * sizeof(float);
        ASSERT_GT(payload, last_record);
        const size_t new_payload = payload - last_record;
        std::vector<char> trimmed(sizeof(size_t) + new_payload);
        std::memcpy(trimmed.data(), &new_payload, sizeof(size_t));
        std::memcpy(trimmed.data() + sizeof(size_t), blob.data() + sizeof(size_t), new_payload);
        backend->write(blob_path, trimmed.data(), trimmed.size());

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_7", loaded_model, loaded_optimizer)) << "a payload missing a tensor whose checksum the manifest records must be refused";
        EXPECT_TRUE(loaded_model.empty());
        EXPECT_TRUE(loaded_optimizer.empty());
    }

    TEST(CheckpointManagerTest, LoadRejectsACheckpointWithAMissingManifest) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(10);

        const auto model = sample_tensors();
        manager.save_checkpoint(11, model, sample_tensors());
        backend->remove("ckpt_11/manifest.txt");

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_FALSE(manager.load_checkpoint("ckpt_11", loaded_model, loaded_optimizer)) << "missing manifest must not bypass checksum verification";
        EXPECT_TRUE(loaded_model.empty());
        EXPECT_TRUE(loaded_optimizer.empty());
    }

    TEST(CheckpointManagerTest, RotationOfAnOutOfOrderStepKeepsLatestLoadable) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(3);

        const auto model = sample_tensors();
        const auto optimizer = sample_tensors();
        manager.save_checkpoint(100, model, optimizer);
        manager.save_checkpoint(101, model, optimizer);
        manager.save_checkpoint(102, model, optimizer);
        manager.save_checkpoint(50, model, optimizer);

        EXPECT_EQ(manager.available_checkpoints(), (std::vector<int> {100, 101, 102}));
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        EXPECT_TRUE(manager.load_latest_checkpoint(loaded_model, loaded_optimizer)) << "the latest pointer must not name the checkpoint rotation just removed";
        EXPECT_EQ(loaded_model, model);
        EXPECT_EQ(loaded_optimizer, optimizer);
    }

    TEST(CheckpointManagerTest, CheckpointInfoSurvivesMalformedBlobSizes) {
        auto& manager = CheckpointManager::instance();
        auto backend = std::make_shared<InMemoryBackend>();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(10);

        manager.save_checkpoint(9, sample_tensors(), sample_tensors());
        backend->truncate("ckpt_9/model.bin", backend->size("ckpt_9/model.bin"));
        backend->truncate("ckpt_9/optimizer.bin", backend->size("ckpt_9/optimizer.bin"));

        std::optional<CheckpointInfo> info;
        EXPECT_NO_THROW(info = manager.get_checkpoint_info(9));
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->step, 9);
        EXPECT_EQ(info->size_bytes, 0u);

        manager.save_checkpoint(10, sample_tensors(), sample_tensors());
        backend->overwrite_length("ckpt_10/model.bin", 0, std::numeric_limits<size_t>::max());
        EXPECT_NO_THROW(info = manager.get_checkpoint_info(10));
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->size_bytes, backend->size("ckpt_10/optimizer.bin") - sizeof(size_t));
    }

    TEST(CheckpointManagerTest, InitializeRejectsANullBackend) {
        auto& manager = CheckpointManager::instance();
        EXPECT_THROW(manager.initialize(nullptr, nullptr), std::invalid_argument);
    }

    TEST(FileStorageBackendTest, RemoveRejectsEmptyAndRootResolvingPaths) {
        const auto path = std::filesystem::temp_directory_path() / "nova_ckpt_remove_root_test";
        std::filesystem::remove_all(path);
        FileStorageBackend backend(path.string());
        const std::string payload = "keep";
        backend.write("child.txt", payload.data(), payload.size());

        EXPECT_THROW(backend.remove(""), std::invalid_argument);
        EXPECT_THROW(backend.remove("."), std::invalid_argument);
        EXPECT_TRUE(std::filesystem::exists(path)) << "removing the root path must not delete the backend directory";
        EXPECT_TRUE(std::filesystem::exists(path / "child.txt"));

        EXPECT_NO_THROW(backend.remove("child.txt"));
        EXPECT_FALSE(std::filesystem::exists(path / "child.txt"));
        std::filesystem::remove_all(path);
    }

}  // namespace nova::checkpoint::test
