#include "cuda/topology/topology_map.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>

// Hostname lookup: unistd.h on POSIX, winsock2.h on Windows.
#if defined(_WIN32)
#include <winsock2.h>
#else
#include <unistd.h>
#endif

namespace {

    /// Overwrite an environment variable (setenv / _putenv_s).
    bool set_env(const char* name, const std::string& value) {
#if defined(_WIN32)
        return ::_putenv_s(name, value.c_str()) == 0;
#else
        return ::setenv(name, value.c_str(), 1) == 0;
#endif
    }

    bool file_exists(const std::string& path) {
        std::ifstream f(path);
        return f.good();
    }

    /// Parse one sysfs integer; returns nullopt for empty, non-numeric, or out-of-range content.
    std::optional<long long> parse_sysfs_int(const std::string& text) {
        if (text.empty()) {
            return std::nullopt;
        }
        try {
            size_t consumed = 0;
            const long long value = std::stoll(text, &consumed);
            // Allow trailing whitespace; reject trailing junk.
            for (size_t i = consumed; i < text.size(); ++i) {
                const char c = text[i];
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    return std::nullopt;
                }
            }
            return value;
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }

    std::string read_file(const std::string& path) {
        std::ifstream f(path);
        if (!f.good()) {
            return "";
        }
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

}  // namespace

namespace cuda::topology {

    PathType TopologyMap::classify_path(int other_node_id, const std::string& other_hostname) const {
        if (node_id == other_node_id) {
            return PathType::IntraNode;
        }
        // Missing hostnames carry no identity; two empty strings are not the same host.
        if (!hostname.empty() && !other_hostname.empty() && hostname == other_hostname) {
            return PathType::IntraNode;
        }
        return PathType::InterNode;
    }

    NicInfo TopologyMap::select_best_nic() const {
        // Rank: RDMA with known speed, RDMA without speed, non-RDMA with speed, then other.
        const auto rank_of = [](const NicInfo& nic) {
            if (nic.is_rdma_capable) {
                return nic.bandwidth_gbps > 0 ? 0 : 1;
            }
            return nic.bandwidth_gbps > 0 ? 2 : 3;
        };

        const NicInfo* best = nullptr;
        for (const auto& nic : nics) {
            if (best == nullptr) {
                best = &nic;
                continue;
            }
            const int candidate_rank = rank_of(nic);
            const int current_rank = rank_of(*best);
            if (candidate_rank != current_rank) {
                if (candidate_rank < current_rank) {
                    best = &nic;
                }
                continue;
            }
            // Within a rank, more bandwidth wins; ties keep the earlier interface.
            if (nic.bandwidth_gbps > best->bandwidth_gbps) {
                best = &nic;
            }
        }
        return best != nullptr ? *best : NicInfo {};
    }

    bool TopologyMap::has_rdma() const {
        for (const auto& nic : nics) {
            if (nic.is_rdma_capable) {
                return true;
            }
        }
        return false;
    }

    std::string TopologyMap::network_type() const {
        NicInfo best = select_best_nic();
        switch (best.type) {
            case NicType::InfiniBand:
                return "InfiniBand";
            case NicType::RoCE:
                return "RoCE";
            case NicType::Ethernet:
                return "Ethernet";
            default:
                return "Unknown";
        }
    }

    TopologyMap TopologyDetector::detect() {
        TopologyMap map;

        char hostname[256];
        if (gethostname(hostname, sizeof(hostname)) == 0) {
            map.hostname = hostname;
        }

#if defined(__linux__)
        try {
            const std::string sys_class_net = "/sys/class/net";
            for (const auto& entry : std::filesystem::directory_iterator(sys_class_net)) {
                std::string name = entry.path().filename().string();
                if (name == "lo" || name == "docker0") {
                    continue;
                }

                // Skip entries without a `type` file (e.g. bonding_masters).
                const auto type_path = entry.path() / "type";
                if (!file_exists(type_path.string())) {
                    continue;
                }

                NicInfo nic;
                nic.name = name;

                // Missing or non-numeric type falls back to Unknown without aborting enumeration.
                const std::string type_str = read_file(type_path.string());
                const auto parsed_type = parse_sysfs_int(type_str);
                if (!parsed_type.has_value()) {
                    nic.type = NicType::Unknown;
                } else if (*parsed_type == 32) {
                    nic.type = NicType::InfiniBand;
                } else {
                    nic.type = NicType::Ethernet;
                }

                nic.is_rdma_capable = is_rdma_capable(name);
                nic.bandwidth_gbps = estimate_bandwidth(name);

                const auto addr_path = entry.path() / "address";
                if (file_exists(addr_path.string())) {
                    nic.mac_address = read_file(addr_path.string());
                    nic.mac_address.erase(std::remove(nic.mac_address.begin(), nic.mac_address.end(), '\n'), nic.mac_address.end());
                }

                map.nics.push_back(nic);
            }
        } catch (const std::exception&) {
            // Best-effort: return whatever was collected before the failure.
        }
#else
        // NIC enumeration reads Linux sysfs; elsewhere nics stays empty.
#endif

        return map;
    }

    std::string TopologyDetector::probe_nic_type(const std::string& iface) {
        if (is_rdma_capable(iface)) {
            return "InfiniBand";
        }
        return "Ethernet";
    }

    uint64_t TopologyDetector::estimate_bandwidth(const std::string& iface) {
        const auto speed_path = "/sys/class/net/" + iface + "/speed";
        const auto speed = parse_sysfs_int(read_file(speed_path));
        if (!speed.has_value()) {
            return 0;
        }
        // Negative speed means unknown, not a huge uint64_t bandwidth.
        if (*speed < 0) {
            return 0;
        }
        // sysfs reports Mbps; NicInfo::bandwidth_gbps is in Gbps.
        return static_cast<uint64_t>(*speed) / 1000;
    }

    bool TopologyDetector::is_rdma_capable(const std::string& iface) {
        const auto rdma_path = "/sys/class/net/" + iface + "/device/infiniband";
        return file_exists(rdma_path);
    }

    std::vector<NicInfo> TopologyDetector::enumerate_nics() {
        return detect().nics;
    }

    NcclTopologyContext::NcclTopologyContext(const TopologyMap& local_topology)
        : local_topology_(local_topology) {
        num_nodes_ = 1;
        intra_node_count_ = 1;
        inter_node_count_ = 1;
    }

    std::vector<CommunicatorConfig> NcclTopologyContext::compute_communicator_configs(const std::vector<TopologyMap>& all_nodes) {
        std::vector<CommunicatorConfig> configs;

        std::map<std::string, int> node_group;
        for (size_t i = 0; i < all_nodes.size(); ++i) {
            node_group[all_nodes[i].hostname] = static_cast<int>(i);
        }

        for (size_t i = 0; i < all_nodes.size(); ++i) {
            CommunicatorConfig cfg;
            cfg.color = node_group[all_nodes[i].hostname];
            cfg.key = static_cast<int>(i);
            cfg.preferred_nic_type = local_topology_.select_best_nic().type;
            cfg.require_rdma = local_topology_.has_rdma();
            configs.push_back(cfg);
        }

        num_nodes_ = static_cast<int>(node_group.size());

        // Count ranks sharing this hostname (local) vs elsewhere (cross).
        int local = 0;
        int cross = 0;
        for (const auto& node : all_nodes) {
            if (node.hostname == local_topology_.hostname) {
                ++local;
            } else {
                ++cross;
            }
        }
        intra_node_count_ = local;
        inter_node_count_ = cross;

        return configs;
    }

    AlgorithmConfig CollectiveSelector::select_for_allreduce(uint64_t message_size_bytes, bool has_rdma, const std::string& network_type) {
        AlgorithmConfig config;

        constexpr uint64_t TREE_THRESHOLD = 32 * 1024 * 1024;
        constexpr uint64_t COLLNET_THRESHOLD = 64 * 1024 * 1024;

        if (has_rdma && network_type == "InfiniBand") {
            if (message_size_bytes >= COLLNET_THRESHOLD) {
                config.algorithm = CollectiveAlgorithm::CollNet;
            } else if (message_size_bytes >= TREE_THRESHOLD) {
                config.algorithm = CollectiveAlgorithm::Tree;
            } else {
                config.algorithm = CollectiveAlgorithm::Ring;
            }
        } else if (message_size_bytes >= TREE_THRESHOLD) {
            config.algorithm = CollectiveAlgorithm::Tree;
        } else {
            config.algorithm = CollectiveAlgorithm::Ring;
        }

        return config;
    }

    AlgorithmConfig CollectiveSelector::select_for_broadcast(uint64_t message_size_bytes, int num_receivers) {
        AlgorithmConfig config;

        constexpr uint64_t TREE_THRESHOLD = 32 * 1024 * 1024;

        if (num_receivers > 8 && message_size_bytes > TREE_THRESHOLD) {
            config.algorithm = CollectiveAlgorithm::Tree;
        } else {
            config.algorithm = CollectiveAlgorithm::Ring;
        }

        return config;
    }

    AlgorithmConfig CollectiveSelector::select_for_allgather(uint64_t message_size_bytes, int num_workers) {
        AlgorithmConfig config;

        // Same heuristic as other collectives: Ring for small messages, Tree for large ones.
        constexpr uint64_t TREE_THRESHOLD = 32 * 1024 * 1024;

        if (num_workers > 8 && message_size_bytes > TREE_THRESHOLD) {
            config.algorithm = CollectiveAlgorithm::Tree;
        } else {
            config.algorithm = CollectiveAlgorithm::Ring;
        }

        return config;
    }

    namespace {

        std::string algorithm_to_string(CollectiveAlgorithm algo) {
            switch (algo) {
                case CollectiveAlgorithm::Ring:
                    return "Ring";
                case CollectiveAlgorithm::Tree:
                    return "Tree";
                case CollectiveAlgorithm::CollNet:
                    return "CollNet";
                case CollectiveAlgorithm::Pipeline:
                    return "Pipeline";
                default:
                    return "Ring";
            }
        }

    }  // namespace

    void CollectiveSelector::set_nccl_env(const AlgorithmConfig& config) {
        // NCCL reads the algorithm from NCCL_ALGO.
        set_env("NCCL_ALGO", algorithm_to_string(config.algorithm));

        // Append the caller's tuning fragment in comma-separated form.
        if (!config.nccl_tuning_env.empty()) {
            const std::string combined = algorithm_to_string(config.algorithm) + "," + config.nccl_tuning_env;
            set_env("NCCL_ALGO", combined);
        }
    }

    AlgorithmConfig CollectiveSelector::from_env() {
        AlgorithmConfig config;

        // NCCL_ALGO is a comma-separated list; take the first known algorithm name.
        const char* nccl_algo = std::getenv("NCCL_ALGO");
        if (nccl_algo != nullptr && *nccl_algo != '\0') {
            const std::string list = nccl_algo;
            size_t begin = 0;
            while (begin <= list.size()) {
                const size_t comma = list.find(',', begin);
                const size_t end = comma == std::string::npos ? list.size() : comma;

                // Surrounding blanks are ordinary in a hand-written value such as "Tree, LL128".
                size_t first = begin;
                size_t last = end;
                while (first < last && (list[first] == ' ' || list[first] == '\t')) {
                    ++first;
                }
                while (last > first && (list[last - 1] == ' ' || list[last - 1] == '\t')) {
                    --last;
                }

                const std::string entry = list.substr(first, last - first);
                // Remaining entries after the algorithm form the tuning fragment.
                const std::string remainder = comma == std::string::npos ? std::string() : list.substr(comma + 1);

                if (entry == "Ring") {
                    config.algorithm = CollectiveAlgorithm::Ring;
                } else if (entry == "Tree") {
                    config.algorithm = CollectiveAlgorithm::Tree;
                } else if (entry == "CollNet") {
                    config.algorithm = CollectiveAlgorithm::CollNet;
                } else if (entry == "Pipeline") {
                    config.algorithm = CollectiveAlgorithm::Pipeline;
                } else {
                    // Unknown name; keep looking.
                    if (comma == std::string::npos) {
                        break;
                    }
                    begin = comma + 1;
                    continue;
                }

                config.nccl_tuning_env = remainder;
                break;
            }
        }

        return config;
    }

    CollectiveProfiler::BenchmarkResult CollectiveProfiler::profile_allreduce(const void* send_buf, void* recv_buf, size_t count, cudaStream_t stream) {
        // Guard destroys both events on any exit path.
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        struct EventGuard {
            cudaEvent_t& start;
            cudaEvent_t& stop;
            ~EventGuard() noexcept {
                if (start != nullptr) {
                    (void)cudaEventDestroy(start);
                }
                if (stop != nullptr) {
                    (void)cudaEventDestroy(stop);
                }
            }
        } guard {start, stop};

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start, stream));

        // This API has no communicator handle, so no collective can actually be run.
        // Never invoke NCCL with NCCL_COMM_NULL or report an empty timing as a benchmark.
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        throw std::runtime_error("CollectiveProfiler::profile_allreduce: no NCCL communicator is available");
    }

    void CollectiveProfiler::generate_report(const std::vector<BenchmarkResult>& results) {
        std::printf("=== NCCL Collective Benchmark Report ===\n");
        for (const auto& r : results) {
            std::printf("Algorithm: %s, BW: %.2f GB/s, Latency: %.2f us\n", algorithm_to_string(r.algorithm).c_str(), r.bandwidth_gbps, r.latency_us);
        }
    }

    void validate_topology(const TopologyMap& local, const std::vector<TopologyMap>& all_nodes) {
        if (local.hostname.empty()) {
            throw std::runtime_error("Local topology has an empty hostname");
        }
        if (all_nodes.empty()) {
            throw std::runtime_error("Empty topology list");
        }

        std::set<std::string> hostnames;
        bool local_found = false;
        for (const auto& node : all_nodes) {
            if (node.hostname.empty()) {
                throw std::runtime_error("Node with empty hostname in topology");
            }
            if (node.hostname == local.hostname) {
                local_found = true;
            }
            hostnames.insert(node.hostname);
        }

        if (hostnames.size() != all_nodes.size()) {
            throw std::runtime_error("Duplicate hostnames in topology");
        }
        if (!local_found) {
            throw std::runtime_error("Local topology hostname is not present in all_nodes");
        }
    }

}  // namespace cuda::topology
