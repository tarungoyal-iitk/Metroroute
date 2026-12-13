#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#pragma pack(push, 1)
struct FileHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t num_geom_points;
    uint32_t string_pool_bytes;
};

struct Node {
    double lat;
    double lon;
};

struct Edge {
    uint32_t target;
    float distance_m;
    float travel_time_s;
    uint32_t geom_offset;
    uint16_t geom_count;
    uint16_t road_type;
    uint32_t name_offset;
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) == 24, "FileHeader must be 24 bytes");
static_assert(sizeof(Node) == 16, "Node must be 16 bytes");
static_assert(sizeof(Edge) == 24, "Edge must be 24 bytes");

class Graph {
private:
    const uint8_t* mapped_data = nullptr;
    size_t mapped_size = 0;
    double mmap_load_us = 0.0;

    void close_mapping() noexcept {
        if (mapped_data != nullptr && mapped_size > 0) {
            ::munmap(const_cast<uint8_t*>(mapped_data), mapped_size);
        }
        mapped_data = nullptr;
        mapped_size = 0;
        nodes = {};
        offsets = {};
        edges = {};
        geom_points = {};
        string_pool = {};
    }

public:
    std::span<const Node> nodes;
    std::span<const uint32_t> offsets;
    std::span<const Edge> edges;
    std::vector<uint32_t> edge_sources;
    std::vector<uint32_t> rev_offsets;
    std::vector<uint32_t> rev_edges;
    std::span<const Node> geom_points;
    std::span<const char> string_pool;

    Graph() = default;
    ~Graph() {
        close_mapping();
    }

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    Graph(Graph&& other) noexcept
        : mapped_data(other.mapped_data),
          mapped_size(other.mapped_size),
          mmap_load_us(other.mmap_load_us),
          nodes(other.nodes),
          offsets(other.offsets),
          edges(other.edges),
          edge_sources(std::move(other.edge_sources)),
          rev_offsets(std::move(other.rev_offsets)),
          rev_edges(std::move(other.rev_edges)),
          geom_points(other.geom_points),
          string_pool(other.string_pool) {
        other.mapped_data = nullptr;
        other.mapped_size = 0;
        other.nodes = {};
        other.offsets = {};
        other.edges = {};
        other.geom_points = {};
        other.string_pool = {};
    }

    Graph& operator=(Graph&& other) noexcept {
        if (this != &other) {
            close_mapping();
            mapped_data = other.mapped_data;
            mapped_size = other.mapped_size;
            mmap_load_us = other.mmap_load_us;
            nodes = other.nodes;
            offsets = other.offsets;
            edges = other.edges;
            edge_sources = std::move(other.edge_sources);
            rev_offsets = std::move(other.rev_offsets);
            rev_edges = std::move(other.rev_edges);
            geom_points = other.geom_points;
            string_pool = other.string_pool;

            other.mapped_data = nullptr;
            other.mapped_size = 0;
            other.nodes = {};
            other.offsets = {};
            other.edges = {};
            other.geom_points = {};
            other.string_pool = {};
        }
        return *this;
    }

    void build_reverse_index() {
        const size_t num_nodes = nodes.size();
        const size_t num_edges = edges.size();

        edge_sources.resize(num_edges);
        rev_offsets.assign(num_nodes + 1, 0);
        rev_edges.resize(num_edges);

        for (uint32_t u = 0; u < static_cast<uint32_t>(num_nodes); ++u) {
            for (uint32_t e = offsets[u]; e < offsets[u + 1]; ++e) {
                edge_sources[e] = u;
                ++rev_offsets[edges[e].target + 1];
            }
        }

        for (size_t v = 0; v < num_nodes; ++v) {
            rev_offsets[v + 1] += rev_offsets[v];
        }

        std::vector<uint32_t> cursor(
            rev_offsets.begin(),
            rev_offsets.begin() + static_cast<std::ptrdiff_t>(num_nodes)
        );
        for (uint32_t e = 0; e < static_cast<uint32_t>(num_edges); ++e) {
            const uint32_t target = edges[e].target;
            rev_edges[cursor[target]++] = e;
        }
    }

    void load_from_binary(const std::string& filepath) {
        close_mapping();
        auto t0 = std::chrono::high_resolution_clock::now();

        const int fd = ::open(filepath.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open graph binary: " + filepath);
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FileHeader))) {
            ::close(fd);
            throw std::runtime_error("Invalid or empty graph binary: " + filepath);
        }

        const size_t file_bytes = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);

        if (ptr == MAP_FAILED) {
            throw std::runtime_error("mmap() failed for graph binary: " + filepath);
        }

        mapped_data = static_cast<const uint8_t*>(ptr);
        mapped_size = file_bytes;
        ::madvise(const_cast<uint8_t*>(mapped_data), mapped_size, MADV_WILLNEED);

        const auto* header = reinterpret_cast<const FileHeader*>(mapped_data);
        if (std::strncmp(header->magic, "MTRT", 4) != 0 || header->version != 2) {
            close_mapping();
            throw std::runtime_error("Invalid or unsupported MTRT binary header in: " + filepath);
        }

        const size_t n_nodes = header->num_nodes;
        const size_t n_edges = header->num_edges;
        const size_t n_geom = header->num_geom_points;
        const size_t str_bytes = header->string_pool_bytes;

        const size_t nodes_offset = sizeof(FileHeader);
        const size_t offsets_offset = nodes_offset + n_nodes * sizeof(Node);
        const size_t edges_offset = offsets_offset + (n_nodes + 1) * sizeof(uint32_t);
        const size_t geom_offset = edges_offset + n_edges * sizeof(Edge);
        const size_t str_offset = geom_offset + n_geom * sizeof(Node);
        const size_t expected_size = str_offset + str_bytes;

        if (mapped_size < expected_size) {
            close_mapping();
            throw std::runtime_error("Truncated MTRT v2 binary data in: " + filepath);
        }

        nodes = std::span<const Node>(
            reinterpret_cast<const Node*>(mapped_data + nodes_offset),
            n_nodes
        );
        offsets = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(mapped_data + offsets_offset),
            n_nodes + 1
        );
        edges = std::span<const Edge>(
            reinterpret_cast<const Edge*>(mapped_data + edges_offset),
            n_edges
        );
        geom_points = std::span<const Node>(
            reinterpret_cast<const Node*>(mapped_data + geom_offset),
            n_geom
        );
        string_pool = std::span<const char>(
            reinterpret_cast<const char*>(mapped_data + str_offset),
            str_bytes
        );

        auto t1 = std::chrono::high_resolution_clock::now();
        mmap_load_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        build_reverse_index();
    }

    double get_mmap_load_us() const noexcept {
        return mmap_load_us;
    }

    size_t get_mapped_bytes() const noexcept {
        return mapped_size;
    }

    std::string_view street_name(uint32_t name_offset) const {
        if (name_offset >= string_pool.size()) {
            return "Unnamed Road";
        }
        const char* start = string_pool.data() + name_offset;
        const char* end = string_pool.data() + string_pool.size();
        const char* nul = std::find(start, end, '\0');
        return std::string_view(start, static_cast<size_t>(nul - start));
    }
};