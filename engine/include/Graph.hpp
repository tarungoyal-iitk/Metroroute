#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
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
public:
    std::vector<Node> nodes;
    std::vector<uint32_t> offsets;
    std::vector<Edge> edges;
    std::vector<uint32_t> edge_sources;
    std::vector<uint32_t> rev_offsets;
    std::vector<uint32_t> rev_edges;
    std::vector<Node> geom_points;
    std::vector<char> string_pool;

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
        std::ifstream in(filepath, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Failed to open graph binary: " + filepath);
        }

        FileHeader header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
        if (!in || std::strncmp(header.magic, "MTRT", 4) != 0 || header.version != 2) {
            throw std::runtime_error("Invalid or unsupported MTRT binary header in: " + filepath);
        }

        nodes.resize(header.num_nodes);
        offsets.resize(static_cast<size_t>(header.num_nodes) + 1);
        edges.resize(header.num_edges);
        geom_points.resize(header.num_geom_points);
        string_pool.resize(static_cast<size_t>(header.string_pool_bytes) + 1, '\0');

        in.read(reinterpret_cast<char*>(nodes.data()), nodes.size() * sizeof(Node));
        in.read(reinterpret_cast<char*>(offsets.data()), offsets.size() * sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(edges.data()), edges.size() * sizeof(Edge));
        in.read(reinterpret_cast<char*>(geom_points.data()), geom_points.size() * sizeof(Node));

        if (header.string_pool_bytes > 0) {
            in.read(string_pool.data(), header.string_pool_bytes);
        }

        if (!in) {
            throw std::runtime_error("Truncated MTRT v2 binary data in: " + filepath);
        }

        build_reverse_index();
    }

    std::string_view street_name(uint32_t name_offset) const {
        if (name_offset >= string_pool.size()) {
            return "Unnamed Road";
        }
        return std::string_view(&string_pool[name_offset]);
    }
};