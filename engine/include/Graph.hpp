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
    std::vector<Node> geom_points;
    std::vector<char> string_pool;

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
    }

    std::string_view street_name(uint32_t name_offset) const {
        if (name_offset >= string_pool.size()) {
            return "Unnamed Road";
        }
        return std::string_view(&string_pool[name_offset]);
    }
};