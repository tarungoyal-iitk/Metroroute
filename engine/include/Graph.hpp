#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#pragma pack(push, 1)
struct FileHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_nodes;
    uint32_t num_edges;
};

struct Node {
    double lat;
    double lon;
};

struct Edge {
    uint32_t target;
    float distance_m;
    float travel_time_s;
    uint32_t flags;
};
#pragma pack(pop)

class Graph {
public:
    std::vector<Node> nodes;
    std::vector<uint32_t> offsets;
    std::vector<Edge> edges;

    void load_from_binary(const std::string& filepath) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open binary map file: " + filepath);
        }

        FileHeader header{};
        file.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));

        if (std::strncmp(header.magic, "MTRT", 4) != 0) {
            throw std::runtime_error("Invalid file format: missing MTRT header.");
        }

        nodes.resize(header.num_nodes);
        offsets.resize(header.num_nodes + 1);
        edges.resize(header.num_edges);

        file.read(reinterpret_cast<char*>(nodes.data()), nodes.size() * sizeof(Node));
        file.read(reinterpret_cast<char*>(offsets.data()), offsets.size() * sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(edges.data()), edges.size() * sizeof(Edge));

        if (!file) {
            throw std::runtime_error("Corrupted or truncated binary map file.");
        }
    }
};