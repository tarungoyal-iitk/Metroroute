#include "Graph.hpp"
#include "KDTree.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

int main() {
    Graph jaipur;
    jaipur.load_from_binary("../data/graph.bin");

    KDTree kdtree;
    auto t0 = std::chrono::high_resolution_clock::now();
    kdtree.build(jaipur.nodes);
    auto t1 = std::chrono::high_resolution_clock::now();

    double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Built 2D KD-Tree for " << jaipur.nodes.size()
              << " intersections in " << build_ms << " ms\n\n";

    struct Landmark {
        std::string name;
        double lat;
        double lon;
    };

    std::vector<Landmark> landmarks = {
        {"Jaipur Junction Railway Station", 26.9196, 75.7880},
        {"Hawa Mahal",                      26.9239, 75.8267},
        {"Albert Hall Museum",              26.9116, 75.8194}
    };

    for (const auto& lm : landmarks) {
        auto q0 = std::chrono::high_resolution_clock::now();
        auto [node_id, snap_m] = kdtree.find_nearest(lm.lat, lm.lon);
        auto q1 = std::chrono::high_resolution_clock::now();

        double query_us = std::chrono::duration<double, std::micro>(q1 - q0).count();

        std::cout << lm.name << " (" << lm.lat << ", " << lm.lon << ")\n"
                  << "  -> Snapped to Node ID: " << node_id
                  << " (" << jaipur.nodes[node_id].lat << ", " << jaipur.nodes[node_id].lon << ")\n"
                  << "  -> Snap Error: " << snap_m << " m | Query Time: " << query_us << " us\n\n";
    }

    return 0;
}