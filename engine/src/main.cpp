#include "Graph.hpp"
#include "KDTree.hpp"
#include "Router.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct LandmarkPair {
    std::string origin_name;
    double origin_lat;
    double origin_lon;
    std::string dest_name;
    double dest_lat;
    double dest_lon;
};

void benchmark_landmark(
    const KDTree& kdtree,
    const Router& router,
    const LandmarkPair& pair,
    RoutingMode mode
) {
    auto [start_id, start_err] = kdtree.find_nearest(pair.origin_lat, pair.origin_lon);
    auto [end_id, end_err] = kdtree.find_nearest(pair.dest_lat, pair.dest_lon);

    auto t0 = std::chrono::high_resolution_clock::now();
    RouteResult dij = router.find_shortest_path(start_id, end_id, mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto t2 = std::chrono::high_resolution_clock::now();
    RouteResult astar = router.find_shortest_path_astar(start_id, end_id, mode);
    auto t3 = std::chrono::high_resolution_clock::now();

    double dij_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    double astar_us = std::chrono::duration<double, std::micro>(t3 - t2).count();

    std::cout << "=== " << pair.origin_name << " -> " << pair.dest_name << " ===\n";
    if (!dij.found || !astar.found) {
        std::cout << "  Route not found.\n\n";
        return;
    }

    double node_reduction = 100.0 * (1.0 - static_cast<double>(astar.nodes_explored) /
                                           static_cast<double>(dij.nodes_explored));
    bool exact_match = std::abs(dij.total_time_s - astar.total_time_s) < 1e-3 &&
                       std::abs(dij.total_distance_m - astar.total_distance_m) < 1e-2;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Distance / Time   : " << (astar.total_distance_m / 1000.0) << " km | "
              << (astar.total_time_s / 60.0) << " min (Optimality: "
              << (exact_match ? "EXACT MATCH" : "MISMATCH") << ")\n"
              << "  Dijkstra Explored : " << dij.nodes_explored << " nodes in " << dij_us << " us\n"
              << "  A* Explored       : " << astar.nodes_explored << " nodes in " << astar_us << " us\n"
              << "  Node Reduction    : " << node_reduction << "% fewer nodes ("
              << (dij_us / astar_us) << "x faster)\n\n";
}

int main() {
    Graph jaipur;
    jaipur.load_from_binary("../data/graph.bin");

    KDTree kdtree;
    kdtree.build(jaipur.nodes);

    Router router(jaipur);

    std::vector<LandmarkPair> routes = {
        {"Jaipur Junction", 26.9196, 75.7880, "Hawa Mahal", 26.9239, 75.8267},
        {"Birla Mandir", 26.8922, 75.8154, "Amer Fort", 26.9855, 75.8513},
        {"Jaipur Airport (JAI)", 26.8289, 75.8056, "Nahargarh Fort", 26.9373, 75.8155}
    };

    std::cout << "--- JAIPUR LANDMARK BENCHMARK (FASTEST TIME) ---\n\n";
    for (const auto& pair : routes) {
        benchmark_landmark(kdtree, router, pair, RoutingMode::FASTEST_TIME);
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(jaipur.nodes.size() - 1));

    uint64_t total_dij_nodes = 0;
    uint64_t total_astar_nodes = 0;
    double total_dij_us = 0.0;
    double total_astar_us = 0.0;
    int valid_queries = 0;

    while (valid_queries < 100) {
        uint32_t u = dist(rng);
        uint32_t v = dist(rng);
        if (u == v) {
            continue;
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        RouteResult dij = router.find_shortest_path(u, v, RoutingMode::FASTEST_TIME);
        auto t1 = std::chrono::high_resolution_clock::now();

        if (!dij.found) {
            continue;
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        RouteResult astar = router.find_shortest_path_astar(u, v, RoutingMode::FASTEST_TIME);
        auto t3 = std::chrono::high_resolution_clock::now();

        total_dij_nodes += dij.nodes_explored;
        total_astar_nodes += astar.nodes_explored;
        total_dij_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        total_astar_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
        ++valid_queries;
    }

    double avg_reduction = 100.0 * (1.0 - static_cast<double>(total_astar_nodes) /
                                          static_cast<double>(total_dij_nodes));

    std::cout << "--- 100 RANDOM JAIPUR QUERIES SUMMARY ---\n"
              << "  Avg Dijkstra Nodes : " << (total_dij_nodes / 100) << " (" << (total_dij_us / 100.0) << " us)\n"
              << "  Avg A* Nodes       : " << (total_astar_nodes / 100) << " (" << (total_astar_us / 100.0) << " us)\n"
              << "  Avg Node Reduction : " << avg_reduction << "% fewer intersections explored\n";

    return 0;
}