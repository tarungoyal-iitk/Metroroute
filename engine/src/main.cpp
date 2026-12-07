#include "Graph.hpp"
#include "KDTree.hpp"
#include "Router.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

void run_route_test(
    const Graph& graph,
    const KDTree& kdtree,
    const Router& router,
    const std::string& origin_name,
    double origin_lat,
    double origin_lon,
    const std::string& dest_name,
    double dest_lat,
    double dest_lon,
    RoutingMode mode
) {
    auto [start_id, start_snap_m] = kdtree.find_nearest(origin_lat, origin_lon);
    auto [end_id, end_snap_m] = kdtree.find_nearest(dest_lat, dest_lon);

    auto t0 = std::chrono::high_resolution_clock::now();
    RouteResult res = router.find_shortest_path(start_id, end_id, mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    double query_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::string mode_label = (mode == RoutingMode::FASTEST_TIME)
        ? "Fastest Time"
        : "Shortest Distance";

    std::cout << "=== " << origin_name << " -> " << dest_name
              << " [" << mode_label << "] ===\n";

    if (!res.found) {
        std::cout << "No route found between nodes " << start_id << " and " << end_id << "\n\n";
        return;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Snap Error     : origin " << start_snap_m << " m | dest " << end_snap_m << " m\n"
              << "  Total Distance : " << (res.total_distance_m / 1000.0) << " km\n"
              << "  Est. Drive Time: " << (res.total_time_s / 60.0) << " min\n"
              << "  Path Nodes     : " << res.path.size() << " intersections\n"
              << "  Nodes Explored : " << res.nodes_explored << " / " << graph.nodes.size() << "\n"
              << "  Dijkstra Time  : " << query_us << " us (" << (query_us / 1000.0) << " ms)\n\n";
}

int main() {
    Graph jaipur;
    jaipur.load_from_binary("../data/graph.bin");

    KDTree kdtree;
    kdtree.build(jaipur.nodes);

    Router router(jaipur);

    run_route_test(
        jaipur, kdtree, router,
        "Jaipur Junction", 26.9196, 75.7880,
        "Hawa Mahal", 26.9239, 75.8267,
        RoutingMode::FASTEST_TIME
    );

    run_route_test(
        jaipur, kdtree, router,
        "Jaipur Junction", 26.9196, 75.7880,
        "Hawa Mahal", 26.9239, 75.8267,
        RoutingMode::SHORTEST_DISTANCE
    );

    return 0;
}