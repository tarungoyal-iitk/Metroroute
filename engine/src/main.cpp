#include "Directions.hpp"
#include "Graph.hpp"
#include "KDTree.hpp"
#include "Router.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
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
    RouteResult dij = router.find_shortest_path(start_id, end_id, mode, true);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto t2 = std::chrono::high_resolution_clock::now();
    RouteResult astar = router.find_shortest_path_astar(start_id, end_id, mode, true);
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
              << (astar.total_time_s / 60.0) << " min (incl. "
              << astar.total_turn_penalty_s << "s turn delay, Optimality: "
              << (exact_match ? "EXACT MATCH" : "MISMATCH") << ")\n"
              << "  Dijkstra Explored : " << dij.nodes_explored << " edges in " << dij_us << " us\n"
              << "  A* Explored       : " << astar.nodes_explored << " edges in " << astar_us << " us\n"
              << "  Node Reduction    : " << node_reduction << "% fewer states ("
              << (dij_us / astar_us) << "x faster)\n\n";
}

void run_benchmarks(const Graph& jaipur, const KDTree& kdtree, const Router& router) {
    std::vector<LandmarkPair> routes = {
        {"Jaipur Junction", 26.9196, 75.7880, "Hawa Mahal", 26.9239, 75.8267},
        {"Birla Mandir", 26.8922, 75.8154, "Amer Fort", 26.9855, 75.8513},
        {"Jaipur Airport (JAI)", 26.8289, 75.8056, "Nahargarh Fort", 26.9373, 75.8155}
    };

    std::cout << "--- JAIPUR EDGE-BASED LANDMARK BENCHMARK (WITH TURN PENALTIES) ---\n\n";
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
        RouteResult dij = router.find_shortest_path(u, v, RoutingMode::FASTEST_TIME, true);
        auto t1 = std::chrono::high_resolution_clock::now();

        if (!dij.found) {
            continue;
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        RouteResult astar = router.find_shortest_path_astar(u, v, RoutingMode::FASTEST_TIME, true);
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
              << "  Avg Dijkstra States : " << (total_dij_nodes / 100) << " (" << (total_dij_us / 100.0) << " us)\n"
              << "  Avg A* States       : " << (total_astar_nodes / 100) << " (" << (total_astar_us / 100.0) << " us)\n"
              << "  Avg State Reduction : " << avg_reduction << "% fewer edge transitions explored\n";
}

std::vector<Node> build_polyline(
    const Graph& graph,
    uint32_t start_id,
    uint32_t end_id,
    const RouteResult& res
) {
    std::vector<Node> polyline;
    if (!res.found) {
        return polyline;
    }
    if (res.path_edges.empty()) {
        polyline.push_back(graph.nodes[start_id]);
        polyline.push_back(graph.nodes[end_id]);
        return polyline;
    }

    for (size_t e_idx = 0; e_idx < res.path_edges.size(); ++e_idx) {
        const Edge& edge = graph.edges[res.path_edges[e_idx]];
        if (edge.geom_count > 0 &&
            static_cast<size_t>(edge.geom_offset) + edge.geom_count <= graph.geom_points.size()) {
            for (uint16_t k = 0; k < edge.geom_count; ++k) {
                const Node& pt = graph.geom_points[edge.geom_offset + k];
                if (!polyline.empty() &&
                    std::abs(polyline.back().lat - pt.lat) < 1e-7 &&
                    std::abs(polyline.back().lon - pt.lon) < 1e-7) {
                    continue;
                }
                polyline.push_back(pt);
            }
        } else {
            uint32_t u = res.path[e_idx];
            if (polyline.empty()) {
                polyline.push_back(graph.nodes[u]);
            }
            polyline.push_back(graph.nodes[edge.target]);
        }
    }
    return polyline;
}

void print_geojson_route(
    const Graph& graph,
    const KDTree& kdtree,
    const Router& router,
    double start_lat,
    double start_lon,
    double end_lat,
    double end_lon,
    const std::string& algo,
    const std::string& mode_str,
    bool use_turn_penalties
) {
    RoutingMode mode = (mode_str == "distance")
        ? RoutingMode::SHORTEST_DISTANCE
        : RoutingMode::FASTEST_TIME;
    const bool use_astar = (algo != "dijkstra");

    auto [start_id, start_snap_m] = kdtree.find_nearest(start_lat, start_lon);
    auto [end_id, end_snap_m] = kdtree.find_nearest(end_lat, end_lon);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<RouteResult> routes = router.find_alternative_routes(
        start_id, end_id, mode, use_turn_penalties, use_astar, 3
    );
    auto t1 = std::chrono::high_resolution_clock::now();

    double latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const bool found = !routes.empty() && routes[0].found;

    std::vector<std::vector<Node>> polylines(routes.size());
    std::vector<std::vector<DirectionStep>> all_steps(routes.size());
    uint32_t total_states_explored = 0;

    for (size_t r = 0; r < routes.size(); ++r) {
        polylines[r] = build_polyline(graph, start_id, end_id, routes[r]);
        all_steps[r] = build_directions(graph, routes[r].path, routes[r].path_edges);
        total_states_explored += routes[r].nodes_explored;
    }

    std::cout << std::fixed << std::setprecision(7);
    std::cout << "{\"type\":\"FeatureCollection\",\"properties\":{"
              << "\"found\":" << (found ? "true" : "false") << ","
              << "\"algorithm\":\"" << algo << "\","
              << "\"mode\":\"" << mode_str << "\","
              << "\"turn_penalties\":" << (use_turn_penalties ? "true" : "false") << ","
              << "\"distance_m\":" << (found ? routes[0].total_distance_m : 0.0) << ","
              << "\"time_s\":" << (found ? routes[0].total_time_s : 0.0) << ","
              << "\"turn_penalty_s\":" << (found ? routes[0].total_turn_penalty_s : 0.0) << ","
              << "\"nodes_explored\":" << total_states_explored << ","
              << "\"total_nodes\":" << graph.edges.size() << ","
              << "\"latency_us\":" << latency_us << ","
              << "\"start_snap_m\":" << start_snap_m << ","
              << "\"end_snap_m\":" << end_snap_m << ","
              << "\"routes\":[";

    for (size_t r = 0; r < routes.size(); ++r) {
        const std::string label = (r == 0)
            ? (mode == RoutingMode::FASTEST_TIME ? "Fastest" : "Shortest")
            : ("Alternative " + std::to_string(r));

        std::cout << "{\"index\":" << r << ","
                  << "\"label\":\"" << label << "\","
                  << "\"distance_m\":" << std::setprecision(2) << routes[r].total_distance_m << ","
                  << "\"time_s\":" << routes[r].total_time_s << ","
                  << "\"turn_penalty_s\":" << routes[r].total_turn_penalty_s << ","
                  << "\"nodes_explored\":" << routes[r].nodes_explored << ","
                  << "\"directions\":[";

        for (size_t i = 0; i < all_steps[r].size(); ++i) {
            std::cout << "{\"maneuver\":\"" << json_escape(all_steps[r][i].maneuver) << "\","
                      << "\"icon\":\"" << json_escape(all_steps[r][i].icon) << "\","
                      << "\"street\":\"" << json_escape(all_steps[r][i].street) << "\","
                      << "\"distance_m\":" << std::setprecision(1) << all_steps[r][i].distance_m << ","
                      << "\"time_s\":" << all_steps[r][i].time_s << "}";
            if (i + 1 < all_steps[r].size()) {
                std::cout << ",";
            }
        }
        std::cout << std::setprecision(7) << "]}";
        if (r + 1 < routes.size()) {
            std::cout << ",";
        }
    }

    std::cout << "]},\"features\":[";

    if (found) {
        for (size_t r = 0; r < routes.size(); ++r) {
            if (polylines[r].empty()) {
                continue;
            }
            std::cout << "{\"type\":\"Feature\",\"properties\":{\"role\":\"route\",\"route_index\":" << r
                      << "},\"geometry\":{\"type\":\"LineString\",\"coordinates\":[";
            for (size_t i = 0; i < polylines[r].size(); ++i) {
                std::cout << "[" << polylines[r][i].lon << "," << polylines[r][i].lat << "]";
                if (i + 1 < polylines[r].size()) {
                    std::cout << ",";
                }
            }
            std::cout << "]}},";
        }

        std::cout << "{\"type\":\"Feature\",\"properties\":{\"role\":\"origin\"},\"geometry\":{\"type\":\"Point\",\"coordinates\":["
                  << graph.nodes[start_id].lon << "," << graph.nodes[start_id].lat << "]}},"
                  << "{\"type\":\"Feature\",\"properties\":{\"role\":\"destination\"},\"geometry\":{\"type\":\"Point\",\"coordinates\":["
                  << graph.nodes[end_id].lon << "," << graph.nodes[end_id].lat << "]}},"
                  << "{\"type\":\"Feature\",\"properties\":{\"role\":\"explored\"},\"geometry\":{\"type\":\"MultiPoint\",\"coordinates\":[";
        for (size_t i = 0; i < routes[0].explored_nodes.size(); ++i) {
            const Node& node = graph.nodes[routes[0].explored_nodes[i]];
            std::cout << "[" << node.lon << "," << node.lat << "]";
            if (i + 1 < routes[0].explored_nodes.size()) {
                std::cout << ",";
            }
        }
        std::cout << "]}}";
    }

    std::cout << "]}" << std::endl;
}

int main(int argc, char* argv[]) {
    Graph jaipur;
    jaipur.load_from_binary("../data/graph.bin");

    KDTree kdtree;
    kdtree.build(jaipur.nodes);

    Router router(jaipur);

    if (argc == 2 && std::string(argv[1]) == "--serve") {
        double start_lat = 0.0;
        double start_lon = 0.0;
        double end_lat = 0.0;
        double end_lon = 0.0;
        std::string algo;
        std::string mode;
        int turns_flag = 1;

        while (std::cin >> start_lat >> start_lon >> end_lat >> end_lon >> algo >> mode >> turns_flag) {
            print_geojson_route(
                jaipur, kdtree, router,
                start_lat, start_lon, end_lat, end_lon,
                algo, mode, turns_flag != 0
            );
        }
        return 0;
    }

    if (argc == 7 || argc == 8) {
        double start_lat = std::stod(argv[1]);
        double start_lon = std::stod(argv[2]);
        double end_lat = std::stod(argv[3]);
        double end_lon = std::stod(argv[4]);
        std::string algo = argv[5];
        std::string mode = argv[6];
        bool use_turns = (argc == 8) ? (std::stoi(argv[7]) != 0) : true;

        print_geojson_route(
            jaipur, kdtree, router,
            start_lat, start_lon, end_lat, end_lon,
            algo, mode, use_turns
        );
        return 0;
    }

    run_benchmarks(jaipur, kdtree, router);
    return 0;
}