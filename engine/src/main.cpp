#include "Directions.hpp"
#include "Graph.hpp"
#include "KDTree.hpp"
#include "ContractionHierarchy.hpp"
#include "TrafficManager.hpp"
#include "Router.hpp"
#include "HttpServer.hpp"
#include "Isochrone.hpp"
#include <sstream>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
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
    (void)start_err;
    (void)end_err;

    auto run_timed = [&](auto fn) {
        auto t0 = std::chrono::high_resolution_clock::now();
        RouteResult r = fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return std::make_pair(std::move(r), us);
    };

    auto [dij, dij_us] = run_timed([&] { return router.find_shortest_path(start_id, end_id, mode, true); });
    auto [bdij, bdij_us] = run_timed([&] { return router.find_shortest_path_bidir_dijkstra(start_id, end_id, mode, true); });
    auto [astar, astar_us] = run_timed([&] { return router.find_shortest_path_astar(start_id, end_id, mode, true); });
    auto [bastar, bastar_us] = run_timed([&] { return router.find_shortest_path_bidir_astar(start_id, end_id, mode, true); });
    auto [alt, alt_us] = run_timed([&] { return router.find_shortest_path_alt(start_id, end_id, mode, true); });
    auto [balt, balt_us] = run_timed([&] { return router.find_shortest_path_bidir_alt(start_id, end_id, mode, true); });
    auto [ch_res, ch_us] = run_timed([&] { return router.find_shortest_path_ch(start_id, end_id, mode, false); });
    RouteResult base_dij = router.find_shortest_path(start_id, end_id, mode, false);

    std::cout << "=== " << pair.origin_name << " -> " << pair.dest_name << " ===\n";
    if (!dij.found || !balt.found || !ch_res.found) {
        std::cout << "  Route not found.\n\n";
        return;
    }

    bool exact_match = std::abs(dij.total_time_s - bdij.total_time_s) < 1e-3 &&
                       std::abs(dij.total_time_s - astar.total_time_s) < 1e-3 &&
                       std::abs(dij.total_time_s - bastar.total_time_s) < 1e-3 &&
                       std::abs(dij.total_time_s - alt.total_time_s) < 1e-3 &&
                       std::abs(dij.total_time_s - balt.total_time_s) < 1e-3 &&
                       std::abs(base_dij.total_time_s - ch_res.total_time_s) < 1e-2;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Distance / Time   : " << (balt.total_distance_m / 1000.0) << " km | "
              << (balt.total_time_s / 60.0) << " min (Optimality across all 7: "
              << (exact_match ? "EXACT MATCH" : "MISMATCH") << ")\n"
              << "  Dijkstra          : " << dij.nodes_explored << " states in " << dij_us << " us\n"
              << "  Bidir Dijkstra    : " << bdij.nodes_explored << " states in " << bdij_us << " us\n"
              << "  A* (Haversine)    : " << astar.nodes_explored << " states in " << astar_us << " us\n"
              << "  Bidir A*          : " << bastar.nodes_explored << " states in " << bastar_us << " us\n"
              << "  ALT (16 Landmarks): " << alt.nodes_explored << " states in " << alt_us << " us\n"
              << "  Bidir ALT         : " << balt.nodes_explored << " states in " << balt_us << " us\n"
              << "  CH (Stall-on-Dem.): " << ch_res.nodes_explored << " nodes in " << ch_us << " us\n\n";
}

void run_benchmarks(const Graph& jaipur, const KDTree& kdtree, const Router& router) {
    std::vector<LandmarkPair> routes = {
        {"Jaipur Junction", 26.9196, 75.7880, "Hawa Mahal", 26.9239, 75.8267},
        {"Birla Mandir", 26.8922, 75.8154, "Amer Fort", 26.9855, 75.8513},
        {"Jaipur Airport (JAI)", 26.8289, 75.8056, "Nahargarh Fort", 26.9373, 75.8155}
    };

    const double mb = static_cast<double>(jaipur.get_mapped_bytes()) / (1024.0 * 1024.0);
    const CHStats& ch_st = router.get_ch_stats();
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "--- 7-ALGORITHM BENCHMARK | "
           << jaipur.nodes.size() << " nodes, " << jaipur.edges.size() << " edges ("
           << mb << " MB) ---\n"
           << "--- Graph mmap(): " << jaipur.get_mmap_load_us() << " us | CH: ";
    if (ch_st.loaded_from_mmap) {
        const double ch_mb = static_cast<double>(router.get_ch_archive_bytes()) / (1024.0 * 1024.0);
        std::cout << "Zero-Copy mmap() in " << router.get_ch_mmap_us()
                  << " us (" << ch_mb << " MB) ---\n\n";
    } else {
     std::cout << "Built & Serialized in " << ch_st.build_time_ms << " ms ---\n\n";
    }

    for (const auto& pair : routes) {
        benchmark_landmark(kdtree, router, pair, RoutingMode::FASTEST_TIME);
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(jaipur.nodes.size() - 1));

    uint64_t sum_dij = 0, sum_bdij = 0, sum_astar = 0, sum_bastar = 0, sum_alt = 0, sum_balt = 0, sum_ch = 0;
    double us_dij = 0.0, us_bdij = 0.0, us_astar = 0.0, us_bastar = 0.0, us_alt = 0.0, us_balt = 0.0, us_ch = 0.0;
    int valid_queries = 0;
    int mismatches = 0;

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
        RouteResult bdij = router.find_shortest_path_bidir_dijkstra(u, v, RoutingMode::FASTEST_TIME, true);
        auto t3 = std::chrono::high_resolution_clock::now();

        auto t4 = std::chrono::high_resolution_clock::now();
        RouteResult astar = router.find_shortest_path_astar(u, v, RoutingMode::FASTEST_TIME, true);
        auto t5 = std::chrono::high_resolution_clock::now();

        auto t6 = std::chrono::high_resolution_clock::now();
        RouteResult bastar = router.find_shortest_path_bidir_astar(u, v, RoutingMode::FASTEST_TIME, true);
        auto t7 = std::chrono::high_resolution_clock::now();

        auto t8 = std::chrono::high_resolution_clock::now();
        RouteResult alt = router.find_shortest_path_alt(u, v, RoutingMode::FASTEST_TIME, true);
        auto t9 = std::chrono::high_resolution_clock::now();

        auto t10 = std::chrono::high_resolution_clock::now();
        RouteResult balt = router.find_shortest_path_bidir_alt(u, v, RoutingMode::FASTEST_TIME, true);
        auto t11 = std::chrono::high_resolution_clock::now();

        auto t12 = std::chrono::high_resolution_clock::now();
        RouteResult ch_res = router.find_shortest_path_ch(u, v, RoutingMode::FASTEST_TIME, false);
        auto t13 = std::chrono::high_resolution_clock::now();
        RouteResult base_dij = router.find_shortest_path(u, v, RoutingMode::FASTEST_TIME, false);
        RouteResult cch_res = router.find_shortest_path_cch(u, v, RoutingMode::FASTEST_TIME, false);

        if (std::abs(dij.total_time_s - bdij.total_time_s) > 1e-3 ||
            std::abs(dij.total_time_s - astar.total_time_s) > 1e-3 ||
            std::abs(dij.total_time_s - bastar.total_time_s) > 1e-3 ||
            std::abs(dij.total_time_s - alt.total_time_s) > 1e-3 ||
            std::abs(dij.total_time_s - balt.total_time_s) > 1e-3 ||
            std::abs(base_dij.total_time_s - ch_res.total_time_s) > 1e-2 ||
            std::abs(base_dij.total_time_s - cch_res.total_time_s) > 1e-2) {
            ++mismatches;
        }

        sum_dij += dij.nodes_explored;
        sum_bdij += bdij.nodes_explored;
        sum_astar += astar.nodes_explored;
        sum_bastar += bastar.nodes_explored;
        sum_alt += alt.nodes_explored;
        sum_balt += balt.nodes_explored;
        sum_ch += ch_res.nodes_explored;

        us_dij += std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_bdij += std::chrono::duration<double, std::micro>(t3 - t2).count();
        us_astar += std::chrono::duration<double, std::micro>(t5 - t4).count();
        us_bastar += std::chrono::duration<double, std::micro>(t7 - t6).count();
        us_alt += std::chrono::duration<double, std::micro>(t9 - t8).count();
        us_balt += std::chrono::duration<double, std::micro>(t11 - t10).count();
        us_ch += std::chrono::duration<double, std::micro>(t13 - t12).count();
        ++valid_queries;
    }

    const double expansion_pct = (ch_st.original_edges > 0)
        ? (100.0 * static_cast<double>(ch_st.shortcut_edges) / static_cast<double>(ch_st.original_edges))
        : 0.0;

    std::cout << "--- 100 RANDOM QUERIES SUMMARY (MISMATCHES: " << mismatches << ") ---\n"
              << "  Dijkstra       : " << (sum_dij / 100) << " states (" << (us_dij / 100.0) << " us)\n"
              << "  Bidir Dijkstra : " << (sum_bdij / 100) << " states (" << (us_bdij / 100.0) << " us)\n"
              << "  A* (Haversine) : " << (sum_astar / 100) << " states (" << (us_astar / 100.0) << " us)\n"
              << "  Bidir A*       : " << (sum_bastar / 100) << " states (" << (us_bastar / 100.0) << " us)\n"
              << "  ALT            : " << (sum_alt / 100) << " states (" << (us_alt / 100.0) << " us)\n"
              << "  Bidir ALT      : " << (sum_balt / 100) << " states (" << (us_balt / 100.0) << " us)\n"
              << "  CH (Stall-on-D): " << (sum_ch / 100) << " nodes (" << (us_ch / 100.0) << " us)\n\n"
              << "--- CONTRACTION HIERARCHIES (CH) SUMMARY ---\n"
              << "  Build Time     : " << ch_st.build_time_ms << " ms\n"
              << "  Base Edges     : " << ch_st.original_edges << "\n"
              << "  Shortcuts Added: " << ch_st.shortcut_edges
              << " (+" << expansion_pct << "% graph expansion)\n"
              << "  Up / Down Edges: " << ch_st.up_edge_count << " / " << ch_st.down_edge_count << "\n"
              << "  Max Hierarchy  : Level " << ch_st.max_level << "\n";
              
    const CCHStats& cchs = router.get_cch_stats();
    if (cchs.loaded_from_mmap) {
        std::cout << "CCH Topology: Zero-Copy mmap() in " << cchs.topology_mmap_us << " us ("
                  << (static_cast<double>(cchs.archive_bytes) / (1024.0 * 1024.0)) << " MB) | ";
    } else {
        std::cout << "CCH Topology: Built in " << cchs.topology_build_ms << " ms | ";
    }
    std::cout << "Parallel Customize (" << cchs.worker_threads << " threads, "
              << cchs.parallel_levels << " DAG levels): " << cchs.last_customize_ms << " ms ("
              << cchs.lower_triangles << " triangles, "
              << cchs.shortcut_arcs << " shortcuts)\n";     
              
    const std::vector<Node> sample_pts = {
        {26.9196, 75.7880}, {26.9239, 75.8267}, {26.8922, 75.8154}, {26.9855, 75.8513},
        {26.8242, 75.8122}, {26.9373, 75.8155}, {26.9124, 75.7873}, {26.8549, 75.8243},
        {26.9525, 75.8427}, {26.8851, 75.7640}
    };
    std::vector<uint32_t> matrix_nodes;
    matrix_nodes.reserve(sample_pts.size());
    for (const Node& pt : sample_pts) {
        matrix_nodes.push_back(kdtree.find_nearest(pt.lat, pt.lon).first);
    }
    CCHMatrixResult m10 = router.compute_cost_matrix(
        matrix_nodes, matrix_nodes, RoutingMode::FASTEST_TIME
    );
    std::cout << "Bucket CCH 10x10 Matrix (100 pairs): " << m10.query_us << " us | "
              << "Fwd/Bwd states: " << m10.forward_states << "/" << m10.backward_states
              << " | Bucket scans: " << m10.bucket_scans << "\n";    
              
    const uint32_t jpr_jn = kdtree.find_nearest(26.9196, 75.7880).first;
    IsochroneResult iso = IsochroneEngine::compute(
        jaipur, nullptr, jpr_jn, {5.0, 10.0, 15.0, 20.0}, 72
    );
    std::cout << "Isochrone (5/10/15/20 min, 72 sectors): " << iso.compute_us << " us | "
              << "Settled: " << iso.settled_nodes << " nodes | "
              << "20-min reach: " << iso.bands.back().area_km2 << " km^2\n";          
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

void write_geojson_multistop(
    std::ostream& out,
    const Graph& graph,
    const KDTree& kdtree,
    const Router& router,
    const TrafficManager& traffic,
    const std::vector<Node>& waypoints,
    const std::string& algo,
    const std::string& mode_str,
    bool use_turn_penalties,
    bool optimize_order
) {
    if (waypoints.size() < 2) {
        out << "{\"type\":\"FeatureCollection\",\"properties\":{\"found\":false},\"features\":[]}" << std::endl;
        return;
    }

    RoutingMode mode = (mode_str == "distance")
        ? RoutingMode::SHORTEST_DISTANCE
        : RoutingMode::FASTEST_TIME;

    std::vector<uint32_t> wp_nodes(waypoints.size());
    for (size_t i = 0; i < waypoints.size(); ++i) {
        auto [nid, snap_m] = kdtree.find_nearest(waypoints[i].lat, waypoints[i].lon);
        (void)snap_m;
        wp_nodes[i] = nid;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<size_t> order(waypoints.size());
    std::iota(order.begin(), order.end(), 0);
    if (optimize_order && waypoints.size() >= 3) {
        order = router.optimize_waypoint_order(wp_nodes, mode, use_turn_penalties);
    }

    std::vector<RouteResult> routes;
    std::vector<std::vector<Node>> polylines;
    std::vector<std::vector<DirectionStep>> all_steps;
    std::vector<uint32_t> combined_explored_fwd;
    std::vector<uint32_t> combined_explored_bwd;
    uint32_t total_states_explored = 0;
    bool found = false;

    if (waypoints.size() == 2) {
        routes = router.find_alternative_routes(
            wp_nodes[0], wp_nodes[1], mode, use_turn_penalties, algo, 3
        );
        found = !routes.empty() && routes[0].found;
        polylines.resize(routes.size());
        all_steps.resize(routes.size());
        for (size_t r = 0; r < routes.size(); ++r) {
            polylines[r] = build_polyline(graph, wp_nodes[0], wp_nodes[1], routes[r]);
            all_steps[r] = build_directions(graph, routes[r].path, routes[r].path_edges);
            total_states_explored += routes[r].nodes_explored;
        }
        if (found) {
            combined_explored_fwd = routes[0].explored_nodes;
            combined_explored_bwd = routes[0].explored_nodes_backward;
        }
    } else {
        RouteResult combined;
        combined.found = true;
        std::vector<Node> full_poly;
        std::vector<DirectionStep> full_steps;

        for (size_t leg = 0; leg + 1 < order.size(); ++leg) {
            uint32_t u = wp_nodes[order[leg]];
            uint32_t v = wp_nodes[order[leg + 1]];

            RouteResult leg_res = router.find_route_by_algo(u, v, mode, use_turn_penalties, algo);
            if (!leg_res.found) {
                combined.found = false;
                break;
            }

            combined.total_distance_m += leg_res.total_distance_m;
            combined.total_time_s += leg_res.total_time_s;
            combined.total_turn_penalty_s += leg_res.total_turn_penalty_s;
            combined.nodes_explored += leg_res.nodes_explored;
            combined.traffic_delay_s += leg_res.traffic_delay_s;
            combined_explored_fwd.insert(
                combined_explored_fwd.end(),
                leg_res.explored_nodes.begin(),
                leg_res.explored_nodes.end()
            );
            combined_explored_bwd.insert(
                combined_explored_bwd.end(),
                leg_res.explored_nodes_backward.begin(),
                leg_res.explored_nodes_backward.end()
            );

            std::vector<Node> leg_poly = build_polyline(graph, u, v, leg_res);
            for (const Node& pt : leg_poly) {
                if (!full_poly.empty() &&
                    std::abs(full_poly.back().lat - pt.lat) < 1e-7 &&
                    std::abs(full_poly.back().lon - pt.lon) < 1e-7) {
                    continue;
                }
                full_poly.push_back(pt);
            }

            std::vector<DirectionStep> leg_steps = build_directions(
                graph, leg_res.path, leg_res.path_edges
            );
            if (!leg_steps.empty()) {
                if (leg + 2 < order.size()) {
                    leg_steps.back().maneuver = "Arrive at Stop " + std::to_string(leg + 2);
                } else {
                    leg_steps.back().maneuver = "Arrive at final destination";
                }
                full_steps.insert(full_steps.end(), leg_steps.begin(), leg_steps.end());
            }
        }

        found = combined.found;
        if (found) {
            total_states_explored = combined.nodes_explored;
            routes.push_back(std::move(combined));
            polylines.push_back(std::move(full_poly));
            all_steps.push_back(std::move(full_steps));
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    out << std::fixed << std::setprecision(7);
    out << "{\"type\":\"FeatureCollection\",\"properties\":{"
              << "\"found\":" << (found ? "true" : "false") << ","
              << "\"algorithm\":\"" << algo << "\","
              << "\"mode\":\"" << mode_str << "\","
              << "\"turn_penalties\":" << (use_turn_penalties ? "true" : "false") << ","
              << "\"optimized\":" << ((optimize_order && waypoints.size() >= 3) ? "true" : "false") << ","
              << "\"waypoint_count\":" << waypoints.size() << ","
              << "\"waypoint_order\":[";

    for (size_t i = 0; i < order.size(); ++i) {
        out << order[i];
        if (i + 1 < order.size()) {
            out << ",";
        }
    }

    out << "],"
              << "\"distance_m\":" << (found ? routes[0].total_distance_m : 0.0) << ","
              << "\"time_s\":" << (found ? routes[0].total_time_s : 0.0) << ","
              << "\"turn_penalty_s\":" << (found ? routes[0].total_turn_penalty_s : 0.0) << "," ;

              const CHStats& active_ch = router.get_ch_stats(mode);

    out << "\"nodes_explored\":" << total_states_explored << ","
              << "\"explored_fwd_count\":" << combined_explored_fwd.size() << ","
              << "\"explored_bwd_count\":" << combined_explored_bwd.size() << ","
              << "\"total_nodes\":" << graph.edges.size() << ","
              << "\"latency_us\":" << latency_us << ","
              << "\"graph_mmap_us\":" << graph.get_mmap_load_us() << ","
              << "\"ch_mmap_us\":" << router.get_ch_mmap_us() << ","
              << "\"ch_from_mmap\":" << (active_ch.loaded_from_mmap ? "true" : "false") << ","
              << "\"ch_shortcuts\":" << active_ch.shortcut_edges << ","
              << "\"cch_customize_ms\":" << router.get_cch_stats().last_customize_ms << ","
              << "\"cch_triangles\":" << router.get_cch_stats().lower_triangles << ","
              << "\"routes\":[";

    for (size_t r = 0; r < routes.size(); ++r) {
        std::string label;
        if (waypoints.size() > 2) {
            label = (optimize_order ? "Optimized Tour (" : "Multi-Stop (") +
                    std::to_string(waypoints.size()) + " stops)";
        } else {
            label = (r == 0)
                ? (mode == RoutingMode::FASTEST_TIME ? "Fastest" : "Shortest")
                : ("Alternative " + std::to_string(r));
        }

        out << "{\"index\":" << r << ","
                  << "\"label\":\"" << label << "\","
                  << "\"distance_m\":" << std::setprecision(2) << routes[r].total_distance_m << ","
                  << "\"time_s\":" << routes[r].total_time_s << ","
                  << "\"turn_penalty_s\":" << routes[r].total_turn_penalty_s << ","
                  << "\"traffic_delay_s\":" << (found ? routes[0].traffic_delay_s : 0.0) << ","
                  << "\"traffic_preset\":\"" << json_escape(traffic.preset()) << "\","
                  << "\"active_incidents\":" << traffic.active_incidents().size() << ","
                  << "\"nodes_explored\":" << routes[r].nodes_explored << ","
                  << "\"directions\":[";

        for (size_t i = 0; i < all_steps[r].size(); ++i) {
            out << "{\"maneuver\":\"" << json_escape(all_steps[r][i].maneuver) << "\","
                      << "\"icon\":\"" << json_escape(all_steps[r][i].icon) << "\","
                      << "\"street\":\"" << json_escape(all_steps[r][i].street) << "\","
                      << "\"distance_m\":" << std::setprecision(1) << all_steps[r][i].distance_m << ","
                      << "\"time_s\":" << all_steps[r][i].time_s << "}";
            if (i + 1 < all_steps[r].size()) {
                out << ",";
            }
        }
        out << std::setprecision(7) << "]}";
        if (r + 1 < routes.size()) {
            out << ",";
        }
    }

    out << "]},\"features\":[";

    if (found) {
        for (size_t r = 0; r < routes.size(); ++r) {
            if (polylines[r].empty()) {
                continue;
            }
            out << "{\"type\":\"Feature\",\"properties\":{\"role\":\"route\",\"route_index\":" << r
                      << "},\"geometry\":{\"type\":\"LineString\",\"coordinates\":[";
            for (size_t i = 0; i < polylines[r].size(); ++i) {
                out << "[" << polylines[r][i].lon << "," << polylines[r][i].lat << "]";
                if (i + 1 < polylines[r].size()) {
                    out << ",";
                }
            }
            out << "]}},";
        }

        for (size_t s = 0; s < order.size(); ++s) {
            uint32_t nid = wp_nodes[order[s]];
            out << "{\"type\":\"Feature\",\"properties\":{\"role\":\"waypoint\",\"stop_number\":"
                      << (s + 1) << ",\"total_stops\":" << order.size()
                      << ",\"original_index\":" << order[s]
                      << "},\"geometry\":{\"type\":\"Point\",\"coordinates\":["
                      << graph.nodes[nid].lon << "," << graph.nodes[nid].lat << "]}},";
        }

        const auto& landmarks = router.get_landmark_nodes();
        for (size_t k = 0; k < landmarks.size(); ++k) {
            const Node& lm = graph.nodes[landmarks[k]];
            out << "{\"type\":\"Feature\",\"properties\":{\"role\":\"landmark\",\"landmark_index\":"
                      << (k + 1) << "},\"geometry\":{\"type\":\"Point\",\"coordinates\":["
                      << lm.lon << "," << lm.lat << "]}},";
        }

        out << "{\"type\":\"Feature\",\"properties\":{\"role\":\"explored\"},\"geometry\":{\"type\":\"MultiPoint\",\"coordinates\":[";
        for (size_t i = 0; i < combined_explored_fwd.size(); ++i) {
            const Node& node = graph.nodes[combined_explored_fwd[i]];
            out << "[" << node.lon << "," << node.lat << "]";
            if (i + 1 < combined_explored_fwd.size()) {
                out << ",";
            }
        }
        out << "]}},"
                  << "{\"type\":\"Feature\",\"properties\":{\"role\":\"explored_backward\"},\"geometry\":{\"type\":\"MultiPoint\",\"coordinates\":[";
        for (size_t i = 0; i < combined_explored_bwd.size(); ++i) {
            const Node& node = graph.nodes[combined_explored_bwd[i]];
            out << "[" << node.lon << "," << node.lat << "]";
            if (i + 1 < combined_explored_bwd.size()) {
                out << ",";
            }
        }
        out << "]}}";
    }

    out << "]}" << std::endl;
}

void print_geojson_multistop(
    const Graph& graph,
    const KDTree& kdtree,
    const Router& router,
    const TrafficManager& traffic,
    const std::vector<Node>& waypoints,
    const std::string& algo,
    const std::string& mode_str,
    bool use_turn_penalties,
    bool optimize_stops
) {
    write_geojson_multistop(
        std::cout, graph, kdtree, router, traffic,
        waypoints, algo, mode_str, use_turn_penalties, optimize_stops
    );
}

int main(int argc, char* argv[]) {
    const char* env_graph = std::getenv("METROROUTE_GRAPH");
    std::string graph_path = (env_graph != nullptr && env_graph[0] != '\0')
        ? std::string(env_graph)
        : "../data/graph.bin";

    bool serve_mode = false;
    bool http_mode = false;
    uint16_t http_port = 8000;
    std::string web_dir = "../web";
    bool rebuild_ch = false;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve") {
            serve_mode = true;
        } else if (arg == "--http") {
            http_mode = true;
            if (i + 1 < argc && std::isdigit(static_cast<unsigned char>(argv[i + 1][0]))) {
                http_port = static_cast<uint16_t>(std::stoi(argv[++i]));
            }
        } else if (arg == "--web-dir" && i + 1 < argc) {
            web_dir = argv[++i];
        } else if (arg == "--rebuild-ch") {
            rebuild_ch = true;
        } else if (arg == "--graph" && i + 1 < argc) {
            graph_path = argv[++i];
        } else {
            positional.push_back(std::move(arg));
        }
    }   
    if (!serve_mode && positional.size() == 1) {
        graph_path = positional[0];
    }

    Graph jaipur;
    jaipur.load_from_binary(graph_path);

    KDTree kdtree;
    kdtree.build(jaipur.nodes);

    const std::string ch_cache_path = graph_path + ".ch";
    Router router(jaipur, ch_cache_path, rebuild_ch);
    TrafficManager traffic(jaipur);
    router.set_traffic_manager(&traffic);

       if (http_mode) {
        auto route_cb = [&](
            const std::vector<Node>& wps,
            const std::string& algo,
            const std::string& mode,
            bool use_turns,
            bool optimize
        ) -> std::string {
            std::ostringstream oss;
            write_geojson_multistop(
                oss, jaipur, kdtree, router, traffic,
                wps, algo, mode, use_turns, optimize
            );
            return oss.str();
        };

        HttpServer server(jaipur, kdtree, router, traffic, route_cb, web_dir, http_port);
        if (!server.start()) {
            std::cerr << "Failed to bind HTTP server on port " << http_port << "\n";
            return 1;
        }
        std::cout << "MetroRoute Native C++20 HTTP Server listening on http://localhost:"
                  << server.bound_port() << " (" << server.worker_count() << " worker threads)\n";
        server.serve_forever();
        return 0;
    }

    if (serve_mode) {
        std::string cmd;
        while (std::cin >> cmd) {
            if (cmd == "ROUTE") {
                std::string algo;
                std::string mode;
                int turns_flag = 1;
                int optimize_flag = 0;
                size_t num_waypoints = 0;
                if (!(std::cin >> algo >> mode >> turns_flag >> optimize_flag >> num_waypoints)) {
                    break;
                }
                std::vector<Node> waypoints(num_waypoints);
                for (size_t i = 0; i < num_waypoints; ++i) {
                    std::cin >> waypoints[i].lat >> waypoints[i].lon;
                }
                print_geojson_multistop(
                    jaipur, kdtree, router,traffic,
                    waypoints, algo, mode,
                    turns_flag != 0, optimize_flag != 0
                );
            }else if (cmd == "TRAFFIC_SET") {
                std::string preset;
                if (!(std::cin >> preset)) {
                    break;
                }
                traffic.set_preset(preset);
                TrafficSummary s = traffic.summary();
                std::cout << std::fixed << std::setprecision(3)
                         << "{\"ok\":true,\"preset\":\"" << json_escape(s.preset) << "\","
                         << "\"congested_edges\":" << s.congested_edges << ","
                         << "\"severe_edges\":" << s.severe_edges << ","
                         << "\"incident_count\":" << s.incident_count << ","
                         << "\"avg_multiplier\":" << s.avg_multiplier << "}" << std::endl;
            } else if (cmd == "TRAFFIC_INCIDENT") {
                double lat = 0.0, lon = 0.0, radius_m = 450.0;
                float mult = 4.5f;
                 if (!(std::cin >> lat >> lon >> radius_m >> mult)) {
               break;
                }
                traffic.add_incident(lat, lon, radius_m, mult, "Road Incident");
                TrafficSummary s = traffic.summary();
                std::cout << "{\"ok\":true,\"preset\":\"" << json_escape(s.preset) << "\","
                         << "\"congested_edges\":" << s.congested_edges << ","
                         << "\"incident_count\":" << s.incident_count << "}" << std::endl;
            } else if (cmd == "TRAFFIC_CLEAR_INCIDENTS") {
                traffic.clear_incidents();
                TrafficSummary s = traffic.summary();
                std::cout << "{\"ok\":true,\"preset\":\"" << json_escape(s.preset) << "\","
                          << "\"congested_edges\":" << s.congested_edges << ","
                          << "\"incident_count\":" << s.incident_count << "}" << std::endl;
            } else if (cmd == "TRAFFIC_OVERLAY") {
                traffic.write_overlay_geojson(std::cout);
                std::cout << std::endl;
            }
        }
        return 0;
    }

    if (positional.size() == 6 || positional.size() == 7) {
        std::vector<Node> waypoints = {
            {std::stod(positional[0]), std::stod(positional[1])},
            {std::stod(positional[2]), std::stod(positional[3])}
        };
        std::string algo = positional[4];
        std::string mode = positional[5];
        bool use_turns = (positional.size() == 7) ? (std::stoi(positional[6]) != 0) : true;

        print_geojson_multistop(
           jaipur, kdtree, router, traffic,
           waypoints, algo, mode,
           use_turns, false
        );
        return 0;
    }

    run_benchmarks(jaipur, kdtree, router);
    return 0;
}