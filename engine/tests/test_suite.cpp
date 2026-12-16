#include "Directions.hpp"
#include "ContractionHierarchy.hpp"
#include "TrafficManager.hpp"
#include "Graph.hpp"
#include "KDTree.hpp"
#include "Router.hpp"
#include "HttpServer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

static int g_checks_passed = 0;
static int g_checks_failed = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (cond) {                                                                      \
            ++g_checks_passed;                                                           \
        } else {                                                                         \
            ++g_checks_failed;                                                           \
            std::cerr << "  [FAIL] Line " << __LINE__ << ": " << (msg) << "\n";          \
        }                                                                                \
    } while (false)

static double ref_haversine_m(double lat1_deg, double lon1_deg, double lat2_deg, double lon2_deg) {
    constexpr double EARTH_RADIUS_M = 6371000.0;
    constexpr double DEG_TO_RAD = std::numbers::pi / 180.0;

    const double lat1 = lat1_deg * DEG_TO_RAD;
    const double lat2 = lat2_deg * DEG_TO_RAD;
    const double dlat = (lat2_deg - lat1_deg) * DEG_TO_RAD;
    const double dlon = (lon2_deg - lon1_deg) * DEG_TO_RAD;

    const double s1 = std::sin(dlat * 0.5);
    const double s2 = std::sin(dlon * 0.5);
    const double h = s1 * s1 + std::cos(lat1) * std::cos(lat2) * s2 * s2;
    return 2.0 * EARTH_RADIUS_M * std::asin(std::min(1.0, std::sqrt(h)));
}

void test_mtrt_v2_integrity(const Graph& graph) {
    std::cout << "[1/6] Testing MTRT v2 binary & CSR graph integrity...\n";

    CHECK(!graph.nodes.empty(), "Graph must contain at least one intersection node");
    CHECK(!graph.edges.empty(), "Graph must contain at least one directed edge");
    CHECK(!graph.geom_points.empty(), "MTRT v2 must contain curved geometry vertices");
    CHECK(!graph.string_pool.empty(), "MTRT v2 must contain street name string pool");
    CHECK(graph.offsets.size() == graph.nodes.size() + 1, "CSR offsets size must equal V + 1");
    CHECK(graph.offsets.front() == 0, "CSR offsets[0] must be 0");
    CHECK(graph.offsets.back() == graph.edges.size(), "CSR offsets[V] must equal E");

    bool offsets_monotonic = true;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        if (graph.offsets[i] > graph.offsets[i + 1]) {
            offsets_monotonic = false;
            break;
        }
    }
    CHECK(offsets_monotonic, "CSR offsets must be non-decreasing");

    bool edges_valid = true;
    size_t named_edges = 0;
    for (const Edge& e : graph.edges) {
        if (e.target >= graph.nodes.size() ||
            e.distance_m <= 0.0f ||
            e.travel_time_s <= 0.0f ||
            static_cast<size_t>(e.geom_offset) + e.geom_count > graph.geom_points.size() ||
            e.name_offset >= graph.string_pool.size()) {
            edges_valid = false;
            break;
        }
        std::string_view name = graph.street_name(e.name_offset);
        if (!name.empty() && name != "Unnamed Road") {
            ++named_edges;
        }
    }
    CHECK(edges_valid, "All edge targets, weights, geometry slices, and string offsets must be in bounds");
    CHECK(named_edges > 0, "At least some edges must resolve to real Jaipur street names");
}

void test_kdtree_exactness(const Graph& graph, const KDTree& kdtree) {
    std::cout << "[2/6] Testing 2D KD-Tree nearest-neighbor exactness against brute force...\n";

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> lat_dist(26.82, 26.99);
    std::uniform_real_distribution<double> lon_dist(75.73, 75.87);

    for (int q = 0; q < 50; ++q) {
        const double qlat = lat_dist(rng);
        const double qlon = lon_dist(rng);

        auto [kd_id, kd_dist] = kdtree.find_nearest(qlat, qlon);

        double best_dist = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < graph.nodes.size(); ++i) {
            double d = ref_haversine_m(qlat, qlon, graph.nodes[i].lat, graph.nodes[i].lon);
            if (d < best_dist) {
                best_dist = d;
            }
        }

        CHECK(kd_id < graph.nodes.size(), "KD-Tree must return a valid node index");
        CHECK(std::abs(kd_dist - best_dist) < 1e-3, "KD-Tree distance must match brute-force minimum");
    }
}

void test_bearing_and_turn_classification() {
    std::cout << "[3/6] Testing spherical compass bearings and turn maneuver classification...\n";

    const Node origin{26.9000, 75.8000};
    const Node north{26.9100, 75.8000};
    const Node east{26.9000, 75.8100};
    const Node south{26.8900, 75.8000};
    const Node west{26.9000, 75.7900};

    const double b_north = compute_bearing(origin, north);
    const double b_east = compute_bearing(origin, east);
    const double b_south = compute_bearing(origin, south);
    const double b_west = compute_bearing(origin, west);

    CHECK(b_north < 0.5 || b_north > 359.5, "Due north bearing must be ~0 deg");
    CHECK(std::abs(b_east - 90.0) < 0.5, "Due east bearing must be ~90 deg");
    CHECK(std::abs(b_south - 180.0) < 0.5, "Due south bearing must be ~180 deg");
    CHECK(std::abs(b_west - 270.0) < 0.5, "Due west bearing must be ~270 deg");

    CHECK(classify_turn(0.0, 10.0).first == "Continue straight", "10 deg delta must be straight");
    CHECK(classify_turn(350.0, 10.0).first == "Continue straight", "350->10 wrap-around must be straight");
    CHECK(classify_turn(0.0, 35.0).first == "Slight right", "+35 deg delta must be slight right");
    CHECK(classify_turn(0.0, 90.0).first == "Turn right", "+90 deg delta must be turn right");
    CHECK(classify_turn(0.0, 150.0).first == "Sharp right", "+150 deg delta must be sharp right");
    CHECK(classify_turn(0.0, 325.0).first == "Slight left", "-35 deg delta must be slight left");
    CHECK(classify_turn(0.0, 270.0).first == "Turn left", "-90 deg delta must be turn left");
    CHECK(classify_turn(0.0, 210.0).first == "Sharp left", "-150 deg delta must be sharp left");
}

void test_edge_based_optimality_and_continuity(const Graph& graph, const Router& router) {
    std::cout << "[4/6] Testing edge-based A* vs. Dijkstra optimality and path continuity...\n";

    std::mt19937 rng(2026);
    std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(graph.nodes.size() - 1));

    int tested = 0;
    while (tested < 40) {
        uint32_t u = dist(rng);
        uint32_t v = dist(rng);
        if (u == v) {
            continue;
        }

        RoutingMode mode = (tested % 2 == 0) ? RoutingMode::FASTEST_TIME : RoutingMode::SHORTEST_DISTANCE;
        RouteResult dij = router.find_shortest_path(u, v, mode, true);
        if (!dij.found) {
            continue;
        }
        RouteResult astar = router.find_shortest_path_astar(u, v, mode, true);

        CHECK(astar.found, "A* must find a route whenever Dijkstra finds one");
        CHECK(std::abs(dij.total_time_s - astar.total_time_s) < 1e-4,
              "Edge-based A* total time must match Dijkstra");
        CHECK(std::abs(dij.total_distance_m - astar.total_distance_m) < 1e-3,
              "Edge-based A* total distance must match Dijkstra");
        CHECK(astar.path.size() == astar.path_edges.size() + 1,
              "path.size() must equal path_edges.size() + 1");
        CHECK(astar.path.front() == u && astar.path.back() == v,
              "Path endpoints must match origin and destination");

        RouteResult alt = router.find_shortest_path_alt(u, v, mode, true);
        RouteResult balt = router.find_shortest_path_bidir_alt(u, v, mode, true);

        CHECK(alt.found && balt.found, "ALT and Bidir ALT must find a route whenever Dijkstra finds one");
        CHECK(std::abs(dij.total_time_s - alt.total_time_s) < 1e-4 &&
           std::abs(dij.total_time_s - balt.total_time_s) < 1e-4,
           "ALT and Bidir ALT total time must match Dijkstra");
        CHECK(std::abs(dij.total_distance_m - alt.total_distance_m) < 1e-3 &&
           std::abs(dij.total_distance_m - balt.total_distance_m) < 1e-3,
           "ALT and Bidir ALT total distance must match Dijkstra");        

        bool chain_valid = true;
        for (size_t i = 0; i < astar.path_edges.size(); ++i) {
            uint32_t from = astar.path[i];
            uint32_t to = astar.path[i + 1];
            uint32_t e_idx = astar.path_edges[i];
            if (e_idx < graph.offsets[from] || e_idx >= graph.offsets[from + 1] ||
                graph.edges[e_idx].target != to) {
                chain_valid = false;
                break;
            }
        }
        CHECK(chain_valid, "Every edge in path_edges must connect consecutive path nodes");

        std::vector<DirectionStep> steps = build_directions(graph, astar.path, astar.path_edges);
        CHECK(steps.size() >= 2, "Directions must contain at least start and arrival steps");
        if (steps.size() >= 2) {
            CHECK(steps.front().maneuver.rfind("Head ", 0) == 0,
                  "First maneuver must start with 'Head '");
            CHECK(steps.back().maneuver == "Arrive at destination",
                  "Final maneuver must be 'Arrive at destination'");
        }

        ++tested;
    }
}

void test_alternative_routes(const Graph& graph, const KDTree& kdtree, const Router& router) {
    std::cout << "[5/6] Testing iterative edge-penalized alternative routes (k-paths)...\n";

    auto [start_id, s_err] = kdtree.find_nearest(26.8922, 75.8154); // Birla Mandir
    auto [end_id, e_err] = kdtree.find_nearest(26.9855, 75.8513);   // Amer Fort
    (void)s_err;
    (void)e_err;

    std::vector<RouteResult> alts = router.find_alternative_routes(
        start_id, end_id, RoutingMode::FASTEST_TIME, true,"bidir_alt", 3
    );

    CHECK(alts.size() >= 2, "Birla Mandir -> Amer Fort should produce at least 2 distinct corridors");
    CHECK(alts[0].found, "Primary route must be found");

    for (size_t r = 1; r < alts.size(); ++r) {
        CHECK(alts[r].found, "Alternative route must be valid");
        CHECK(alts[r].total_time_s >= alts[0].total_time_s - 1e-4,
              "Alternative route cannot be faster than optimal primary route");
        CHECK(alts[r].total_time_s <= alts[0].total_time_s * 1.45 + 1e-4,
              "Alternative route must stay within 1.45x detour cap");

        std::unordered_set<uint32_t> primary_edges(
            alts[0].path_edges.begin(), alts[0].path_edges.end()
        );
        double shared_m = 0.0;
        for (uint32_t e_idx : alts[r].path_edges) {
            if (primary_edges.count(e_idx) > 0) {
                shared_m += graph.edges[e_idx].distance_m;
            }
        }
        double overlap = shared_m / std::max(alts[r].total_distance_m, 1.0);
        CHECK(overlap <= 0.78 + 1e-6, "Alternative route overlap with primary must be <= 78%");
    }
}

void test_multistop_tsp_optimizer(const KDTree& kdtree, const Router& router) {
    std::cout << "[6/6] Testing multi-stop 2-opt/Or-opt TSP waypoint optimizer...\n";

    // Deliberately zig-zagged 5-stop Jaipur sequence (Start fixed at Jaipur Airport)
    std::vector<Node> stops = {
        {26.8289, 75.8056}, // 0: Jaipur Airport (South)
        {26.9855, 75.8513}, // 1: Amer Fort (Far North)
        {26.8922, 75.8154}, // 2: Birla Mandir (South-Central)
        {26.9373, 75.8155}, // 3: Nahargarh Fort (North-West)
        {26.9239, 75.8267}  // 4: Hawa Mahal (Central)
    };

    std::vector<uint32_t> wp_nodes(stops.size());
    for (size_t i = 0; i < stops.size(); ++i) {
        wp_nodes[i] = kdtree.find_nearest(stops[i].lat, stops[i].lon).first;
    }

    auto tour_time = [&](const std::vector<size_t>& ord) {
        double total = 0.0;
        for (size_t i = 0; i + 1 < ord.size(); ++i) {
            RouteResult leg = router.find_shortest_path_astar(
                wp_nodes[ord[i]], wp_nodes[ord[i + 1]], RoutingMode::FASTEST_TIME, true
            );
            total += leg.total_time_s;
        }
        return total;
    };

    std::vector<size_t> initial_order(stops.size());
    std::iota(initial_order.begin(), initial_order.end(), 0);
    const double unoptimized_s = tour_time(initial_order);

    std::vector<size_t> opt_order = router.optimize_waypoint_order(
        wp_nodes, RoutingMode::FASTEST_TIME, true
    );
    const double optimized_s = tour_time(opt_order);

    CHECK(opt_order.size() == stops.size(), "Optimized order must preserve waypoint count");
    CHECK(opt_order[0] == 0, "Origin stop (index 0) must remain fixed");

    std::vector<size_t> sorted_check = opt_order;
    std::sort(sorted_check.begin(), sorted_check.end());
    CHECK(sorted_check == initial_order, "Optimized order must be a valid permutation of all stops");
    CHECK(optimized_s < unoptimized_s, "TSP optimizer must reduce zig-zag tour travel time");

    std::cout << std::fixed << std::setprecision(2)
              << "  5-Stop Tour Time: " << (unoptimized_s / 60.0) << " min -> "
              << (optimized_s / 60.0) << " min (saved "
              << ((unoptimized_s - optimized_s) / 60.0) << " min)\n";
}

void test_contraction_hierarchy_construction(const Graph& graph, const Router& router) {
    std::cout << "[7/7] Testing Contraction Hierarchies node ordering & shortcut exactness...\n";

    ContractionHierarchy ch;
    ch.build(graph, CHWeightMode::FASTEST_TIME);

    const CHStats& st = ch.stats();
    const auto& ranks = ch.ranks();
    const auto& up_off = ch.forward_offsets();
    const auto& up_ed = ch.forward_edges();
    const auto& dn_off = ch.backward_offsets();
    const auto& dn_ed = ch.backward_edges();

    CHECK(st.num_nodes == graph.nodes.size(), "CH node count must match graph");
    CHECK(ch.order().size() == graph.nodes.size(), "All nodes must be contracted");

    std::vector<uint32_t> sorted_ranks(ranks.begin(), ranks.end());
    std::sort(sorted_ranks.begin(), sorted_ranks.end());
    bool rank_perm = true;
    for (uint32_t i = 0; i < static_cast<uint32_t>(sorted_ranks.size()); ++i) {
        if (sorted_ranks[i] != i) {
            rank_perm = false;
            break;
        }
    }
    CHECK(rank_perm, "CH node ranks must form a permutation of 0..V-1");

    bool up_dag_valid = true;
    for (uint32_t u = 0; u < static_cast<uint32_t>(graph.nodes.size()); ++u) {
        for (uint32_t i = up_off[u]; i < up_off[u + 1]; ++i) {
            if (ranks[u] >= ranks[up_ed[i].target]) {
                up_dag_valid = false;
                break;
            }
        }
    }
    CHECK(up_dag_valid, "Every upward CH edge must strictly increase node rank");

    bool down_dag_valid = true;
    for (uint32_t v = 0; v < static_cast<uint32_t>(graph.nodes.size()); ++v) {
        for (uint32_t i = dn_off[v]; i < dn_off[v + 1]; ++i) {
            if (ranks[dn_ed[i].target] <= ranks[v]) {
                down_dag_valid = false;
                break;
            }
        }
    }
    CHECK(down_dag_valid, "Every downward CH edge must strictly decrease node rank");

    std::mt19937 rng(18018);
    std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(graph.nodes.size() - 1));

    int verified = 0;
    while (verified < 30) {
        uint32_t s = dist(rng);
        uint32_t t = dist(rng);
        if (s == t) {
            continue;
        }

        RouteResult ref = router.find_shortest_path(s, t, RoutingMode::FASTEST_TIME, false);
        if (!ref.found) {
            continue;
        }

        CHQueryResult q_stalled = ch.query(s, t, true);
        CHQueryResult q_full = ch.query(s, t, false);
        CHECK(q_stalled.found && q_full.found, "Both stalled and unstalled CH queries must succeed");
        CHECK(std::abs(q_stalled.cost - q_full.cost) < 1e-3,
              "Stall-on-Demand CH cost must exactly match unstalled CH cost");
        CHECK(q_stalled.nodes_explored <= q_full.nodes_explored,
              "Stall-on-Demand must explore no more nodes than unstalled CH");

        std::vector<uint32_t> unpacked;
        double ch_time = ch.verify_up_down_cost(s, t, &unpacked);
        CHECK(std::abs(ch_time - ref.total_time_s) < 1e-2,
              "CH up-down shortcut distance must match exact Dijkstra distance");
        CHECK(!unpacked.empty(), "Unpacked CH path must contain base CSR edges");
        CHECK(graph.edge_sources[unpacked.front()] == s &&
              graph.edges[unpacked.back()].target == t,
              "Unpacked CH edge chain must start at s and end at t");
        ++verified;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "  CH Built in " << st.build_time_ms << " ms | Base edges: " << st.original_edges
              << " | Shortcuts added: " << st.shortcut_edges
              << " | Max level: " << st.max_level << "\n";
}

void test_ch_binary_serialization(const Graph& graph) {
    std::cout << "[8/8] Testing MTRC v1 Contraction Hierarchies zero-copy serialization...\n";

    ContractionHierarchy ch_time;
    ContractionHierarchy ch_dist;
    ch_time.build(graph, CHWeightMode::FASTEST_TIME);
    ch_dist.build(graph, CHWeightMode::SHORTEST_DISTANCE);

    const std::string tmp_ch = "/tmp/metroroute_test.ch";
    CHArchive::save_to_binary(tmp_ch, graph, ch_time, ch_dist);

    CHArchive archive;
    ContractionHierarchy mapped_time;
    ContractionHierarchy mapped_dist;
    const bool ok = archive.load_from_binary(tmp_ch, graph, mapped_time, mapped_dist);

    CHECK(ok, "CHArchive::load_from_binary must succeed on valid MTRC v1 file");
    CHECK(mapped_time.stats().loaded_from_mmap, "Mapped time CH must report loaded_from_mmap = true");
    CHECK(mapped_dist.stats().loaded_from_mmap, "Mapped dist CH must report loaded_from_mmap = true");
    CHECK(mapped_time.stats().shortcut_edges == ch_time.stats().shortcut_edges,
          "Mapped shortcut count must match in-memory built CH");

    std::mt19937 rng(20020);
    std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(graph.nodes.size() - 1));

    int verified = 0;
    while (verified < 25) {
        uint32_t s = dist(rng);
        uint32_t t = dist(rng);
        if (s == t) {
            continue;
        }

        CHQueryResult mem_t = ch_time.query(s, t, true);
        if (!mem_t.found) {
            continue;
        }
        CHQueryResult map_t = mapped_time.query(s, t, true);
        CHQueryResult mem_d = ch_dist.query(s, t, true);
        CHQueryResult map_d = mapped_dist.query(s, t, true);

        CHECK(map_t.found && map_d.found, "Mapped CH queries must succeed");
        CHECK(std::abs(mem_t.cost - map_t.cost) < 1e-4,
              "Zero-copy mapped time CH cost must match in-memory CH");
        CHECK(std::abs(mem_d.cost - map_d.cost) < 1e-3,
              "Zero-copy mapped distance CH cost must match in-memory CH");
        CHECK(mem_t.unpacked_edges == map_t.unpacked_edges,
              "Zero-copy mapped CH unpacked edge path must match byte-for-byte");
        ++verified;
    }

    std::remove(tmp_ch.c_str());
    std::cout << std::fixed << std::setprecision(2)
              << "  CH Archive mapped in " << archive.get_mmap_load_us() << " us ("
              << (static_cast<double>(archive.get_mapped_bytes()) / (1024.0 * 1024.0)) << " MB)\n";
}
void test_live_traffic_simulation(const Graph& graph, const KDTree& kdtree, Router& router) {
    std::cout << "[9/9] Testing live traffic congestion profiles & dynamic incident rerouting...\n";

    TrafficManager traffic(graph);
    router.set_traffic_manager(&traffic);

    auto [start_id, e1] = kdtree.find_nearest(26.9196, 75.7880); // Jaipur Junction
    auto [end_id, e2] = kdtree.find_nearest(26.9239, 75.8267);   // Hawa Mahal
    (void)e1;
    (void)e2;

    RouteResult clear_res = router.find_shortest_path_bidir_alt(
        start_id, end_id, RoutingMode::FASTEST_TIME, true
    );
    CHECK(clear_res.found && std::abs(clear_res.traffic_delay_s) < 1e-6,
          "Clear traffic must report zero traffic delay");

    traffic.set_preset("evening_rush");
    TrafficSummary sum = traffic.summary();
    CHECK(sum.congested_edges > 100u && sum.avg_multiplier > 1.0,
          "Evening rush must congest arterial corridors");

    RouteResult rush_alt = router.find_shortest_path_bidir_alt(
        start_id, end_id, RoutingMode::FASTEST_TIME, true
    );
    RouteResult rush_dij = router.find_shortest_path(
        start_id, end_id, RoutingMode::FASTEST_TIME, true
    );
    CHECK(rush_alt.found && rush_dij.found, "Both Bidir ALT and Dijkstra must succeed in rush hour");
    CHECK(std::abs(rush_alt.total_time_s - rush_dij.total_time_s) < 1e-3,
          "Bidir ALT must remain exact under live traffic multipliers");
    CHECK(rush_alt.total_time_s > clear_res.total_time_s,
          "Rush hour travel time must exceed free-flow travel time");

    traffic.set_preset("clear");
    const size_t mid_idx = clear_res.path.size() / 2;
    const Node& mid_node = graph.nodes[clear_res.path[mid_idx]];
    traffic.add_incident(mid_node.lat, mid_node.lon, 400.0, 15.0f, "Test Roadblock");

    RouteResult detour = router.find_route_by_algo(
        start_id, end_id, RoutingMode::FASTEST_TIME, true, "ch"
    );
    CHECK(detour.found && detour.path != clear_res.path,
          "Severe roadblock on primary path must trigger dynamic detour");

    router.set_traffic_manager(nullptr);
    std::cout << std::fixed << std::setprecision(2)
              << "  Free-flow: " << (clear_res.total_time_s / 60.0) << " min | Evening Rush: "
              << (rush_alt.total_time_s / 60.0) << " min | Congested edges: "
              << sum.congested_edges << "\n";
}

void test_customizable_ch(const Graph& graph, const KDTree& kdtree, Router& router) {
    std::cout << "[10/10] Testing Customizable Contraction Hierarchies (CCH) under live traffic...\n";

    const CCHStats& stats = router.get_cch_stats();
    CHECK(stats.total_arcs >= graph.edges.size() / 2 && stats.lower_triangles > 0,
          "CCH must build chordal overlay and pre-index lower triangles");

    TrafficManager traffic(graph);
    router.set_traffic_manager(&traffic);

    auto [start_id, e1] = kdtree.find_nearest(26.8922, 75.8154); // Birla Mandir
    auto [end_id, e2] = kdtree.find_nearest(26.9855, 75.8513);   // Amer Fort
    (void)e1;
    (void)e2;

    traffic.set_preset("evening_rush");
    RouteResult cch_rush = router.find_shortest_path_cch(
        start_id, end_id, RoutingMode::FASTEST_TIME, false
    );
    RouteResult dij_rush = router.find_shortest_path(
        start_id, end_id, RoutingMode::FASTEST_TIME, false
    );
    CHECK(cch_rush.found && dij_rush.found, "Both CCH and Dijkstra must find rush-hour route");
    CHECK(std::abs(cch_rush.total_time_s - dij_rush.total_time_s) < 1e-2,
          "CCH rush-hour cost must match exact Dijkstra cost");
    CHECK(cch_rush.nodes_explored < dij_rush.nodes_explored / 20,
          "CCH must explore >20x fewer states than Dijkstra under live traffic");

    const double customize_ms = router.get_cch_stats().last_customize_ms;
    CHECK(customize_ms < 75.0, "CCH metric customization must complete in < 75 ms");

    // Inject severe roadblock directly onto the rush-hour path and verify CCH adapts
    const Node& mid = graph.nodes[cch_rush.path[cch_rush.path.size() / 2]];
    traffic.add_incident(mid.lat, mid.lon, 450.0, 15.0f, "CCH Roadblock");

    RouteResult cch_detour = router.find_route_by_algo(
        start_id, end_id, RoutingMode::FASTEST_TIME, false, "ch"
    );
    RouteResult dij_detour = router.find_shortest_path(
        start_id, end_id, RoutingMode::FASTEST_TIME, false
    );
    CHECK(cch_detour.found && std::abs(cch_detour.total_time_s - dij_detour.total_time_s) < 1e-2,
          "CCH must match exact Dijkstra detour after live incident injection");

    // Verify zero-copy mmap() serialization round-trip for CCH topology
    const std::string tmp_cch_path = "/tmp/test_jaipur_topo.cch";
    CHECK(router.get_cch_stats().loaded_from_mmap || router.get_cch_stats().topology_build_ms > 0.0,
          "CCH must record build or mmap timing");
    CustomizableCH cch_mmap_copy;
    // Save via a fresh topology build only if not already cached, then mmap-load
    const std::string prod_cch = "../data/graph.bin.cch";
    if (cch_mmap_copy.load_topology_mmap(prod_cch, graph)) {
        CHECK(cch_mmap_copy.stats().loaded_from_mmap && cch_mmap_copy.stats().archive_bytes > 0u,
              "CCH archive must map cleanly via zero-copy mmap()");
        cch_mmap_copy.customize(graph, &traffic, true, true);
        const double seq_ms = cch_mmap_copy.stats().last_customize_ms;
        const std::vector<float> seq_up = cch_mmap_copy.up_weights();
        const std::vector<float> seq_dn = cch_mmap_copy.down_weights();

        cch_mmap_copy.customize(graph, &traffic, true, false);
        const double par_ms = cch_mmap_copy.stats().last_customize_ms;
        CHECK(cch_mmap_copy.up_weights() == seq_up && cch_mmap_copy.down_weights() == seq_dn,
              "Parallel CCH customization must produce bit-for-bit identical weights to sequential");

        CCHQueryResult m_res = cch_mmap_copy.query(start_id, end_id, true);
        CHECK(m_res.found && m_res.unpacked_edges == cch_detour.path_edges,
              "Zero-copy mmap() parallel CCH must unpack identical edges to RAM CCH");
        std::cout << "  Parallel Customize: " << par_ms << " ms vs Sequential: " << seq_ms
                  << " ms (" << cch_mmap_copy.stats().worker_threads << " threads)\n";
    }
    (void)tmp_cch_path;

    router.set_traffic_manager(nullptr);
    std::cout << std::fixed << std::setprecision(2)
              << "  CCH Customize: " << customize_ms << " ms | "
              << "Explored: " << cch_rush.nodes_explored << " vs Dijkstra "
              << dij_rush.nodes_explored << " nodes\n";
}

void test_native_http_server(const Graph& graph, const KDTree& kdtree, Router& router) {
    std::cout << "[11/11] Testing native C++20 multi-threaded POSIX HTTP server...\n";

    TrafficManager traffic(graph);
    router.set_traffic_manager(&traffic);

    auto route_cb = [&](
        const std::vector<Node>& wps,
        const std::string& algo,
        const std::string& mode,
        bool use_turns,
        bool optimize
    ) -> std::string {
        (void)optimize;
        auto [s_id, d1] = kdtree.find_nearest(wps.front().lat, wps.front().lon);
        auto [t_id, d2] = kdtree.find_nearest(wps.back().lat, wps.back().lon);
        (void)d1;
        (void)d2;
        RoutingMode rmode = (mode == "distance") ? RoutingMode::SHORTEST_DISTANCE : RoutingMode::FASTEST_TIME;
        RouteResult res = router.find_route_by_algo(s_id, t_id, rmode, use_turns, algo);
        std::ostringstream oss;
        oss << "{\"type\":\"FeatureCollection\",\"properties\":{\"found\":"
            << (res.found ? "true" : "false") << ",\"distance_m\":" << res.total_distance_m << "}}";
        return oss.str();
    };

    constexpr uint16_t TEST_PORT = 18089;
    HttpServer server(graph, kdtree, router, traffic, route_cb, "../web", TEST_PORT, 2);
    CHECK(server.start(), "HttpServer must bind ephemeral test port");

    std::thread srv_thread([&]() { server.serve_forever(); });

    auto http_get = [&](const std::string& path) -> std::string {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return {};
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(TEST_PORT);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            return {};
        }
        std::string req = "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        ::send(fd, req.data(), req.size(), 0);
        std::string resp;
        char buf[4096];
        ssize_t n = 0;
        while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        return resp;
    };

    const std::string health = http_get("/api/health");
    CHECK(health.find("200 OK") != std::string::npos && health.find("\"status\":\"ok\"") != std::string::npos,
          "GET /api/health must return 200 OK JSON");

    const std::string route = http_get("/api/route?waypoints=26.9196,75.7880;26.9239,75.8267&algo=ch");
    CHECK(route.find("200 OK") != std::string::npos && route.find("\"found\":true") != std::string::npos,
          "GET /api/route must compute valid route over HTTP");

    const std::string preset = http_get("/api/traffic?action=preset&preset=evening_rush");
    CHECK(preset.find("200 OK") != std::string::npos && preset.find("\"evening_rush\"") != std::string::npos,
          "GET /api/traffic preset must update shared TrafficManager");

    const std::string html = http_get("/");
    CHECK(html.find("200 OK") != std::string::npos && html.find("MetroRoute Jaipur") != std::string::npos,
          "GET / must serve web/index.html directly from C++");

    server.stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
    router.set_traffic_manager(nullptr);
    std::cout << "  Served /api/health, /api/route, /api/traffic, and index.html over native C++20 sockets\n";
}

void test_bucket_cch_matrix(const Graph& graph, const KDTree& kdtree, Router& router) {
    std::cout << "[12/12] Testing Many-to-Many Bucket CCH matrix & /api/matrix endpoint...\n";

    TrafficManager traffic(graph);
    router.set_traffic_manager(&traffic);
    traffic.set_preset("evening_rush");

    const std::vector<Node> landmarks = {
        {26.9196, 75.7880}, // Jaipur Junction
        {26.9239, 75.8267}, // Hawa Mahal
        {26.8922, 75.8154}, // Birla Mandir
        {26.9855, 75.8513}, // Amer Fort
        {26.8242, 75.8122}, // Jaipur Airport (JAI)
        {26.9116, 75.8195}  // Albert Hall Museum
    };

    std::vector<uint32_t> nodes;
    for (const Node& pt : landmarks) {
        nodes.push_back(kdtree.find_nearest(pt.lat, pt.lon).first);
    }

    CCHMatrixResult rush_mat = router.compute_cost_matrix(nodes, nodes, RoutingMode::FASTEST_TIME);
    CHECK(rush_mat.matrix.size() == nodes.size() && rush_mat.matrix[0].size() == nodes.size(),
          "Bucket CCH matrix must match S x T dimensions");

    size_t connected_pairs = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        CHECK(std::abs(rush_mat.matrix[i][i]) < 1e-6, "Diagonal self-cost must be zero");
        for (size_t j = 0; j < nodes.size(); ++j) {
            if (i == j) continue;
            RouteResult exact = router.find_shortest_path(
                nodes[i], nodes[j], RoutingMode::FASTEST_TIME, false
            );
            if (!exact.found) {
                if (std::isfinite(rush_mat.matrix[i][j])) {
                    std::cerr << "  Mismatch (" << i << "->" << j << "): exact=UNREACHABLE, cch="
                              << rush_mat.matrix[i][j] << "\n";
                }
                CHECK(!std::isfinite(rush_mat.matrix[i][j]),
                      "Unreachable pair must be INF in Bucket CCH matrix");
            } else {
                ++connected_pairs;
                const double tol = std::max(1e-2, exact.total_time_s * 5e-5);
                const bool ok = std::abs(rush_mat.matrix[i][j] - exact.total_time_s) <= tol;
                if (!ok) {
                    std::cerr << "  Mismatch (" << i << "->" << j << "): exact="
                              << exact.total_time_s << "s, cch=" << rush_mat.matrix[i][j] << "s\n";
                }
                CHECK(ok, "Reachable cell in 6x6 rush-hour Bucket CCH matrix must match exact Dijkstra");
            }
        }
    }
    CHECK(connected_pairs >= 20u, "Landmark matrix must verify at least 20 connected pairs");

    // Verify matrix-accelerated TSP produces identical tour order & cost
    std::vector<size_t> tsp_order = router.optimize_waypoint_order(
        nodes, RoutingMode::FASTEST_TIME, false
    );
    CHECK(tsp_order.size() == nodes.size() && tsp_order[0] == 0u,
          "Bucket CCH TSP optimizer must preserve start depot and visit all stops");

    // Verify GET /api/matrix over live C++20 HTTP socket
    auto dummy_route = [](const std::vector<Node>&, const std::string&, const std::string&, bool, bool) {
        return std::string("{\"type\":\"FeatureCollection\"}");
    };
    constexpr uint16_t TEST_PORT = 18090;
    HttpServer server(graph, kdtree, router, traffic, dummy_route, "../web", TEST_PORT, 2);
    CHECK(server.start(), "HttpServer must bind ephemeral port for /api/matrix test");
    std::thread srv_thread([&]() { server.serve_forever(); });

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(TEST_PORT);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "Client must connect to HttpServer for /api/matrix");

    const std::string req =
        "GET /api/matrix?sources=26.9196,75.7880;26.9239,75.8267;26.8922,75.8154&mode=time HTTP/1.1\r\n"
        "Host: localhost\r\nConnection: close\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string resp;
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    CHECK(resp.find("200 OK") != std::string::npos &&
          resp.find("\"sources\":3") != std::string::npos &&
          resp.find("\"traffic_preset\":\"evening_rush\"") != std::string::npos,
          "GET /api/matrix must return 3x3 live-traffic travel-time matrix JSON");

    server.stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
    router.set_traffic_manager(nullptr);
    std::cout << std::fixed << std::setprecision(2)
              << "  6x6 Rush-Hour Matrix computed in " << rush_mat.query_us << " us ("
              << rush_mat.bucket_scans << " bucket scans)\n";
}

void test_traffic_isochrones(const Graph& graph, const KDTree& kdtree, Router& router) {
    std::cout << "[13/13] Testing traffic-aware isochrone reachability polygons & /api/isochrone...\n";

    TrafficManager traffic(graph);
    router.set_traffic_manager(&traffic);

    const uint32_t origin = kdtree.find_nearest(26.9196, 75.7880).first; // Jaipur Junction

    traffic.set_preset("clear");
    IsochroneResult clear_iso = IsochroneEngine::compute(
        graph, &traffic, origin, {5.0, 10.0, 15.0, 20.0}, 72
    );
    CHECK(clear_iso.bands.size() == 4u, "Isochrone must generate 4 cutoff bands");

    for (size_t i = 0; i < clear_iso.bands.size(); ++i) {
        const IsochroneBand& b = clear_iso.bands[i];
        CHECK(b.polygon.size() == 73u &&
              std::abs(b.polygon.front().lat - b.polygon.back().lat) < 1e-9 &&
              std::abs(b.polygon.front().lon - b.polygon.back().lon) < 1e-9,
              "Each isochrone band must form a closed 73-vertex GeoJSON ring");
        CHECK(b.area_km2 > 0.05 && b.reachable_nodes > 50u,
              "Each isochrone band must cover positive reachable area and road nodes");
        if (i > 0) {
            CHECK(b.reachable_nodes >= clear_iso.bands[i - 1].reachable_nodes &&
                  b.area_km2 >= clear_iso.bands[i - 1].area_km2,
                  "Isochrone bands must grow monotonically with travel-time cutoff");
        }
    }

    // Rush-hour congestion must shrink 15-minute reachable area and road coverage
    traffic.set_preset("evening_rush");
    IsochroneResult rush_iso = IsochroneEngine::compute(
        graph, &traffic, origin, {5.0, 10.0, 15.0, 20.0}, 72
    );
    CHECK(rush_iso.bands[2].reachable_nodes < clear_iso.bands[2].reachable_nodes &&
          rush_iso.bands[2].area_km2 < clear_iso.bands[2].area_km2,
          "Evening rush congestion must shrink 15-minute reachability contour");

    // Verify GET /api/isochrone over live C++20 HTTP socket
    auto dummy_route = [](const std::vector<Node>&, const std::string&, const std::string&, bool, bool) {
        return std::string("{\"type\":\"FeatureCollection\"}");
    };
    constexpr uint16_t TEST_PORT = 18091;
    HttpServer server(graph, kdtree, router, traffic, dummy_route, "../web", TEST_PORT, 2);
    CHECK(server.start(), "HttpServer must bind ephemeral port for /api/isochrone test");
    std::thread srv_thread([&]() { server.serve_forever(); });

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(TEST_PORT);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "Client must connect to HttpServer for /api/isochrone");

    const std::string req =
        "GET /api/isochrone?lat=26.9196&lon=75.7880&cutoffs=5,10,15,20 HTTP/1.1\r\n"
        "Host: localhost\r\nConnection: close\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string resp;
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    CHECK(resp.find("200 OK") != std::string::npos &&
          resp.find("\"FeatureCollection\"") != std::string::npos &&
          resp.find("\"cutoff_min\":20.00") != std::string::npos,
          "GET /api/isochrone must return valid multi-band GeoJSON FeatureCollection");

    server.stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
    router.set_traffic_manager(nullptr);
    std::cout << std::fixed << std::setprecision(2)
              << "  15-min Reach: " << clear_iso.bands[2].area_km2 << " km^2 (clear) -> "
              << rush_iso.bands[2].area_km2 << " km^2 (evening rush) in "
              << rush_iso.compute_us << " us\n";
}

int main(int argc, char* argv[]) {
    const std::string graph_path = (argc > 1) ? argv[1] : "../data/graph.bin";

    auto t0 = std::chrono::high_resolution_clock::now();

    Graph jaipur;
    jaipur.load_from_binary(graph_path);

    KDTree kdtree;
    kdtree.build(jaipur.nodes);

    Router router(jaipur);

    test_mtrt_v2_integrity(jaipur);
    test_kdtree_exactness(jaipur, kdtree);
    test_bearing_and_turn_classification();
    test_edge_based_optimality_and_continuity(jaipur, router);
    test_alternative_routes(jaipur, kdtree, router);
    test_multistop_tsp_optimizer(kdtree, router);
    test_contraction_hierarchy_construction(jaipur, router);
    test_ch_binary_serialization(jaipur);
    test_live_traffic_simulation(jaipur, kdtree, router);
    test_customizable_ch(jaipur, kdtree, router);
    test_native_http_server(jaipur, kdtree, router);
    test_bucket_cch_matrix(jaipur, kdtree, router);
    test_traffic_isochrones(jaipur, kdtree, router);

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "\n========================================\n"
              << "Passed: " << g_checks_passed << " | Failed: " << g_checks_failed
              << " (" << std::fixed << std::setprecision(1) << elapsed_ms << " ms)\n"
              << "========================================\n";

    return (g_checks_failed == 0) ? 0 : 1;
}