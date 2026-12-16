#pragma once

#include "Directions.hpp"
#include "Graph.hpp"
#include "ContractionHierarchy.hpp"
#include "TrafficManager.hpp"
#include "CustomizableCH.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <numbers>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

enum class RoutingMode {
    FASTEST_TIME,
    SHORTEST_DISTANCE
};

enum class HeuristicType {
    NONE,
    HAVERSINE,
    ALT
};

struct RouteResult {
    bool found = false;
    std::vector<uint32_t> path;
    std::vector<uint32_t> path_edges;
    double total_distance_m = 0.0;
    double total_time_s = 0.0;
    double total_turn_penalty_s = 0.0;
    double traffic_delay_s = 0.0;
    uint32_t nodes_explored = 0;
    std::vector<uint32_t> explored_nodes;
    std::vector<uint32_t> explored_nodes_backward;
};

class Router {
private:
    struct LandmarkTable {
        std::vector<uint32_t> landmark_ids;
        std::vector<std::vector<float>> from_landmark;
        std::vector<std::vector<float>> to_landmark;
    };

    static constexpr size_t NUM_LANDMARKS = 16;

    const Graph& graph;
    double max_speed_mps = 33.33;
    double landmark_build_ms = 0.0;

    LandmarkTable landmarks_time;
    LandmarkTable landmarks_dist;
    CHArchive ch_archive;
    ContractionHierarchy ch_time;
    ContractionHierarchy ch_dist;
    mutable CustomizableCH cch;
    mutable std::mutex cch_mtx;
    mutable uint64_t customized_traffic_version = std::numeric_limits<uint64_t>::max();
    mutable RoutingMode customized_mode = RoutingMode::FASTEST_TIME;

    static double haversine_meters(const Node& a, const Node& b) {
        constexpr double EARTH_RADIUS_M = 6371000.0;
        constexpr double DEG_TO_RAD = std::numbers::pi / 180.0;

        const double lat1 = a.lat * DEG_TO_RAD;
        const double lat2 = b.lat * DEG_TO_RAD;
        const double dlat = (b.lat - a.lat) * DEG_TO_RAD;
        const double dlon = (b.lon - a.lon) * DEG_TO_RAD;

        const double sin_dlat = std::sin(dlat * 0.5);
        const double sin_dlon = std::sin(dlon * 0.5);

        const double h = sin_dlat * sin_dlat +
                         std::cos(lat1) * std::cos(lat2) * sin_dlon * sin_dlon;

        return 2.0 * EARTH_RADIUS_M * std::asin(std::min(1.0, std::sqrt(h)));
    }

    double haversine_heuristic(uint32_t u, uint32_t goal, RoutingMode mode) const {
        const double dist_m = haversine_meters(graph.nodes[u], graph.nodes[goal]);
        if (mode == RoutingMode::FASTEST_TIME) {
            return dist_m / max_speed_mps;
        }
        return dist_m;
    }

    double alt_heuristic(uint32_t u, uint32_t goal, RoutingMode mode) const {
        double best = haversine_heuristic(u, goal, mode);
        const LandmarkTable& table = (mode == RoutingMode::FASTEST_TIME)
            ? landmarks_time
            : landmarks_dist;

        const size_t k_count = table.landmark_ids.size();
        for (size_t k = 0; k < k_count; ++k) {
            const float d_u_L = table.to_landmark[k][u];
            const float d_t_L = table.to_landmark[k][goal];
            if (std::isfinite(d_u_L) && std::isfinite(d_t_L)) {
                const double lb1 = static_cast<double>(d_u_L) - static_cast<double>(d_t_L);
                if (lb1 > best) {
                    best = lb1;
                }
            }

            const float d_L_t = table.from_landmark[k][goal];
            const float d_L_u = table.from_landmark[k][u];
            if (std::isfinite(d_L_t) && std::isfinite(d_L_u)) {
                const double lb2 = static_cast<double>(d_L_t) - static_cast<double>(d_L_u);
                if (lb2 > best) {
                    best = lb2;
                }
            }
        }
        return best;
    }

    double eval_heuristic(
        uint32_t u,
        uint32_t goal,
        RoutingMode mode,
        HeuristicType h_type
    ) const {
        if (h_type == HeuristicType::ALT) {
            return alt_heuristic(u, goal, mode);
        }
        if (h_type == HeuristicType::HAVERSINE) {
            return haversine_heuristic(u, goal, mode);
        }
        return 0.0;
    }

    std::vector<float> run_node_dijkstra(
        uint32_t source,
        bool reverse_graph,
        RoutingMode mode
    ) const {
        const size_t n = graph.nodes.size();
        constexpr float INF_F = std::numeric_limits<float>::infinity();
        std::vector<float> dist(n, INF_F);
        if (source >= n) {
            return dist;
        }

        using State = std::pair<float, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        dist[source] = 0.0f;
        pq.push({0.0f, source});

        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u]) {
                continue;
            }

            if (!reverse_graph) {
                for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                    const Edge& edge = graph.edges[e];
                    const float w = (mode == RoutingMode::FASTEST_TIME)
                        ? edge.travel_time_s
                        : edge.distance_m;
                    const float nd = d + w;
                    if (nd < dist[edge.target]) {
                        dist[edge.target] = nd;
                        pq.push({nd, edge.target});
                    }
                }
            } else {
                for (uint32_t idx = graph.rev_offsets[u]; idx < graph.rev_offsets[u + 1]; ++idx) {
                    const uint32_t e = graph.rev_edges[idx];
                    const Edge& edge = graph.edges[e];
                    const uint32_t prev_u = graph.edge_sources[e];
                    const float w = (mode == RoutingMode::FASTEST_TIME)
                        ? edge.travel_time_s
                        : edge.distance_m;
                    const float nd = d + w;
                    if (nd < dist[prev_u]) {
                        dist[prev_u] = nd;
                        pq.push({nd, prev_u});
                    }
                }
            }
        }
        return dist;
    }

    uint32_t find_central_seed_node() const {
        const size_t n = graph.nodes.size();
        if (n == 0) {
            return 0;
        }
        double sum_lat = 0.0;
        double sum_lon = 0.0;
        for (const Node& node : graph.nodes) {
            sum_lat += node.lat;
            sum_lon += node.lon;
        }
        const Node center{sum_lat / static_cast<double>(n), sum_lon / static_cast<double>(n)};
        uint32_t best_id = 0;
        double best_d = std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
            if (graph.offsets[i] == graph.offsets[i + 1]) {
                continue;
            }
            const double d = haversine_meters(center, graph.nodes[i]);
            if (d < best_d) {
                best_d = d;
                best_id = i;
            }
        }
        return best_id;
    }

    void precompute_landmarks_for_mode(RoutingMode mode, LandmarkTable& table) const {
        const size_t n = graph.nodes.size();
        if (n == 0) {
            return;
        }

        constexpr float INF_F = std::numeric_limits<float>::infinity();
        const uint32_t seed = find_central_seed_node();
        std::vector<float> seed_dist = run_node_dijkstra(seed, false, mode);

        uint32_t curr_landmark = seed;
        float max_seed_d = -1.0f;
        for (uint32_t v = 0; v < static_cast<uint32_t>(n); ++v) {
            if (std::isfinite(seed_dist[v]) && seed_dist[v] > max_seed_d) {
                max_seed_d = seed_dist[v];
                curr_landmark = v;
            }
        }

        std::vector<float> min_pair_dist(n, INF_F);
        std::vector<uint8_t> chosen(n, 0);

        for (size_t k = 0; k < NUM_LANDMARKS; ++k) {
            chosen[curr_landmark] = 1;
            table.landmark_ids.push_back(curr_landmark);

            std::vector<float> d_from = run_node_dijkstra(curr_landmark, false, mode);
            std::vector<float> d_to = run_node_dijkstra(curr_landmark, true, mode);

            uint32_t next_landmark = curr_landmark;
            float best_min_dist = -1.0f;

            for (uint32_t v = 0; v < static_cast<uint32_t>(n); ++v) {
                if (std::isfinite(d_from[v]) && std::isfinite(d_to[v])) {
                    const float round_trip = d_from[v] + d_to[v];
                    if (round_trip < min_pair_dist[v]) {
                        min_pair_dist[v] = round_trip;
                    }
                }
                if (!chosen[v] && std::isfinite(min_pair_dist[v]) && min_pair_dist[v] > best_min_dist) {
                    best_min_dist = min_pair_dist[v];
                    next_landmark = v;
                }
            }

            table.from_landmark.push_back(std::move(d_from));
            table.to_landmark.push_back(std::move(d_to));

            if (best_min_dist <= 0.0f || chosen[next_landmark]) {
                break;
            }
            curr_landmark = next_landmark;
        }
    }

    double turn_penalty_seconds(
        uint32_t prev_u,
        uint32_t curr_edge_idx,
        uint32_t next_edge_idx
    ) const {
        const Edge& in_edge = graph.edges[curr_edge_idx];
        const Edge& out_edge = graph.edges[next_edge_idx];
        const uint32_t via_node = in_edge.target;

        if (out_edge.target == prev_u) {
            return 45.0;
        }

        const double in_b = edge_bearing(graph, prev_u, in_edge, false);
        const double out_b = edge_bearing(graph, via_node, out_edge, true);

        double diff = out_b - in_b;
        while (diff > 180.0) diff -= 360.0;
        while (diff < -180.0) diff += 360.0;

        const double abs_diff = std::abs(diff);
        if (abs_diff <= 22.0) {
            return 0.0;
        }
        if (abs_diff > 155.0) {
            return 45.0;
        }
        if (diff > 0.0) {
            return (abs_diff < 45.0) ? 4.0 : 12.0;
        } else {
            return (abs_diff < 45.0) ? 2.0 : 5.0;
        }
    }

    RouteResult build_result_from_edges(
        uint32_t start_node,
        std::vector<uint32_t>&& path_edges,
        RoutingMode mode,
        bool use_turn_penalties,
        uint32_t explored,
        std::vector<uint32_t>&& explored_fwd,
        std::vector<uint32_t>&& explored_bwd
    ) const {
        std::vector<uint32_t> path;
        path.reserve(path_edges.size() + 1);
        path.push_back(start_node);

   double total_distance_m = 0.0;
   double total_time_s = 0.0;
   double total_penalty_s = 0.0;
   double total_traffic_delay_s = 0.0;

   for (size_t i = 0; i < path_edges.size(); ++i) {
       const uint32_t e_idx = path_edges[i];
       const Edge& edge = graph.edges[e_idx];
       path.push_back(edge.target);

       const double base_t = static_cast<double>(edge.travel_time_s);
       const double t_mult = (traffic_mgr != nullptr)
           ? static_cast<double>(traffic_mgr->multiplier(e_idx))
           : 1.0;
       const double eff_t = base_t * t_mult;

       total_distance_m += edge.distance_m;
       total_time_s += eff_t;
       total_traffic_delay_s += (eff_t - base_t);

       if (i > 0 && use_turn_penalties && mode == RoutingMode::FASTEST_TIME) {
           const uint32_t prev_e = path_edges[i - 1];
           const uint32_t prev_u = graph.edge_sources[prev_e];
           const double pen = turn_penalty_seconds(prev_u, prev_e, e_idx);
           total_penalty_s += pen;
           total_time_s += pen;
       }
   }

   return {
       true,
       std::move(path),
       std::move(path_edges),
       total_distance_m,
       total_time_s,
       total_penalty_s,
       total_traffic_delay_s,
       explored,
       std::move(explored_fwd),
       std::move(explored_bwd)
   };
    }

    RouteResult run_edge_search(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode,
        bool use_turn_penalties,
        HeuristicType h_type,
        const std::vector<float>& edge_multiplier
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 0.0, 1, {start_node}, {}};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> g_score(m, INF);
        std::vector<uint32_t> parent_edge(m, NONE);
        std::vector<uint8_t> closed(m, 0);
        std::vector<uint32_t> explored_nodes;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        const bool has_multipliers = !edge_multiplier.empty();

        for (uint32_t e = graph.offsets[start_node]; e < graph.offsets[start_node + 1]; ++e) {
            const Edge& edge = graph.edges[e];
            double w = edge_base_cost(e, mode);
            if (has_multipliers) {
                w *= static_cast<double>(edge_multiplier[e]);
            }
            g_score[e] = w;
            const double priority = w + eval_heuristic(edge.target, end_node, mode, h_type);
            pq.push({priority, e});
        }

        uint32_t explored = 0;
        uint32_t goal_edge = NONE;

        while (!pq.empty()) {
            auto [priority, curr_e] = pq.top();
            pq.pop();

            if (closed[curr_e]) {
                continue;
            }

            closed[curr_e] = 1;
            ++explored;

            const Edge& in_edge = graph.edges[curr_e];
            const uint32_t u = in_edge.target;
            explored_nodes.push_back(u);

            if (u == end_node) {
                goal_edge = curr_e;
                break;
            }

            const double g_curr = g_score[curr_e];
            const uint32_t prev_u = graph.edge_sources[curr_e];

            for (uint32_t next_e = graph.offsets[u]; next_e < graph.offsets[u + 1]; ++next_e) {
                if (closed[next_e]) {
                    continue;
                }

                const Edge& out_edge = graph.edges[next_e];
                double w = edge_base_cost(static_cast<uint32_t>(&out_edge - graph.edges.data()), mode);

                if (use_turn_penalties && mode == RoutingMode::FASTEST_TIME) {
                    w += turn_penalty_seconds(prev_u, curr_e, next_e);
                }

                if (has_multipliers) {
                    w *= static_cast<double>(edge_multiplier[next_e]);
                }

                const double tentative_g = g_curr + w;
                if (tentative_g < g_score[next_e]) {
                    g_score[next_e] = tentative_g;
                    parent_edge[next_e] = curr_e;
                    const double next_priority =
                        tentative_g + eval_heuristic(out_edge.target, end_node, mode, h_type);
                    pq.push({next_priority, next_e});
                }
            }
        }

        if (goal_edge == NONE) {
           return {false, {}, {}, 0.0, 0.0, 0.0, 0.0, explored, std::move(explored_nodes), {}};
        }

        std::vector<uint32_t> path_edges;
        uint32_t curr_e = goal_edge;
        while (curr_e != NONE) {
            path_edges.push_back(curr_e);
            curr_e = parent_edge[curr_e];
        }
        std::reverse(path_edges.begin(), path_edges.end());

        return build_result_from_edges(
            start_node,
            std::move(path_edges),
            mode,
            use_turn_penalties,
            explored,
            std::move(explored_nodes),
            {}
        );
    }

    RouteResult run_bidir_edge_search(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode,
        bool use_turn_penalties,
        HeuristicType h_type,
        const std::vector<float>& edge_multiplier
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 0.0, 1, {start_node}, {}};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> g_f(m, INF);
        std::vector<double> g_b(m, INF);
        std::vector<uint32_t> parent_f(m, NONE);
        std::vector<uint32_t> parent_b(m, NONE);
        std::vector<uint8_t> closed_f(m, 0);
        std::vector<uint8_t> closed_b(m, 0);

        std::vector<uint32_t> explored_fwd;
        std::vector<uint32_t> explored_bwd;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_f;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_b;

        const bool has_multipliers = !edge_multiplier.empty();
        const bool use_potential = (h_type != HeuristicType::NONE);

        auto base_edge_cost = [&](uint32_t e) -> double {
            double w = (mode == RoutingMode::FASTEST_TIME)
                ? static_cast<double>(edge_base_cost(e, mode))
                : static_cast<double>(edge_base_cost(e, mode));
            if (has_multipliers) {
                w *= static_cast<double>(edge_multiplier[e]);
            }
            return w;
        };

        auto pot_f = [&](uint32_t v) -> double {
            if (!use_potential) {
                return 0.0;
            }
            return 0.5 * (eval_heuristic(v, end_node, mode, h_type) -
                          eval_heuristic(start_node, v, mode, h_type));
        };

        auto pot_b = [&](uint32_t u) -> double {
            return -pot_f(u);
        };

        double best_mu = INF;
        uint32_t meet_edge = NONE;

        auto try_update_meeting = [&](uint32_t e) {
            if (g_f[e] < INF && g_b[e] < INF) {
                const double total = g_f[e] + g_b[e] - base_edge_cost(e);
                if (total < best_mu) {
                    best_mu = total;
                    meet_edge = e;
                }
            }
        };

        for (uint32_t e = graph.offsets[start_node]; e < graph.offsets[start_node + 1]; ++e) {
            const double w = base_edge_cost(e);
            g_f[e] = w;
            pq_f.push({w + pot_f(graph.edges[e].target), e});
            try_update_meeting(e);
        }

        for (uint32_t idx = graph.rev_offsets[end_node]; idx < graph.rev_offsets[end_node + 1]; ++idx) {
            const uint32_t e = graph.rev_edges[idx];
            const double w = base_edge_cost(e);
            g_b[e] = w;
            pq_b.push({w + pot_b(graph.edge_sources[e]), e});
            try_update_meeting(e);
        }

        uint32_t explored = 0;

        while (!pq_f.empty() && !pq_b.empty()) {
            if (best_mu < INF && (pq_f.top().first + pq_b.top().first >= best_mu)) {
                break;
            }

            if (pq_f.size() <= pq_b.size()) {
                auto [prio, curr_e] = pq_f.top();
                pq_f.pop();
                if (closed_f[curr_e]) {
                    continue;
                }
                closed_f[curr_e] = 1;
                ++explored;

                const uint32_t u = graph.edges[curr_e].target;
                const uint32_t prev_u = graph.edge_sources[curr_e];
                explored_fwd.push_back(u);

                const double g_curr = g_f[curr_e];
                for (uint32_t next_e = graph.offsets[u]; next_e < graph.offsets[u + 1]; ++next_e) {
                    if (closed_f[next_e]) {
                        continue;
                    }
                    double w = base_edge_cost(next_e);
                    if (use_turn_penalties && mode == RoutingMode::FASTEST_TIME) {
                        w += turn_penalty_seconds(prev_u, curr_e, next_e);
                    }
                    const double tentative_g = g_curr + w;
                    if (tentative_g < g_f[next_e]) {
                        g_f[next_e] = tentative_g;
                        parent_f[next_e] = curr_e;
                        pq_f.push({tentative_g + pot_f(graph.edges[next_e].target), next_e});
                        try_update_meeting(next_e);
                    }
                }
            } else {
                auto [prio, curr_e] = pq_b.top();
                pq_b.pop();
                if (closed_b[curr_e]) {
                    continue;
                }
                closed_b[curr_e] = 1;
                ++explored;

                const uint32_t u = graph.edge_sources[curr_e];
                explored_bwd.push_back(u);

                const double g_curr = g_b[curr_e];
                for (uint32_t idx = graph.rev_offsets[u]; idx < graph.rev_offsets[u + 1]; ++idx) {
                    const uint32_t prev_e = graph.rev_edges[idx];
                    if (closed_b[prev_e]) {
                        continue;
                    }
                    const uint32_t prev_u = graph.edge_sources[prev_e];
                    double w = base_edge_cost(prev_e);
                    if (use_turn_penalties && mode == RoutingMode::FASTEST_TIME) {
                        w += turn_penalty_seconds(prev_u, prev_e, curr_e);
                    }
                    const double tentative_g = g_curr + w;
                    if (tentative_g < g_b[prev_e]) {
                        g_b[prev_e] = tentative_g;
                        parent_b[prev_e] = curr_e;
                        pq_b.push({tentative_g + pot_b(prev_u), prev_e});
                        try_update_meeting(prev_e);
                    }
                }
            }
        }

        if (meet_edge == NONE) {
            return {false, {}, {}, 0.0, 0.0, 0.0, 0.0, explored, std::move(explored_fwd), std::move(explored_bwd)};
        }

        std::vector<uint32_t> path_edges;
        uint32_t curr = meet_edge;
        while (curr != NONE) {
            path_edges.push_back(curr);
            curr = parent_f[curr];
        }
        std::reverse(path_edges.begin(), path_edges.end());

        curr = parent_b[meet_edge];
        while (curr != NONE) {
            path_edges.push_back(curr);
            curr = parent_b[curr];
        }

        return build_result_from_edges(
            start_node,
            std::move(path_edges),
            mode,
            use_turn_penalties,
            explored,
            std::move(explored_fwd),
            std::move(explored_bwd)
        );
    }

    RouteResult dispatch_single_search(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode,
        bool use_turn_penalties,
        const std::string& algo,
        const std::vector<float>& edge_multiplier
    ) const {
        if (algo == "bidir_alt") {
            return run_bidir_edge_search(
                start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, edge_multiplier
            );
        }
        if (algo == "alt") {
            return run_edge_search(
                start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, edge_multiplier
            );
        }
        if (algo == "bidir_astar") {
            return run_bidir_edge_search(
                start_node, end_node, mode, use_turn_penalties, HeuristicType::HAVERSINE, edge_multiplier
            );
        }
        if (algo == "bidir_dijkstra") {
            return run_bidir_edge_search(
                start_node, end_node, mode, use_turn_penalties, HeuristicType::NONE, edge_multiplier
            );
        }
        if (algo == "dijkstra") {
            return run_edge_search(
                start_node, end_node, mode, use_turn_penalties, HeuristicType::NONE, edge_multiplier
            );
        }
        if (algo == "cch") {
            if (!edge_multiplier.empty()) {
                return run_bidir_edge_search(
                    start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, edge_multiplier
                );
            }
            return find_shortest_path_cch(start_node, end_node, mode, use_turn_penalties);
        }
        if (algo == "ch") {
            if (!edge_multiplier.empty()) {
                return run_bidir_edge_search(
                    start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, edge_multiplier
                );
            }
            const bool traffic_active = (traffic_mgr != nullptr && traffic_mgr->is_active());
            if (traffic_active) {
                return find_shortest_path_cch(start_node, end_node, mode, use_turn_penalties);
            }
            return find_shortest_path_ch(start_node, end_node, mode, use_turn_penalties);
        }
        return run_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::HAVERSINE, edge_multiplier
        );
    }

    double distance_overlap_ratio(
        const RouteResult& candidate,
        const std::unordered_set<uint32_t>& existing_edges
    ) const {
        if (candidate.path_edges.empty() || candidate.total_distance_m <= 0.0) {
            return 1.0;
        }
        double shared_dist = 0.0;
        for (uint32_t e_idx : candidate.path_edges) {
            if (existing_edges.count(e_idx) > 0) {
                shared_dist += graph.edges[e_idx].distance_m;
            }
        }
        return shared_dist / candidate.total_distance_m;
    }

 const TrafficManager* traffic_mgr = nullptr;

 double edge_base_cost(uint32_t e, RoutingMode mode) const noexcept {
     const Edge& edge = graph.edges[e];
     if (mode == RoutingMode::FASTEST_TIME) {
         const double t_mult = (traffic_mgr != nullptr)
             ? static_cast<double>(traffic_mgr->multiplier(e))
             : 1.0;
         return static_cast<double>(edge.travel_time_s) * t_mult;
     }
     return static_cast<double>(edge.distance_m);
 }

 void ensure_cch_customized(RoutingMode mode) const {
        std::lock_guard<std::mutex> lock(cch_mtx);
        const uint64_t cur_ver = (traffic_mgr != nullptr) ? traffic_mgr->version() : 0;
        if (cur_ver != customized_traffic_version || mode != customized_mode) {
            cch.customize(graph, traffic_mgr, mode == RoutingMode::FASTEST_TIME);
            customized_traffic_version = cur_ver;
            customized_mode = mode;
        }
    }

public:
    explicit Router(
     const Graph& g,
     const std::string& ch_cache_path = "",
     bool force_rebuild_ch = false
 ) : graph(g) {
     double detected_max_speed = 0.0;

     for (const Edge& edge : graph.edges) {
         if (edge.travel_time_s > 0.0f && edge.distance_m > 0.0f) {
             double speed = static_cast<double>(edge.distance_m) /
                            static_cast<double>(edge.travel_time_s);
             if (speed > detected_max_speed) {
                 detected_max_speed = speed;
             }
         }
     }

     if (detected_max_speed > 0.0) max_speed_mps = detected_max_speed;

     auto t0 = std::chrono::high_resolution_clock::now();
     precompute_landmarks_for_mode(RoutingMode::FASTEST_TIME, landmarks_time);
     precompute_landmarks_for_mode(RoutingMode::SHORTEST_DISTANCE, landmarks_dist);
     auto t1 = std::chrono::high_resolution_clock::now();
     landmark_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

     bool loaded = false;
     if (!ch_cache_path.empty() && !force_rebuild_ch) {
         loaded = ch_archive.load_from_binary(ch_cache_path, graph, ch_time, ch_dist);
     }

     if (!loaded) {
         ch_time.build(graph, CHWeightMode::FASTEST_TIME);
         ch_dist.build(graph, CHWeightMode::SHORTEST_DISTANCE);
         if (!ch_cache_path.empty()) {
             CHArchive::save_to_binary(ch_cache_path, graph, ch_time, ch_dist);
         }
     }
     bool cch_loaded = false;
        std::string cch_cache_path;
        if (!ch_cache_path.empty()) {
            cch_cache_path = (ch_cache_path.size() >= 3 &&
                              ch_cache_path.substr(ch_cache_path.size() - 3) == ".ch")
                ? ch_cache_path.substr(0, ch_cache_path.size() - 3) + ".cch"
                : ch_cache_path + ".cch";
            if (!force_rebuild_ch) {
                cch_loaded = cch.load_topology_mmap(cch_cache_path, graph);
            }
        }
        if (!cch_loaded) {
            cch.build_topology(graph);
            if (!cch_cache_path.empty()) {
                cch.save_topology_binary(cch_cache_path);
            }
        }
        ensure_cch_customized(RoutingMode::FASTEST_TIME);
 }

 double get_ch_mmap_us() const noexcept {
     return ch_archive.get_mmap_load_us();
 }

 size_t get_ch_archive_bytes() const noexcept {
     return ch_archive.get_mapped_bytes();
 }
    void set_traffic_manager(const TrafficManager* tm) noexcept {
     traffic_mgr = tm;
 }
    const CHStats& get_ch_stats(RoutingMode mode = RoutingMode::FASTEST_TIME) const noexcept {
     return (mode == RoutingMode::FASTEST_TIME) ? ch_time.stats() : ch_dist.stats();
 }

 RouteResult find_shortest_path_ch(
     uint32_t start_node,
     uint32_t end_node,
     RoutingMode mode = RoutingMode::FASTEST_TIME,
     bool use_turn_penalties = true
 ) const {
     if (start_node >= graph.nodes.size() || end_node >= graph.nodes.size()) {
         return {};
     }
     if (start_node == end_node) {
       return {true, {start_node}, {}, 0.0, 0.0, 0.0, 0.0, 1, {start_node}, {}};
   }

   const ContractionHierarchy& ch = (mode == RoutingMode::FASTEST_TIME) ? ch_time : ch_dist;
   CHQueryResult q = ch.query(start_node, end_node, true);
   if (!q.found) {
       return {
           false, {}, {}, 0.0, 0.0, 0.0, 0.0,
           q.nodes_explored, std::move(q.explored_fwd), std::move(q.explored_bwd)
       };
     }

     return build_result_from_edges(
         start_node,
         std::move(q.unpacked_edges),
         mode,
         use_turn_penalties,
         q.nodes_explored,
         std::move(q.explored_fwd),
         std::move(q.explored_bwd)
     );
 }
 const CCHStats& get_cch_stats() const noexcept {
     return cch.stats();
 }

 RouteResult find_shortest_path_cch(
     uint32_t start_node,
     uint32_t end_node,
     RoutingMode mode = RoutingMode::FASTEST_TIME,
     bool use_turn_penalties = true
 ) const {
     if (start_node >= graph.nodes.size() || end_node >= graph.nodes.size()) {
         return {};
     }
     if (start_node == end_node) {
         return {true, {start_node}, {}, 0.0, 0.0, 0.0, 0.0, 1, {start_node}, {}};
     }

     ensure_cch_customized(mode);
     CCHQueryResult q = cch.query(start_node, end_node, true);
     if (!q.found) {
         return {
             false, {}, {}, 0.0, 0.0, 0.0, 0.0,
             q.nodes_explored, std::move(q.explored_fwd), std::move(q.explored_bwd)
         };
     }

     return build_result_from_edges(
         start_node,
         std::move(q.unpacked_edges),
         mode,
         use_turn_penalties,
         q.nodes_explored,
         std::move(q.explored_fwd),
         std::move(q.explored_bwd)
     );
 }
    CCHMatrixResult compute_cost_matrix(
        const std::vector<uint32_t>& sources,
        const std::vector<uint32_t>& targets,
        RoutingMode mode = RoutingMode::FASTEST_TIME
    ) const {
        ensure_cch_customized(mode);
        return cch.compute_distance_matrix(sources, targets, false);
    }

    double get_landmark_build_ms() const {
        return landmark_build_ms;
    }

    const std::vector<uint32_t>& get_landmark_nodes() const {
        return landmarks_time.landmark_ids;
    }

    RouteResult find_shortest_path(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::NONE, empty_mult
        );
    }

    RouteResult find_shortest_path_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::HAVERSINE, empty_mult
        );
    }

    RouteResult find_shortest_path_alt(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, empty_mult
        );
    }

    RouteResult find_shortest_path_bidir_dijkstra(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_bidir_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::NONE, empty_mult
        );
    }

    RouteResult find_shortest_path_bidir_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_bidir_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::HAVERSINE, empty_mult
        );
    }

    RouteResult find_shortest_path_bidir_alt(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_bidir_edge_search(
            start_node, end_node, mode, use_turn_penalties, HeuristicType::ALT, empty_mult
        );
    }

    RouteResult find_route_by_algo(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode,
        bool use_turn_penalties,
        const std::string& algo
    ) const {
        static const std::vector<float> empty_mult;
        return dispatch_single_search(start_node, end_node, mode, use_turn_penalties, algo, empty_mult);
    }

    std::vector<RouteResult> find_alternative_routes(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true,
        const std::string& algo = "ch",
        size_t max_routes = 3
    ) const {
        std::vector<RouteResult> results;
        static const std::vector<float> empty_mult;

        RouteResult primary = dispatch_single_search(
            start_node, end_node, mode, use_turn_penalties, algo, empty_mult
        );
        if (!primary.found) {
            return results;
        }

        const double primary_cost = (mode == RoutingMode::FASTEST_TIME)
            ? primary.total_time_s
            : primary.total_distance_m;

        results.push_back(std::move(primary));
        if (max_routes <= 1 || results[0].path_edges.empty()) {
            return results;
        }

        std::vector<float> edge_multiplier(graph.edges.size(), 1.0f);
        std::vector<std::unordered_set<uint32_t>> accepted_edge_sets;
        accepted_edge_sets.emplace_back(
            results[0].path_edges.begin(), results[0].path_edges.end()
        );

        constexpr float PENALTY_STEPS[] = {1.65f, 2.35f, 3.25f, 4.50f};

        for (float factor : PENALTY_STEPS) {
            if (results.size() >= max_routes) {
                break;
            }

            for (uint32_t e_idx : results.back().path_edges) {
                edge_multiplier[e_idx] = std::max(edge_multiplier[e_idx], factor);
            }

            RouteResult candidate = dispatch_single_search(
                start_node, end_node, mode, use_turn_penalties, algo, edge_multiplier
            );
            if (!candidate.found) {
                continue;
            }

            const double cand_cost = (mode == RoutingMode::FASTEST_TIME)
                ? candidate.total_time_s
                : candidate.total_distance_m;

            if (primary_cost > 0.0 && cand_cost > primary_cost * 1.45) {
                break;
            }

            bool is_distinct = true;
            for (const auto& edge_set : accepted_edge_sets) {
                if (distance_overlap_ratio(candidate, edge_set) > 0.78) {
                    is_distinct = false;
                    break;
                }
            }

            if (is_distinct) {
                accepted_edge_sets.emplace_back(
                    candidate.path_edges.begin(), candidate.path_edges.end()
                );
                results.push_back(std::move(candidate));
            }
        }

        return results;
    }

    std::vector<size_t> optimize_waypoint_order(
        const std::vector<uint32_t>& waypoint_nodes,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        const size_t k = waypoint_nodes.size();
        std::vector<size_t> identity(k);
        std::iota(identity.begin(), identity.end(), 0);
        if (k <= 2) {
            return identity;
        }

        constexpr double UNREACHABLE = 1e15;
        std::vector<std::vector<double>> cost(k, std::vector<double>(k, UNREACHABLE));

        if (!use_turn_penalties) {
            CCHMatrixResult mat = compute_cost_matrix(waypoint_nodes, waypoint_nodes, mode);
            for (size_t i = 0; i < k; ++i) {
                for (size_t j = 0; j < k; ++j) {
                    if (i == j) {
                        cost[i][j] = 0.0;
                    } else if (std::isfinite(mat.matrix[i][j])) {
                        cost[i][j] = mat.matrix[i][j];
                    }
                }
            }
        } else {
            for (size_t i = 0; i < k; ++i) {
                cost[i][i] = 0.0;
                for (size_t j = 0; j < k; ++j) {
                    if (i == j) {
                       continue;
                    }
                    RouteResult leg = find_shortest_path_bidir_alt(
                        waypoint_nodes[i], waypoint_nodes[j], mode, use_turn_penalties
                    );
                    if (leg.found) {
                        cost[i][j] = (mode == RoutingMode::FASTEST_TIME)
                            ? leg.total_time_s
                            : leg.total_distance_m;
                    }
                }
            }
        }

        auto tour_cost = [&](const std::vector<size_t>& ord) {
            double total = 0.0;
            for (size_t s = 0; s + 1 < ord.size(); ++s) {
                total += cost[ord[s]][ord[s + 1]];
            }
            return total;
        };

        std::vector<size_t> order;
        order.reserve(k);
        order.push_back(0);
        std::vector<uint8_t> visited(k, 0);
        visited[0] = 1;

        for (size_t step = 1; step < k; ++step) {
            size_t curr = order.back();
            size_t best_next = 0;
            double best_c = UNREACHABLE * 2.0;
            for (size_t cand = 1; cand < k; ++cand) {
                if (!visited[cand] && cost[curr][cand] < best_c) {
                    best_c = cost[curr][cand];
                    best_next = cand;
                }
            }
            visited[best_next] = 1;
            order.push_back(best_next);
        }

        double best_total = tour_cost(order);
        bool improved = true;

        while (improved) {
            improved = false;

            for (size_t i = 1; i + 1 < k; ++i) {
                for (size_t j = i + 1; j < k; ++j) {
                    std::vector<size_t> cand = order;
                    std::reverse(cand.begin() + static_cast<std::ptrdiff_t>(i),
                                 cand.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    double c = tour_cost(cand);
                    if (c + 1e-6 < best_total) {
                        order = std::move(cand);
                        best_total = c;
                        improved = true;
                    }
                }
            }

            for (size_t i = 1; i < k; ++i) {
                for (size_t j = 1; j < k; ++j) {
                    if (i == j) {
                        continue;
                    }
                    std::vector<size_t> cand = order;
                    size_t val = cand[i];
                    cand.erase(cand.begin() + static_cast<std::ptrdiff_t>(i));
                    cand.insert(cand.begin() + static_cast<std::ptrdiff_t>(j), val);
                    double c = tour_cost(cand);
                    if (c + 1e-6 < best_total) {
                        order = std::move(cand);
                        best_total = c;
                        improved = true;
                    }
                }
            }
        }

        return order;
    }
};