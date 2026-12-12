#pragma once

#include "Directions.hpp"
#include "Graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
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

struct RouteResult {
    bool found = false;
    std::vector<uint32_t> path;
    std::vector<uint32_t> path_edges;
    double total_distance_m = 0.0;
    double total_time_s = 0.0;
    double total_turn_penalty_s = 0.0;
    uint32_t nodes_explored = 0;
    std::vector<uint32_t> explored_nodes;
    std::vector<uint32_t> explored_nodes_backward;
};

class Router {
private:
    const Graph& graph;
    double max_speed_mps = 33.33;
    double max_edge_time_s = 60.0;
    double max_edge_dist_m = 1000.0;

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

    double heuristic(uint32_t u, uint32_t goal, RoutingMode mode) const {
        const double dist_m = haversine_meters(graph.nodes[u], graph.nodes[goal]);
        if (mode == RoutingMode::FASTEST_TIME) {
            return dist_m / max_speed_mps;
        }
        return dist_m;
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

        for (size_t i = 0; i < path_edges.size(); ++i) {
            const uint32_t e_idx = path_edges[i];
            const Edge& edge = graph.edges[e_idx];
            path.push_back(edge.target);

            total_distance_m += edge.distance_m;
            total_time_s += edge.travel_time_s;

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
        bool use_astar,
        const std::vector<float>& edge_multiplier
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 1, {start_node}, {}};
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
            double w = (mode == RoutingMode::FASTEST_TIME)
                ? static_cast<double>(edge.travel_time_s)
                : static_cast<double>(edge.distance_m);
            if (has_multipliers) {
                w *= static_cast<double>(edge_multiplier[e]);
            }
            g_score[e] = w;
            const double priority = use_astar ? (w + heuristic(edge.target, end_node, mode)) : w;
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
                double w = (mode == RoutingMode::FASTEST_TIME)
                    ? static_cast<double>(out_edge.travel_time_s)
                    : static_cast<double>(out_edge.distance_m);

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
                    const double next_priority = use_astar
                        ? (tentative_g + heuristic(out_edge.target, end_node, mode))
                        : tentative_g;
                    pq.push({next_priority, next_e});
                }
            }
        }

        if (goal_edge == NONE) {
            return {false, {}, {}, 0.0, 0.0, 0.0, explored, std::move(explored_nodes), {}};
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
        bool use_astar,
        const std::vector<float>& edge_multiplier
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 1, {start_node}, {}};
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

        auto base_edge_cost = [&](uint32_t e) -> double {
            const Edge& edge = graph.edges[e];
            double w = (mode == RoutingMode::FASTEST_TIME)
                ? static_cast<double>(edge.travel_time_s)
                : static_cast<double>(edge.distance_m);
            if (has_multipliers) {
                w *= static_cast<double>(edge_multiplier[e]);
            }
            return w;
        };

        auto pot_f = [&](uint32_t v) -> double {
            if (!use_astar) {
                return 0.0;
            }
            return 0.5 * (heuristic(v, end_node, mode) - heuristic(start_node, v, mode));
        };

        auto pot_b = [&](uint32_t u) -> double {
            return -pot_f(u);
        };

        double max_w = (mode == RoutingMode::FASTEST_TIME) ? max_edge_time_s : max_edge_dist_m;
        if (has_multipliers) {
            float max_mult = 1.0f;
            for (float mult : edge_multiplier) {
                if (mult > max_mult) {
                    max_mult = mult;
                }
            }
            max_w *= static_cast<double>(max_mult);
        }
        const double stop_slack = use_astar ? (2.0 * max_w) : max_w;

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
            if (best_mu < INF && (pq_f.top().first + pq_b.top().first >= best_mu + stop_slack)) {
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
            return {false, {}, {}, 0.0, 0.0, 0.0, explored, std::move(explored_fwd), std::move(explored_bwd)};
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
        if (algo == "bidir_astar") {
            return run_bidir_edge_search(start_node, end_node, mode, use_turn_penalties, true, edge_multiplier);
        }
        if (algo == "bidir_dijkstra") {
            return run_bidir_edge_search(start_node, end_node, mode, use_turn_penalties, false, edge_multiplier);
        }
        if (algo == "dijkstra") {
            return run_edge_search(start_node, end_node, mode, use_turn_penalties, false, edge_multiplier);
        }
        return run_edge_search(start_node, end_node, mode, use_turn_penalties, true, edge_multiplier);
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

public:
    explicit Router(const Graph& g) : graph(g) {
        double detected_max_speed = 0.0;
        double detected_max_time = 0.0;
        double detected_max_dist = 0.0;

        for (const Edge& edge : graph.edges) {
            if (edge.travel_time_s > detected_max_time) {
                detected_max_time = edge.travel_time_s;
            }
            if (edge.distance_m > detected_max_dist) {
                detected_max_dist = edge.distance_m;
            }
            if (edge.travel_time_s > 0.0f && edge.distance_m > 0.0f) {
                double speed = static_cast<double>(edge.distance_m) /
                               static_cast<double>(edge.travel_time_s);
                if (speed > detected_max_speed) {
                    detected_max_speed = speed;
                }
            }
        }

        if (detected_max_speed > 0.0) max_speed_mps = detected_max_speed;
        if (detected_max_time > 0.0) max_edge_time_s = detected_max_time;
        if (detected_max_dist > 0.0) max_edge_dist_m = detected_max_dist;
    }

    RouteResult find_shortest_path(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_edge_search(start_node, end_node, mode, use_turn_penalties, false, empty_mult);
    }

    RouteResult find_shortest_path_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_edge_search(start_node, end_node, mode, use_turn_penalties, true, empty_mult);
    }

    RouteResult find_shortest_path_bidir_dijkstra(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_bidir_edge_search(start_node, end_node, mode, use_turn_penalties, false, empty_mult);
    }

    RouteResult find_shortest_path_bidir_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        static const std::vector<float> empty_mult;
        return run_bidir_edge_search(start_node, end_node, mode, use_turn_penalties, true, empty_mult);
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
        const std::string& algo = "bidir_astar",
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

        for (size_t i = 0; i < k; ++i) {
            cost[i][i] = 0.0;
            for (size_t j = 0; j < k; ++j) {
                if (i == j) {
                    continue;
                }
                RouteResult leg = find_shortest_path_bidir_astar(
                    waypoint_nodes[i], waypoint_nodes[j], mode, use_turn_penalties
                );
                if (leg.found) {
                    cost[i][j] = (mode == RoutingMode::FASTEST_TIME)
                        ? leg.total_time_s
                        : leg.total_distance_m;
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