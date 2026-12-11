#pragma once

#include "Directions.hpp"
#include "Graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <queue>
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
};

class Router {
private:
    const Graph& graph;
    double max_speed_mps = 33.33;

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

    RouteResult reconstruct_edge_path(
        uint32_t start_node,
        uint32_t last_edge_idx,
        const std::vector<uint32_t>& parent_edge,
        RoutingMode mode,
        bool use_turn_penalties,
        uint32_t explored,
        std::vector<uint32_t>&& explored_nodes
    ) const {
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<uint32_t> path_edges;
        uint32_t curr_e = last_edge_idx;
        while (curr_e != NONE) {
            path_edges.push_back(curr_e);
            curr_e = parent_edge[curr_e];
        }
        std::reverse(path_edges.begin(), path_edges.end());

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
                const uint32_t prev_u = (i >= 2) ? graph.edges[path_edges[i - 2]].target : start_node;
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
            std::move(explored_nodes)
        };
    }

public:
    explicit Router(const Graph& g) : graph(g) {
        double detected_max = 0.0;
        for (const Edge& edge : graph.edges) {
            if (edge.travel_time_s > 0.0f && edge.distance_m > 0.0f) {
                double speed = static_cast<double>(edge.distance_m) /
                               static_cast<double>(edge.travel_time_s);
                if (speed > detected_max) {
                    detected_max = speed;
                }
            }
        }
        if (detected_max > 0.0) {
            max_speed_mps = detected_max;
        }
    }

    RouteResult find_shortest_path(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 1, {start_node}};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> g_score(m, INF);
        std::vector<uint32_t> parent_edge(m, NONE);
        std::vector<uint8_t> closed(m, 0);
        std::vector<uint32_t> explored_nodes;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        for (uint32_t e = graph.offsets[start_node]; e < graph.offsets[start_node + 1]; ++e) {
            const Edge& edge = graph.edges[e];
            const double w = (mode == RoutingMode::FASTEST_TIME)
                ? static_cast<double>(edge.travel_time_s)
                : static_cast<double>(edge.distance_m);
            g_score[e] = w;
            pq.push({w, e});
        }

        uint32_t explored = 0;
        uint32_t goal_edge = NONE;

        while (!pq.empty()) {
            auto [d, curr_e] = pq.top();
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

            const uint32_t prev_u = (parent_edge[curr_e] != NONE)
                ? graph.edges[parent_edge[curr_e]].target
                : start_node;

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

                const double next_d = d + w;
                if (next_d < g_score[next_e]) {
                    g_score[next_e] = next_d;
                    parent_edge[next_e] = curr_e;
                    pq.push({next_d, next_e});
                }
            }
        }

        if (goal_edge == NONE) {
            return {false, {}, {}, 0.0, 0.0, 0.0, explored, std::move(explored_nodes)};
        }

        return reconstruct_edge_path(
            start_node, goal_edge, parent_edge, mode, use_turn_penalties, explored, std::move(explored_nodes)
        );
    }

    RouteResult find_shortest_path_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME,
        bool use_turn_penalties = true
    ) const {
        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();
        if (start_node >= n || end_node >= n || m == 0) {
            return {};
        }
        if (start_node == end_node) {
            return {true, {start_node}, {}, 0.0, 0.0, 0.0, 1, {start_node}};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> g_score(m, INF);
        std::vector<uint32_t> parent_edge(m, NONE);
        std::vector<uint8_t> closed(m, 0);
        std::vector<uint32_t> explored_nodes;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        for (uint32_t e = graph.offsets[start_node]; e < graph.offsets[start_node + 1]; ++e) {
            const Edge& edge = graph.edges[e];
            const double w = (mode == RoutingMode::FASTEST_TIME)
                ? static_cast<double>(edge.travel_time_s)
                : static_cast<double>(edge.distance_m);
            g_score[e] = w;
            pq.push({w + heuristic(edge.target, end_node, mode), e});
        }

        uint32_t explored = 0;
        uint32_t goal_edge = NONE;

        while (!pq.empty()) {
            auto [f, curr_e] = pq.top();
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
            const uint32_t prev_u = (parent_edge[curr_e] != NONE)
                ? graph.edges[parent_edge[curr_e]].target
                : start_node;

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

                const double tentative_g = g_curr + w;
                if (tentative_g < g_score[next_e]) {
                    g_score[next_e] = tentative_g;
                    parent_edge[next_e] = curr_e;
                    pq.push({tentative_g + heuristic(out_edge.target, end_node, mode), next_e});
                }
            }
        }

        if (goal_edge == NONE) {
            return {false, {}, {}, 0.0, 0.0, 0.0, explored, std::move(explored_nodes)};
        }

        return reconstruct_edge_path(
            start_node, goal_edge, parent_edge, mode, use_turn_penalties, explored, std::move(explored_nodes)
        );
    }
};