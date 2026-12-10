#pragma once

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

    RouteResult reconstruct_path(
        uint32_t end_node,
        const std::vector<uint32_t>& parent,
        RoutingMode mode,
        uint32_t explored,
        std::vector<uint32_t>&& explored_nodes
    ) const {
        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<uint32_t> path;
        std::vector<uint32_t> path_edges;
        double total_distance_m = 0.0;
        double total_time_s = 0.0;

        uint32_t curr = end_node;
        while (curr != NONE) {
            path.push_back(curr);
            uint32_t prev = parent[curr];
            if (prev != NONE) {
                double best_weight = INF;
                uint32_t best_edge_idx = NONE;
                float chosen_dist = 0.0f;
                float chosen_time = 0.0f;

                for (uint32_t e = graph.offsets[prev]; e < graph.offsets[prev + 1]; ++e) {
                    const Edge& edge = graph.edges[e];
                    if (edge.target == curr) {
                        double w = (mode == RoutingMode::FASTEST_TIME)
                            ? static_cast<double>(edge.travel_time_s)
                            : static_cast<double>(edge.distance_m);
                        if (w < best_weight) {
                            best_weight = w;
                            best_edge_idx = e;
                            chosen_dist = edge.distance_m;
                            chosen_time = edge.travel_time_s;
                        }
                    }
                }

                if (best_edge_idx != NONE) {
                    path_edges.push_back(best_edge_idx);
                }
                total_distance_m += chosen_dist;
                total_time_s += chosen_time;
            }
            curr = prev;
        }

        std::reverse(path.begin(), path.end());
        std::reverse(path_edges.begin(), path_edges.end());
        return {
            true,
            std::move(path),
            std::move(path_edges),
            total_distance_m,
            total_time_s,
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
        RoutingMode mode = RoutingMode::FASTEST_TIME
    ) const {
        const size_t n = graph.nodes.size();
        if (start_node >= n || end_node >= n) {
            return {};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> dist(n, INF);
        std::vector<uint32_t> parent(n, NONE);
        std::vector<uint32_t> explored_nodes;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        dist[start_node] = 0.0;
        pq.push({0.0, start_node});

        uint32_t explored = 0;

        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();

            if (d > dist[u]) {
                continue;
            }

            ++explored;
            explored_nodes.push_back(u);

            if (u == end_node) {
                break;
            }

            for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                const Edge& edge = graph.edges[e];
                const double weight = (mode == RoutingMode::FASTEST_TIME)
                    ? static_cast<double>(edge.travel_time_s)
                    : static_cast<double>(edge.distance_m);

                const double next_dist = d + weight;
                if (next_dist < dist[edge.target]) {
                    dist[edge.target] = next_dist;
                    parent[edge.target] = u;
                    pq.push({next_dist, edge.target});
                }
            }
        }

        if (dist[end_node] == INF) {
            return {false, {}, {}, 0.0, 0.0, explored, std::move(explored_nodes)};
        }

        return reconstruct_path(end_node, parent, mode, explored, std::move(explored_nodes));
    }

    RouteResult find_shortest_path_astar(
        uint32_t start_node,
        uint32_t end_node,
        RoutingMode mode = RoutingMode::FASTEST_TIME
    ) const {
        const size_t n = graph.nodes.size();
        if (start_node >= n || end_node >= n) {
            return {};
        }

        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

        std::vector<double> g_score(n, INF);
        std::vector<uint32_t> parent(n, NONE);
        std::vector<uint8_t> closed(n, 0);
        std::vector<uint32_t> explored_nodes;

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        g_score[start_node] = 0.0;
        pq.push({heuristic(start_node, end_node, mode), start_node});

        uint32_t explored = 0;

        while (!pq.empty()) {
            auto [f, u] = pq.top();
            pq.pop();

            if (closed[u]) {
                continue;
            }

            closed[u] = 1;
            ++explored;
            explored_nodes.push_back(u);

            if (u == end_node) {
                break;
            }

            const double g_u = g_score[u];

            for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                const Edge& edge = graph.edges[e];
                if (closed[edge.target]) {
                    continue;
                }

                const double weight = (mode == RoutingMode::FASTEST_TIME)
                    ? static_cast<double>(edge.travel_time_s)
                    : static_cast<double>(edge.distance_m);

                const double tentative_g = g_u + weight;
                if (tentative_g < g_score[edge.target]) {
                    g_score[edge.target] = tentative_g;
                    parent[edge.target] = u;
                    const double f_target = tentative_g + heuristic(edge.target, end_node, mode);
                    pq.push({f_target, edge.target});
                }
            }
        }

        if (g_score[end_node] == INF) {
            return {false, {}, {}, 0.0, 0.0, explored, std::move(explored_nodes)};
        }

        return reconstruct_path(end_node, parent, mode, explored, std::move(explored_nodes));
    }
};