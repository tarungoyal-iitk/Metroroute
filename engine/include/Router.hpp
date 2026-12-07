#pragma once

#include "Graph.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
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
    double total_distance_m = 0.0;
    double total_time_s = 0.0;
    uint32_t nodes_explored = 0;
};

class Router {
private:
    const Graph& graph;

public:
    explicit Router(const Graph& g) : graph(g) {}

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

            if (u == end_node) {
                break;
            }

            const uint32_t edge_begin = graph.offsets[u];
            const uint32_t edge_end = graph.offsets[u + 1];

            for (uint32_t e = edge_begin; e < edge_end; ++e) {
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
            return {false, {}, 0.0, 0.0, explored};
        }

        std::vector<uint32_t> path;
        double total_distance_m = 0.0;
        double total_time_s = 0.0;

        uint32_t curr = end_node;
        while (curr != NONE) {
            path.push_back(curr);
            uint32_t prev = parent[curr];
            if (prev != NONE) {
                double best_weight = INF;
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
                            chosen_dist = edge.distance_m;
                            chosen_time = edge.travel_time_s;
                        }
                    }
                }

                total_distance_m += chosen_dist;
                total_time_s += chosen_time;
            }
            curr = prev;
        }

        std::reverse(path.begin(), path.end());
        return {true, std::move(path), total_distance_m, total_time_s, explored};
    }
};