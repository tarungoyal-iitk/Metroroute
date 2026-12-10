#pragma once

#include "Graph.hpp"
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

struct DirectionStep {
    std::string maneuver;
    std::string icon;
    std::string street;
    double distance_m = 0.0;
    double time_s = 0.0;
};

inline std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c == '"') {
            out += "\\\"";
        } else if (c == '\\') {
            out += "\\\\";
        } else if (static_cast<unsigned char>(c) >= 0x20) {
            out += c;
        }
    }
    return out;
}

inline double compute_bearing(const Node& a, const Node& b) {
    constexpr double DEG_TO_RAD = std::numbers::pi / 180.0;
    constexpr double RAD_TO_DEG = 180.0 / std::numbers::pi;

    const double lat1 = a.lat * DEG_TO_RAD;
    const double lat2 = b.lat * DEG_TO_RAD;
    const double dlon = (b.lon - a.lon) * DEG_TO_RAD;

    const double y = std::sin(dlon) * std::cos(lat2);
    const double x = std::cos(lat1) * std::sin(lat2) -
                     std::sin(lat1) * std::cos(lat2) * std::cos(dlon);

    double deg = std::atan2(y, x) * RAD_TO_DEG;
    if (deg < 0.0) {
        deg += 360.0;
    }
    return deg;
}

inline std::string cardinal_direction(double bearing) {
    static const char* dirs[] = {
        "north", "northeast", "east", "southeast",
        "south", "southwest", "west", "northwest"
    };
    int idx = static_cast<int>(std::floor((bearing + 22.5) / 45.0)) & 7;
    return dirs[idx];
}

inline double edge_bearing(const Graph& graph, uint32_t u, const Edge& edge, bool at_start) {
    if (edge.geom_count >= 2 &&
        static_cast<size_t>(edge.geom_offset) + edge.geom_count <= graph.geom_points.size()) {
        if (at_start) {
            const Node& p0 = graph.geom_points[edge.geom_offset];
            for (uint16_t i = 1; i < edge.geom_count; ++i) {
                const Node& p1 = graph.geom_points[edge.geom_offset + i];
                if (std::abs(p1.lat - p0.lat) > 1e-7 || std::abs(p1.lon - p0.lon) > 1e-7) {
                    return compute_bearing(p0, p1);
                }
            }
        } else {
            const Node& p_last = graph.geom_points[edge.geom_offset + edge.geom_count - 1];
            for (int i = static_cast<int>(edge.geom_count) - 2; i >= 0; --i) {
                const Node& p_prev = graph.geom_points[edge.geom_offset + i];
                if (std::abs(p_last.lat - p_prev.lat) > 1e-7 || std::abs(p_last.lon - p_prev.lon) > 1e-7) {
                    return compute_bearing(p_prev, p_last);
                }
            }
        }
    }
    return compute_bearing(graph.nodes[u], graph.nodes[edge.target]);
}

inline std::pair<std::string, std::string> classify_turn(double in_bearing, double out_bearing) {
    double diff = out_bearing - in_bearing;
    while (diff > 180.0) diff -= 360.0;
    while (diff < -180.0) diff += 360.0;

    const double abs_diff = std::abs(diff);
    if (abs_diff < 22.0) {
        return {"Continue straight", "↑"};
    }
    if (diff > 0.0) {
        if (abs_diff < 55.0) return {"Slight right", "↗"};
        if (abs_diff < 135.0) return {"Turn right", "→"};
        return {"Sharp right", "↘"};
    } else {
        if (abs_diff < 55.0) return {"Slight left", "↖"};
        if (abs_diff < 135.0) return {"Turn left", "←"};
        return {"Sharp left", "↙"};
    }
}

inline std::vector<DirectionStep> build_directions(
    const Graph& graph,
    const std::vector<uint32_t>& path,
    const std::vector<uint32_t>& path_edges
) {
    std::vector<DirectionStep> steps;
    if (path_edges.empty() || path.size() < 2) {
        return steps;
    }

    double prev_end_bearing = 0.0;

    for (size_t i = 0; i < path_edges.size(); ++i) {
        const uint32_t u = path[i];
        const Edge& edge = graph.edges[path_edges[i]];
        const std::string street(graph.street_name(edge.name_offset));
        const double start_b = edge_bearing(graph, u, edge, true);
        const double end_b = edge_bearing(graph, u, edge, false);

        if (i == 0) {
            steps.push_back({
                "Head " + cardinal_direction(start_b),
                "↑",
                street,
                edge.distance_m,
                edge.travel_time_s
            });
        } else {
            auto [maneuver, icon] = classify_turn(prev_end_bearing, start_b);
            const bool same_street = (street == steps.back().street);
            const bool straight = (maneuver == "Continue straight");

            if (straight && (same_street || street == "Unnamed Road")) {
                steps.back().distance_m += edge.distance_m;
                steps.back().time_s += edge.travel_time_s;
            } else {
                steps.push_back({
                    maneuver,
                    icon,
                    street,
                    edge.distance_m,
                    edge.travel_time_s
                });
            }
        }

        prev_end_bearing = end_b;
    }

    steps.push_back({"Arrive at destination", "📍", "", 0.0, 0.0});
    return steps;
}