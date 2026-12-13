#pragma once

#include "Graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

class KDTree {
private:
    struct KDNode {
        uint32_t point_idx = 0;
        uint32_t left = NONE;
        uint32_t right = NONE;
        uint8_t axis = 0;
    };

    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
    static constexpr double EARTH_RADIUS_M = 6371000.0;
    static constexpr double DEG_TO_RAD = std::numbers::pi / 180.0;

    std::vector<Node> pts;
    std::vector<KDNode> tree;
    uint32_t root = NONE;

    static double haversine_meters(double lat1_deg, double lon1_deg, double lat2_deg, double lon2_deg) {
        const double lat1 = lat1_deg * DEG_TO_RAD;
        const double lat2 = lat2_deg * DEG_TO_RAD;
        const double dlat = (lat2_deg - lat1_deg) * DEG_TO_RAD;
        const double dlon = (lon2_deg - lon1_deg) * DEG_TO_RAD;

        const double s1 = std::sin(dlat * 0.5);
        const double s2 = std::sin(dlon * 0.5);
        const double h = s1 * s1 + std::cos(lat1) * std::cos(lat2) * s2 * s2;
        return 2.0 * EARTH_RADIUS_M * std::asin(std::min(1.0, std::sqrt(h)));
    }

    static double axis_lower_bound_meters(
        double qlat_deg,
        double qlon_deg,
        const Node& split_pt,
        uint8_t axis
    ) {
        if (axis == 0) {
            const double dlat_rad = std::abs(split_pt.lat - qlat_deg) * DEG_TO_RAD;
            return EARTH_RADIUS_M * dlat_rad;
        }
        double dlon_deg = std::abs(split_pt.lon - qlon_deg);
        if (dlon_deg > 180.0) {
            dlon_deg = 360.0 - dlon_deg;
        }
        const double qlat_rad = qlat_deg * DEG_TO_RAD;
        const double sin_half_dlon = std::sin(dlon_deg * DEG_TO_RAD * 0.5);
        const double h = std::max(0.0, std::cos(qlat_rad)) * sin_half_dlon * sin_half_dlon;
        return 2.0 * EARTH_RADIUS_M * std::asin(std::min(1.0, std::sqrt(h)));
    }

    uint32_t build_recursive(std::vector<uint32_t>& indices, size_t begin, size_t end, uint32_t depth) {
        if (begin >= end) {
            return NONE;
        }

        const uint8_t axis = static_cast<uint8_t>(depth & 1u);
        const size_t mid = begin + (end - begin) / 2;

        std::nth_element(
            indices.begin() + static_cast<std::ptrdiff_t>(begin),
            indices.begin() + static_cast<std::ptrdiff_t>(mid),
            indices.begin() + static_cast<std::ptrdiff_t>(end),
            [&](uint32_t a, uint32_t b) {
                return (axis == 0) ? (pts[a].lat < pts[b].lat) : (pts[a].lon < pts[b].lon);
            }
        );

        const uint32_t node_idx = static_cast<uint32_t>(tree.size());
        tree.push_back({indices[mid], NONE, NONE, axis});

        const uint32_t left_child = build_recursive(indices, begin, mid, depth + 1);
        const uint32_t right_child = build_recursive(indices, mid + 1, end, depth + 1);
        tree[node_idx].left = left_child;
        tree[node_idx].right = right_child;
        return node_idx;
    }

    void search_recursive(
        uint32_t node_idx,
        double qlat,
        double qlon,
        uint32_t& best_id,
        double& best_dist
    ) const {
        if (node_idx == NONE) {
            return;
        }

        const KDNode& kd = tree[node_idx];
        const Node& p = pts[kd.point_idx];

        const double d = haversine_meters(qlat, qlon, p.lat, p.lon);
        if (d < best_dist) {
            best_dist = d;
            best_id = kd.point_idx;
        }

        const double diff = (kd.axis == 0) ? (qlat - p.lat) : (qlon - p.lon);
        const uint32_t near_child = (diff < 0.0) ? kd.left : kd.right;
        const uint32_t far_child = (diff < 0.0) ? kd.right : kd.left;

        search_recursive(near_child, qlat, qlon, best_id, best_dist);

        if (far_child != NONE && axis_lower_bound_meters(qlat, qlon, p, kd.axis) < best_dist) {
            search_recursive(far_child, qlat, qlon, best_id, best_dist);
        }
    }

public:
    void build(std::span<const Node> nodes) {
        pts.assign(nodes.begin(), nodes.end());
        tree.clear();
        tree.reserve(pts.size());
        if (pts.empty()) {
            root = NONE;
            return;
        }

        std::vector<uint32_t> indices(pts.size());
        std::iota(indices.begin(), indices.end(), 0u);
        root = build_recursive(indices, 0, indices.size(), 0);
    }

    std::pair<uint32_t, double> find_nearest(double lat, double lon) const {
        if (root == NONE) {
            return {0, std::numeric_limits<double>::infinity()};
        }
        uint32_t best_id = 0;
        double best_dist = std::numeric_limits<double>::infinity();
        search_recursive(root, lat, lon, best_id, best_dist);
        return {best_id, best_dist};
    }
};