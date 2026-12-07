#pragma once

#include "Graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

class KDTree {
private:
    struct KDNode {
        uint32_t node_id;
        double lat;
        double lon;
        int left = -1;
        int right = -1;
    };

    struct PointItem {
        uint32_t node_id;
        double lat;
        double lon;
    };

    std::vector<KDNode> tree;
    double cos_center_lat = 1.0;
    static constexpr double METERS_PER_DEG_LAT = 111320.0;
    static constexpr double DEG_TO_RAD = 3.14159265358979323846 / 180.0;

    double dist_sq_meters(double lat1, double lon1, double lat2, double lon2) const {
        double dy = (lat1 - lat2) * METERS_PER_DEG_LAT;
        double dx = (lon1 - lon2) * METERS_PER_DEG_LAT * cos_center_lat;
        return dx * dx + dy * dy;
    }

    int build_recursive(std::vector<PointItem>& items, int l, int r, int depth) {
        if (l >= r) return -1;

        int mid = l + (r - l) / 2;
        int axis = depth % 2; // 0 = split by latitude, 1 = split by longitude

        std::nth_element(items.begin() + l, items.begin() + mid, items.begin() + r,
            [axis](const PointItem& a, const PointItem& b) {
                return (axis == 0) ? (a.lat < b.lat) : (a.lon < b.lon);
            });

        int curr_idx = static_cast<int>(tree.size());
        tree.push_back({items[mid].node_id, items[mid].lat, items[mid].lon, -1, -1});

        int left_idx = build_recursive(items, l, mid, depth + 1);
        int right_idx = build_recursive(items, mid + 1, r, depth + 1);

        tree[curr_idx].left = left_idx;
        tree[curr_idx].right = right_idx;
        return curr_idx;
    }

    void search_recursive(int curr_idx, double q_lat, double q_lon, int depth,
                          uint32_t& best_id, double& best_dist_sq) const {
        if (curr_idx == -1) return;

        const KDNode& node = tree[curr_idx];
        double d_sq = dist_sq_meters(q_lat, q_lon, node.lat, node.lon);
        if (d_sq < best_dist_sq) {
            best_dist_sq = d_sq;
            best_id = node.node_id;
        }

        int axis = depth % 2;
        double axis_diff_m = (axis == 0)
            ? (q_lat - node.lat) * METERS_PER_DEG_LAT
            : (q_lon - node.lon) * METERS_PER_DEG_LAT * cos_center_lat;

        int near_child = (axis_diff_m < 0.0) ? node.left : node.right;
        int far_child  = (axis_diff_m < 0.0) ? node.right : node.left;

        search_recursive(near_child, q_lat, q_lon, depth + 1, best_id, best_dist_sq);

        // Only explore the opposite side if the splitting line is closer than our best match
        if (axis_diff_m * axis_diff_m < best_dist_sq) {
            search_recursive(far_child, q_lat, q_lon, depth + 1, best_id, best_dist_sq);
        }
    }

public:
    void build(const std::vector<Node>& nodes) {
        if (nodes.empty()) return;

        double lat_sum = 0.0;
        std::vector<PointItem> items;
        items.reserve(nodes.size());

        for (uint32_t i = 0; i < nodes.size(); ++i) {
            items.push_back({i, nodes[i].lat, nodes[i].lon});
            lat_sum += nodes[i].lat;
        }

        double avg_lat = lat_sum / static_cast<double>(nodes.size());
        cos_center_lat = std::cos(avg_lat * DEG_TO_RAD);

        tree.clear();
        tree.reserve(nodes.size());
        build_recursive(items, 0, static_cast<int>(items.size()), 0);
    }

    // Returns {nearest_node_id, distance_in_meters}
    std::pair<uint32_t, double> find_nearest(double query_lat, double query_lon) const {
        uint32_t best_id = 0;
        double best_dist_sq = std::numeric_limits<double>::max();
        search_recursive(0, query_lat, query_lon, 0, best_id, best_dist_sq);
        return {best_id, std::sqrt(best_dist_sq)};
    }
};