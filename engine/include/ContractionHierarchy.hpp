#pragma once

#include "Graph.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

enum class CHWeightMode {
    FASTEST_TIME,
    SHORTEST_DISTANCE
};

struct RawCHEdge {
    uint32_t source = 0;
    uint32_t target = 0;
    float weight = 0.0f;
    uint32_t mid_node = std::numeric_limits<uint32_t>::max();
    uint32_t orig_edge_idx = std::numeric_limits<uint32_t>::max();
    uint32_t first_raw_edge = std::numeric_limits<uint32_t>::max();
    uint32_t second_raw_edge = std::numeric_limits<uint32_t>::max();
};

struct CHEdge {
    uint32_t target = 0;
    float weight = 0.0f;
    uint32_t raw_edge_id = 0;
};

struct CHStats {
    size_t num_nodes = 0;
    size_t original_edges = 0;
    size_t shortcut_edges = 0;
    size_t up_edge_count = 0;
    size_t down_edge_count = 0;
    uint32_t max_level = 0;
    double build_time_ms = 0.0;
};

class ContractionHierarchy {
private:
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
    static constexpr float INF_F = std::numeric_limits<float>::infinity();

    struct AdjEntry {
        uint32_t neighbor = 0;
        uint32_t raw_edge_id = 0;
    };

    struct WitnessWorkspace {
        std::vector<float> dist;
        std::vector<uint32_t> touched;

        explicit WitnessWorkspace(size_t n) : dist(n, INF_F) {}

        void reset() {
            for (uint32_t idx : touched) {
                dist[idx] = INF_F;
            }
            touched.clear();
        }
    };

    CHStats ch_stats{};
    std::vector<RawCHEdge> all_raw_edges;
    std::vector<uint32_t> node_rank;
    std::vector<uint32_t> contraction_order;

    std::vector<uint32_t> up_offsets;
    std::vector<CHEdge> up_edges;
    std::vector<uint32_t> down_offsets;
    std::vector<CHEdge> down_edges;

    void run_witness_search(
        uint32_t source,
        uint32_t avoid_node,
        float max_limit,
        uint32_t settled_limit,
        uint32_t hop_limit,
        const std::vector<std::vector<AdjEntry>>& active_out,
        const std::vector<uint8_t>& contracted,
        WitnessWorkspace& ws
    ) const {
        ws.reset();

        using HeapItem = std::pair<float, uint32_t>; // (distance, (hops << 24) | node)
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

        ws.dist[source] = 0.0f;
        ws.touched.push_back(source);
        pq.push({0.0f, source});

        uint32_t settled = 0;
        while (!pq.empty()) {
            const auto [d, packed] = pq.top();
            pq.pop();

            const uint32_t hops = packed >> 24;
            const uint32_t u = packed & 0x00FFFFFFu;

            if (d > ws.dist[u]) {
                continue;
            }
            if (d > max_limit) {
                break;
            }
            if (++settled > settled_limit) {
                break;
            }
            if (hops >= hop_limit) {
                continue;
            }

            const uint32_t next_hops = hops + 1;
            for (const AdjEntry& entry : active_out[u]) {
                const uint32_t nxt = entry.neighbor;
                if (nxt == avoid_node || contracted[nxt]) {
                    continue;
                }
                const float nd = d + all_raw_edges[entry.raw_edge_id].weight;
                if (nd <= max_limit && nd < ws.dist[nxt]) {
                    if (ws.dist[nxt] == INF_F) {
                        ws.touched.push_back(nxt);
                    }
                    ws.dist[nxt] = nd;
                    pq.push({nd, (next_hops << 24) | nxt});
                }
            }
        }
    }

    int count_shortcuts_needed(
        uint32_t v,
        uint32_t settled_limit,
        uint32_t hop_limit,
        const std::vector<std::vector<AdjEntry>>& active_in,
        const std::vector<std::vector<AdjEntry>>& active_out,
        const std::vector<uint8_t>& contracted,
        WitnessWorkspace& ws
    ) const {
        if (active_in[v].empty() || active_out[v].empty()) {
            return 0;
        }

        float max_out_w = 0.0f;
        for (const AdjEntry& out_e : active_out[v]) {
            max_out_w = std::max(max_out_w, all_raw_edges[out_e.raw_edge_id].weight);
        }

        int shortcuts = 0;
        for (const AdjEntry& in_e : active_in[v]) {
            const uint32_t u = in_e.neighbor;
            if (u == v || contracted[u]) {
                continue;
            }
            const float w_uv = all_raw_edges[in_e.raw_edge_id].weight;
            const float limit = w_uv + max_out_w;

            run_witness_search(u, v, limit, settled_limit, hop_limit, active_out, contracted, ws);

            for (const AdjEntry& out_e : active_out[v]) {
                const uint32_t w = out_e.neighbor;
                if (w == u || w == v || contracted[w]) {
                    continue;
                }
                const float via_v = w_uv + all_raw_edges[out_e.raw_edge_id].weight;
                if (ws.dist[w] > via_v + 1e-4f) {
                    ++shortcuts;
                }
            }
        }
        return shortcuts;
    }

    void unpack_recursive(uint32_t raw_edge_id, std::vector<uint32_t>& out_orig_edges) const {
        if (raw_edge_id >= all_raw_edges.size()) {
            return;
        }
        const RawCHEdge& e = all_raw_edges[raw_edge_id];
        if (e.mid_node == NONE) {
            if (e.orig_edge_idx != NONE) {
                out_orig_edges.push_back(e.orig_edge_idx);
            }
            return;
        }
        unpack_recursive(e.first_raw_edge, out_orig_edges);
        unpack_recursive(e.second_raw_edge, out_orig_edges);
    }

public:
    void build(const Graph& graph, CHWeightMode mode = CHWeightMode::FASTEST_TIME) {
        auto t0 = std::chrono::high_resolution_clock::now();

        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();

        ch_stats = {};
        ch_stats.num_nodes = n;
        all_raw_edges.clear();
        all_raw_edges.reserve(m * 2);
        node_rank.assign(n, 0);
        contraction_order.clear();
        contraction_order.reserve(n);

        if (n == 0) {
            up_offsets.assign(1, 0);
            down_offsets.assign(1, 0);
            up_edges.clear();
            down_edges.clear();
            return;
        }

        std::vector<std::vector<AdjEntry>> active_out(n);
        std::vector<std::vector<AdjEntry>> active_in(n);

        // Collapse parallel edges to minimum weight while keeping exact CSR edge IDs
        std::vector<std::pair<uint32_t, uint32_t>> temp_edges;
        for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
            temp_edges.clear();
            for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                const uint32_t v = graph.edges[e].target;
                if (u == v) {
                    continue;
                }
                temp_edges.push_back({v, e});
            }
            std::sort(temp_edges.begin(), temp_edges.end(), [&](const auto& a, const auto& b) {
                if (a.first != b.first) {
                    return a.first < b.first;
                }
                const float wa = (mode == CHWeightMode::FASTEST_TIME)
                    ? graph.edges[a.second].travel_time_s
                    : graph.edges[a.second].distance_m;
                const float wb = (mode == CHWeightMode::FASTEST_TIME)
                    ? graph.edges[b.second].travel_time_s
                    : graph.edges[b.second].distance_m;
                return wa < wb;
            });

            for (size_t i = 0; i < temp_edges.size(); ++i) {
                if (i > 0 && temp_edges[i].first == temp_edges[i - 1].first) {
                    continue;
                }
                const uint32_t v = temp_edges[i].first;
                const uint32_t orig_e = temp_edges[i].second;
                const float w = (mode == CHWeightMode::FASTEST_TIME)
                    ? graph.edges[orig_e].travel_time_s
                    : graph.edges[orig_e].distance_m;

                const uint32_t raw_id = static_cast<uint32_t>(all_raw_edges.size());
                all_raw_edges.push_back({u, v, w, NONE, orig_e, NONE, NONE});
                active_out[u].push_back({v, raw_id});
                active_in[v].push_back({u, raw_id});
            }
        }

        ch_stats.original_edges = all_raw_edges.size();

        std::vector<uint8_t> contracted(n, 0);
        std::vector<uint32_t> contracted_neighbors(n, 0);
        std::vector<uint32_t> node_level(n, 0);
        WitnessWorkspace ws(n);

        auto compute_priority = [&](uint32_t v) -> int {
            const int shortcuts = count_shortcuts_needed(
                v, 48, 5, active_in, active_out, contracted, ws
            );
            const int incident = static_cast<int>(active_in[v].size() + active_out[v].size());
            const int edge_diff = shortcuts - incident;
            return 2 * edge_diff +
                   static_cast<int>(contracted_neighbors[v]) +
                   static_cast<int>(node_level[v]);
        };

        using PQItem = std::pair<int, uint32_t>;
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
        for (uint32_t v = 0; v < static_cast<uint32_t>(n); ++v) {
            pq.push({compute_priority(v), v});
        }

        std::vector<std::pair<uint32_t, std::vector<CHEdge>>> up_adj(n);
        std::vector<std::pair<uint32_t, std::vector<CHEdge>>> down_adj(n);
        std::vector<std::vector<CHEdge>> final_up(n);
        std::vector<std::vector<CHEdge>> final_down(n);

        struct PendingShortcut {
            uint32_t u;
            uint32_t w;
            float weight;
            uint32_t first_raw;
            uint32_t second_raw;
        };
        std::vector<PendingShortcut> pending;

        uint32_t current_rank = 0;
        while (!pq.empty()) {
            const auto [cached_prio, v] = pq.top();
            pq.pop();

            if (contracted[v]) {
                continue;
            }

            const int fresh_prio = compute_priority(v);
            if (!pq.empty() && fresh_prio > pq.top().first) {
                pq.push({fresh_prio, v});
                continue;
            }
            (void)cached_prio;

            // Contract node v
            contracted[v] = 1;
            node_rank[v] = current_rank++;
            contraction_order.push_back(v);

            pending.clear();
            if (!active_in[v].empty() && !active_out[v].empty()) {
                float max_out_w = 0.0f;
                for (const AdjEntry& out_e : active_out[v]) {
                    max_out_w = std::max(max_out_w, all_raw_edges[out_e.raw_edge_id].weight);
                }

                for (const AdjEntry& in_e : active_in[v]) {
                    const uint32_t u = in_e.neighbor;
                    if (u == v || contracted[u]) {
                        continue;
                    }
                    const float w_uv = all_raw_edges[in_e.raw_edge_id].weight;
                    run_witness_search(
                        u, v, w_uv + max_out_w, 256, 10, active_out, contracted, ws
                    );

                    for (const AdjEntry& out_e : active_out[v]) {
                        const uint32_t w = out_e.neighbor;
                        if (w == u || w == v || contracted[w]) {
                            continue;
                        }
                        const float via_v = w_uv + all_raw_edges[out_e.raw_edge_id].weight;
                        if (ws.dist[w] > via_v + 1e-4f) {
                            pending.push_back({
                                u, w, via_v, in_e.raw_edge_id, out_e.raw_edge_id
                            });
                        }
                    }
                }
            }

            // Record final upward/downward edges incident to v and detach v from neighbors
            const uint32_t next_lvl = node_level[v] + 1;
            for (const AdjEntry& in_e : active_in[v]) {
                const uint32_t u = in_e.neighbor;
                if (contracted[u]) {
                    continue;
                }
                // Edge u -> v has rank[u] > rank[v]: downward edge indexed at target v
                final_down[v].push_back({
                    u, all_raw_edges[in_e.raw_edge_id].weight, in_e.raw_edge_id
                });

                auto& out_list = active_out[u];
                out_list.erase(
                    std::remove_if(out_list.begin(), out_list.end(),
                                   [v](const AdjEntry& a) { return a.neighbor == v; }),
                    out_list.end()
                );
                ++contracted_neighbors[u];
                node_level[u] = std::max(node_level[u], next_lvl);
            }

            for (const AdjEntry& out_e : active_out[v]) {
                const uint32_t w = out_e.neighbor;
                if (contracted[w]) {
                    continue;
                }
                // Edge v -> w has rank[v] < rank[w]: upward edge indexed at source v
                final_up[v].push_back({
                    w, all_raw_edges[out_e.raw_edge_id].weight, out_e.raw_edge_id
                });

                auto& in_list = active_in[w];
                in_list.erase(
                    std::remove_if(in_list.begin(), in_list.end(),
                                   [v](const AdjEntry& a) { return a.neighbor == v; }),
                    in_list.end()
                );
                ++contracted_neighbors[w];
                node_level[w] = std::max(node_level[w], next_lvl);
            }

            std::vector<AdjEntry>().swap(active_in[v]);
            std::vector<AdjEntry>().swap(active_out[v]);

            // Insert or relax shortcuts (u -> w)
            for (const PendingShortcut& sc : pending) {
                auto& out_u = active_out[sc.u];
                auto it_out = std::find_if(
                    out_u.begin(), out_u.end(),
                    [&](const AdjEntry& a) { return a.neighbor == sc.w; }
                );

                if (it_out != out_u.end()) {
                    if (sc.weight >= all_raw_edges[it_out->raw_edge_id].weight) {
                        continue;
                    }
                    const uint32_t raw_id = static_cast<uint32_t>(all_raw_edges.size());
                    all_raw_edges.push_back({
                        sc.u, sc.w, sc.weight, v, NONE, sc.first_raw, sc.second_raw
                    });
                    it_out->raw_edge_id = raw_id;

                    auto& in_w = active_in[sc.w];
                    for (AdjEntry& a : in_w) {
                        if (a.neighbor == sc.u) {
                            a.raw_edge_id = raw_id;
                            break;
                        }
                    }
                    ++ch_stats.shortcut_edges;
                } else {
                    const uint32_t raw_id = static_cast<uint32_t>(all_raw_edges.size());
                    all_raw_edges.push_back({
                        sc.u, sc.w, sc.weight, v, NONE, sc.first_raw, sc.second_raw
                    });
                    active_out[sc.u].push_back({sc.w, raw_id});
                    active_in[sc.w].push_back({sc.u, raw_id});
                    ++ch_stats.shortcut_edges;
                }
            }
        }

        // Pack upward and downward DAGs into flat CSR arrays
        up_offsets.assign(n + 1, 0);
        down_offsets.assign(n + 1, 0);
        for (size_t u = 0; u < n; ++u) {
            up_offsets[u + 1] = up_offsets[u] + static_cast<uint32_t>(final_up[u].size());
            down_offsets[u + 1] = down_offsets[u] + static_cast<uint32_t>(final_down[u].size());
            if (node_level[u] > ch_stats.max_level) {
                ch_stats.max_level = node_level[u];
            }
        }

        up_edges.reserve(up_offsets.back());
        down_edges.reserve(down_offsets.back());
        for (size_t u = 0; u < n; ++u) {
            up_edges.insert(up_edges.end(), final_up[u].begin(), final_up[u].end());
            down_edges.insert(down_edges.end(), final_down[u].begin(), final_down[u].end());
        }

        ch_stats.up_edge_count = up_edges.size();
        ch_stats.down_edge_count = down_edges.size();

        auto t1 = std::chrono::high_resolution_clock::now();
        ch_stats.build_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    const CHStats& stats() const noexcept {
        return ch_stats;
    }

    const std::vector<uint32_t>& ranks() const noexcept {
        return node_rank;
    }

    const std::vector<uint32_t>& order() const noexcept {
        return contraction_order;
    }

    const std::vector<uint32_t>& forward_offsets() const noexcept {
        return up_offsets;
    }

    const std::vector<CHEdge>& forward_edges() const noexcept {
        return up_edges;
    }

    const std::vector<uint32_t>& backward_offsets() const noexcept {
        return down_offsets;
    }

    const std::vector<CHEdge>& backward_edges() const noexcept {
        return down_edges;
    }

    void unpack_raw_edge(uint32_t raw_edge_id, std::vector<uint32_t>& out_orig_edges) const {
        unpack_recursive(raw_edge_id, out_orig_edges);
    }

    // Verifies up-down shortest path cost and unpacks shortcuts into base CSR edges
    double verify_up_down_cost(
        uint32_t start_node,
        uint32_t end_node,
        std::vector<uint32_t>* unpacked_edges = nullptr
    ) const {
        const size_t n = node_rank.size();
        if (start_node >= n || end_node >= n) {
            return INF_F;
        }
        if (start_node == end_node) {
            if (unpacked_edges != nullptr) {
                unpacked_edges->clear();
            }
            return 0.0;
        }

        std::vector<double> dist_f(n, std::numeric_limits<double>::infinity());
        std::vector<double> dist_b(n, std::numeric_limits<double>::infinity());
        std::vector<uint32_t> parent_f_edge(n, NONE);
        std::vector<uint32_t> parent_b_edge(n, NONE);
        std::vector<uint32_t> parent_f_node(n, NONE);
        std::vector<uint32_t> parent_b_node(n, NONE);

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_f;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_b;

        dist_f[start_node] = 0.0;
        pq_f.push({0.0, start_node});
        while (!pq_f.empty()) {
            const auto [d, u] = pq_f.top();
            pq_f.pop();
            if (d > dist_f[u]) {
                continue;
            }
            for (uint32_t i = up_offsets[u]; i < up_offsets[u + 1]; ++i) {
                const CHEdge& e = up_edges[i];
                const double nd = d + static_cast<double>(e.weight);
                if (nd < dist_f[e.target]) {
                    dist_f[e.target] = nd;
                    parent_f_node[e.target] = u;
                    parent_f_edge[e.target] = e.raw_edge_id;
                    pq_f.push({nd, e.target});
                }
            }
        }

        dist_b[end_node] = 0.0;
        pq_b.push({0.0, end_node});
        while (!pq_b.empty()) {
            const auto [d, v] = pq_b.top();
            pq_b.pop();
            if (d > dist_b[v]) {
                continue;
            }
            for (uint32_t i = down_offsets[v]; i < down_offsets[v + 1]; ++i) {
                const CHEdge& e = down_edges[i];
                const double nd = d + static_cast<double>(e.weight);
                if (nd < dist_b[e.target]) {
                    dist_b[e.target] = nd;
                    parent_b_node[e.target] = v;
                    parent_b_edge[e.target] = e.raw_edge_id;
                    pq_b.push({nd, e.target});
                }
            }
        }

        double best = std::numeric_limits<double>::infinity();
        uint32_t meet = NONE;
        for (uint32_t x = 0; x < static_cast<uint32_t>(n); ++x) {
            if (std::isfinite(dist_f[x]) && std::isfinite(dist_b[x])) {
                const double total = dist_f[x] + dist_b[x];
                if (total < best) {
                    best = total;
                    meet = x;
                }
            }
        }

        if (meet != NONE && unpacked_edges != nullptr) {
            unpacked_edges->clear();
            std::vector<uint32_t> up_raw;
            uint32_t curr = meet;
            while (curr != start_node && parent_f_edge[curr] != NONE) {
                up_raw.push_back(parent_f_edge[curr]);
                curr = parent_f_node[curr];
            }
            std::reverse(up_raw.begin(), up_raw.end());
            for (uint32_t rid : up_raw) {
                unpack_raw_edge(rid, *unpacked_edges);
            }

            curr = meet;
            while (curr != end_node && parent_b_edge[curr] != NONE) {
                unpack_raw_edge(parent_b_edge[curr], *unpacked_edges);
                curr = parent_b_node[curr];
            }
        }

        return best;
    }
};