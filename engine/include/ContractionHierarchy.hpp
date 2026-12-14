#pragma once

#include "Graph.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

enum class CHWeightMode {
    FASTEST_TIME,
    SHORTEST_DISTANCE
};

#pragma pack(push, 1)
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

struct CHFileHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_nodes;
    uint32_t graph_num_edges;
    uint64_t graph_fingerprint;

    uint32_t time_raw_edges;
    uint32_t time_up_edges;
    uint32_t time_down_edges;
    uint32_t time_orig_edges;
    uint32_t time_shortcut_edges;
    uint32_t time_max_level;

    uint32_t dist_raw_edges;
    uint32_t dist_up_edges;
    uint32_t dist_down_edges;
    uint32_t dist_orig_edges;
    uint32_t dist_shortcut_edges;
    uint32_t dist_max_level;
};
#pragma pack(pop)

static_assert(sizeof(RawCHEdge) == 28, "RawCHEdge must be 28 bytes");
static_assert(sizeof(CHEdge) == 12, "CHEdge must be 12 bytes");
static_assert(sizeof(CHFileHeader) == 72, "CHFileHeader must be 72 bytes");

struct CHStats {
    size_t num_nodes = 0;
    size_t original_edges = 0;
    size_t shortcut_edges = 0;
    size_t up_edge_count = 0;
    size_t down_edge_count = 0;
    uint32_t max_level = 0;
    double build_time_ms = 0.0;
    bool loaded_from_mmap = false;
};

struct CHQueryResult {
    bool found = false;
    double cost = std::numeric_limits<double>::infinity();
    std::vector<uint32_t> unpacked_edges;
    uint32_t nodes_explored = 0;
    uint32_t stalled_nodes = 0;
    std::vector<uint32_t> explored_fwd;
    std::vector<uint32_t> explored_bwd;
};

class ContractionHierarchy {
private:
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
    static constexpr float INF_F = std::numeric_limits<float>::infinity();
    static constexpr double INF_D = std::numeric_limits<double>::infinity();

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

    struct QueryWorkspace {
        std::vector<double> dist_f;
        std::vector<double> dist_b;
        std::vector<uint32_t> parent_f_node;
        std::vector<uint32_t> parent_f_edge;
        std::vector<uint32_t> parent_b_node;
        std::vector<uint32_t> parent_b_edge;
        std::vector<uint32_t> touched_f;
        std::vector<uint32_t> touched_b;

        void ensure_size(size_t n) {
            if (dist_f.size() < n) {
                dist_f.assign(n, INF_D);
                dist_b.assign(n, INF_D);
                parent_f_node.assign(n, NONE);
                parent_f_edge.assign(n, NONE);
                parent_b_node.assign(n, NONE);
                parent_b_edge.assign(n, NONE);
            }
        }

        void reset() {
            for (uint32_t idx : touched_f) {
                dist_f[idx] = INF_D;
                parent_f_node[idx] = NONE;
                parent_f_edge[idx] = NONE;
            }
            for (uint32_t idx : touched_b) {
                dist_b[idx] = INF_D;
                parent_b_node[idx] = NONE;
                parent_b_edge[idx] = NONE;
            }
            touched_f.clear();
            touched_b.clear();
        }
    };

    CHStats ch_stats{};

    std::vector<RawCHEdge> owned_raw_edges;
    std::vector<uint32_t> owned_node_rank;
    std::vector<uint32_t> owned_contraction_order;
    std::vector<uint32_t> owned_up_offsets;
    std::vector<CHEdge> owned_up_edges;
    std::vector<uint32_t> owned_down_offsets;
    std::vector<CHEdge> owned_down_edges;

    std::span<const RawCHEdge> raw_edges_view;
    std::span<const uint32_t> rank_view;
    std::span<const uint32_t> order_view;
    std::span<const uint32_t> up_offsets_view;
    std::span<const CHEdge> up_edges_view;
    std::span<const uint32_t> down_offsets_view;
    std::span<const CHEdge> down_edges_view;

    void sync_owned_views() noexcept {
        raw_edges_view = owned_raw_edges;
        rank_view = owned_node_rank;
        order_view = owned_contraction_order;
        up_offsets_view = owned_up_offsets;
        up_edges_view = owned_up_edges;
        down_offsets_view = owned_down_offsets;
        down_edges_view = owned_down_edges;
    }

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

        using HeapItem = std::pair<float, uint32_t>;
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
                const float nd = d + owned_raw_edges[entry.raw_edge_id].weight;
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
            max_out_w = std::max(max_out_w, owned_raw_edges[out_e.raw_edge_id].weight);
        }

        int shortcuts = 0;
        for (const AdjEntry& in_e : active_in[v]) {
            const uint32_t u = in_e.neighbor;
            if (u == v || contracted[u]) {
                continue;
            }
            const float w_uv = owned_raw_edges[in_e.raw_edge_id].weight;
            const float limit = w_uv + max_out_w;

            run_witness_search(u, v, limit, settled_limit, hop_limit, active_out, contracted, ws);

            for (const AdjEntry& out_e : active_out[v]) {
                const uint32_t w = out_e.neighbor;
                if (w == u || w == v || contracted[w]) {
                    continue;
                }
                const float via_v = w_uv + owned_raw_edges[out_e.raw_edge_id].weight;
                if (ws.dist[w] > via_v + 1e-4f) {
                    ++shortcuts;
                }
            }
        }
        return shortcuts;
    }

    void unpack_recursive(uint32_t raw_edge_id, std::vector<uint32_t>& out_orig_edges) const {
        if (raw_edge_id >= raw_edges_view.size()) {
            return;
        }
        const RawCHEdge& e = raw_edges_view[raw_edge_id];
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
    ContractionHierarchy() = default;

    ContractionHierarchy(const ContractionHierarchy&) = delete;
    ContractionHierarchy& operator=(const ContractionHierarchy&) = delete;

    ContractionHierarchy(ContractionHierarchy&& other) noexcept
        : ch_stats(other.ch_stats),
          owned_raw_edges(std::move(other.owned_raw_edges)),
          owned_node_rank(std::move(other.owned_node_rank)),
          owned_contraction_order(std::move(other.owned_contraction_order)),
          owned_up_offsets(std::move(other.owned_up_offsets)),
          owned_up_edges(std::move(other.owned_up_edges)),
          owned_down_offsets(std::move(other.owned_down_offsets)),
          owned_down_edges(std::move(other.owned_down_edges)),
          raw_edges_view(other.raw_edges_view),
          rank_view(other.rank_view),
          order_view(other.order_view),
          up_offsets_view(other.up_offsets_view),
          up_edges_view(other.up_edges_view),
          down_offsets_view(other.down_offsets_view),
          down_edges_view(other.down_edges_view) {
        if (!owned_up_offsets.empty()) {
            sync_owned_views();
        }
    }

    ContractionHierarchy& operator=(ContractionHierarchy&& other) noexcept {
        if (this != &other) {
            ch_stats = other.ch_stats;
            owned_raw_edges = std::move(other.owned_raw_edges);
            owned_node_rank = std::move(other.owned_node_rank);
            owned_contraction_order = std::move(other.owned_contraction_order);
            owned_up_offsets = std::move(other.owned_up_offsets);
            owned_up_edges = std::move(other.owned_up_edges);
            owned_down_offsets = std::move(other.owned_down_offsets);
            owned_down_edges = std::move(other.owned_down_edges);
            raw_edges_view = other.raw_edges_view;
            rank_view = other.rank_view;
            order_view = other.order_view;
            up_offsets_view = other.up_offsets_view;
            up_edges_view = other.up_edges_view;
            down_offsets_view = other.down_offsets_view;
            down_edges_view = other.down_edges_view;
            if (!owned_up_offsets.empty()) {
                sync_owned_views();
            }
        }
        return *this;
    }

    void bind_mapped_views(
        const CHStats& stats,
        std::span<const uint32_t> ranks_span,
        std::span<const uint32_t> order_span,
        std::span<const RawCHEdge> raw_span,
        std::span<const uint32_t> up_off_span,
        std::span<const CHEdge> up_ed_span,
        std::span<const uint32_t> down_off_span,
        std::span<const CHEdge> down_ed_span
    ) noexcept {
        owned_raw_edges.clear();
        owned_node_rank.clear();
        owned_contraction_order.clear();
        owned_up_offsets.clear();
        owned_up_edges.clear();
        owned_down_offsets.clear();
        owned_down_edges.clear();

        ch_stats = stats;
        rank_view = ranks_span;
        order_view = order_span;
        raw_edges_view = raw_span;
        up_offsets_view = up_off_span;
        up_edges_view = up_ed_span;
        down_offsets_view = down_off_span;
        down_edges_view = down_ed_span;
    }

    void build(const Graph& graph, CHWeightMode mode = CHWeightMode::FASTEST_TIME) {
        auto t0 = std::chrono::high_resolution_clock::now();

        const size_t n = graph.nodes.size();
        const size_t m = graph.edges.size();

        ch_stats = {};
        ch_stats.num_nodes = n;
        ch_stats.loaded_from_mmap = false;

        owned_raw_edges.clear();
        owned_raw_edges.reserve(m * 2);
        owned_node_rank.assign(n, 0);
        owned_contraction_order.clear();
        owned_contraction_order.reserve(n);

        if (n == 0) {
            owned_up_offsets.assign(1, 0);
            owned_down_offsets.assign(1, 0);
            owned_up_edges.clear();
            owned_down_edges.clear();
            sync_owned_views();
            return;
        }

        std::vector<std::vector<AdjEntry>> active_out(n);
        std::vector<std::vector<AdjEntry>> active_in(n);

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

                const uint32_t raw_id = static_cast<uint32_t>(owned_raw_edges.size());
                owned_raw_edges.push_back({u, v, w, NONE, orig_e, NONE, NONE});
                active_out[u].push_back({v, raw_id});
                active_in[v].push_back({u, raw_id});
            }
        }

        ch_stats.original_edges = owned_raw_edges.size();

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

            contracted[v] = 1;
            owned_node_rank[v] = current_rank++;
            owned_contraction_order.push_back(v);

            pending.clear();
            if (!active_in[v].empty() && !active_out[v].empty()) {
                float max_out_w = 0.0f;
                for (const AdjEntry& out_e : active_out[v]) {
                    max_out_w = std::max(max_out_w, owned_raw_edges[out_e.raw_edge_id].weight);
                }

                for (const AdjEntry& in_e : active_in[v]) {
                    const uint32_t u = in_e.neighbor;
                    if (u == v || contracted[u]) {
                        continue;
                    }
                    const float w_uv = owned_raw_edges[in_e.raw_edge_id].weight;
                    run_witness_search(
                        u, v, w_uv + max_out_w, 256, 10, active_out, contracted, ws
                    );

                    for (const AdjEntry& out_e : active_out[v]) {
                        const uint32_t w = out_e.neighbor;
                        if (w == u || w == v || contracted[w]) {
                            continue;
                        }
                        const float via_v = w_uv + owned_raw_edges[out_e.raw_edge_id].weight;
                        if (ws.dist[w] > via_v + 1e-4f) {
                            pending.push_back({
                                u, w, via_v, in_e.raw_edge_id, out_e.raw_edge_id
                            });
                        }
                    }
                }
            }

            const uint32_t next_lvl = node_level[v] + 1;
            for (const AdjEntry& in_e : active_in[v]) {
                const uint32_t u = in_e.neighbor;
                if (contracted[u]) {
                    continue;
                }
                final_down[v].push_back({
                    u, owned_raw_edges[in_e.raw_edge_id].weight, in_e.raw_edge_id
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
                final_up[v].push_back({
                    w, owned_raw_edges[out_e.raw_edge_id].weight, out_e.raw_edge_id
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

            for (const PendingShortcut& sc : pending) {
                auto& out_u = active_out[sc.u];
                auto it_out = std::find_if(
                    out_u.begin(), out_u.end(),
                    [&](const AdjEntry& a) { return a.neighbor == sc.w; }
                );

                if (it_out != out_u.end()) {
                    if (sc.weight >= owned_raw_edges[it_out->raw_edge_id].weight) {
                        continue;
                    }
                    const uint32_t raw_id = static_cast<uint32_t>(owned_raw_edges.size());
                    owned_raw_edges.push_back({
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
                    const uint32_t raw_id = static_cast<uint32_t>(owned_raw_edges.size());
                    owned_raw_edges.push_back({
                        sc.u, sc.w, sc.weight, v, NONE, sc.first_raw, sc.second_raw
                    });
                    active_out[sc.u].push_back({sc.w, raw_id});
                    active_in[sc.w].push_back({sc.u, raw_id});
                    ++ch_stats.shortcut_edges;
                }
            }
        }

        owned_up_offsets.assign(n + 1, 0);
        owned_down_offsets.assign(n + 1, 0);
        for (size_t u = 0; u < n; ++u) {
            owned_up_offsets[u + 1] = owned_up_offsets[u] + static_cast<uint32_t>(final_up[u].size());
            owned_down_offsets[u + 1] = owned_down_offsets[u] + static_cast<uint32_t>(final_down[u].size());
            if (node_level[u] > ch_stats.max_level) {
                ch_stats.max_level = node_level[u];
            }
        }

        owned_up_edges.clear();
        owned_down_edges.clear();
        owned_up_edges.reserve(owned_up_offsets.back());
        owned_down_edges.reserve(owned_down_offsets.back());
        for (size_t u = 0; u < n; ++u) {
            owned_up_edges.insert(owned_up_edges.end(), final_up[u].begin(), final_up[u].end());
            owned_down_edges.insert(owned_down_edges.end(), final_down[u].begin(), final_down[u].end());
        }

        ch_stats.up_edge_count = owned_up_edges.size();
        ch_stats.down_edge_count = owned_down_edges.size();

        sync_owned_views();

        auto t1 = std::chrono::high_resolution_clock::now();
        ch_stats.build_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    const CHStats& stats() const noexcept {
        return ch_stats;
    }

    std::span<const uint32_t> ranks() const noexcept {
        return rank_view;
    }

    std::span<const uint32_t> order() const noexcept {
        return order_view;
    }

    std::span<const RawCHEdge> raw_edges() const noexcept {
        return raw_edges_view;
    }

    std::span<const uint32_t> forward_offsets() const noexcept {
        return up_offsets_view;
    }

    std::span<const CHEdge> forward_edges() const noexcept {
        return up_edges_view;
    }

    std::span<const uint32_t> backward_offsets() const noexcept {
        return down_offsets_view;
    }

    std::span<const CHEdge> backward_edges() const noexcept {
        return down_edges_view;
    }

    void unpack_raw_edge(uint32_t raw_edge_id, std::vector<uint32_t>& out_orig_edges) const {
        unpack_recursive(raw_edge_id, out_orig_edges);
    }

    CHQueryResult query(
        uint32_t start_node,
        uint32_t end_node,
        bool stall_on_demand = true
    ) const {
        CHQueryResult res;
        const size_t n = rank_view.size();
        if (start_node >= n || end_node >= n) {
            return res;
        }
        if (start_node == end_node) {
            res.found = true;
            res.cost = 0.0;
            res.nodes_explored = 1;
            res.explored_fwd.push_back(start_node);
            return res;
        }

        thread_local QueryWorkspace ws;
        ws.ensure_size(n);
        ws.reset();

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_f;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_b;

        ws.dist_f[start_node] = 0.0;
        ws.touched_f.push_back(start_node);
        pq_f.push({0.0, start_node});

        ws.dist_b[end_node] = 0.0;
        ws.touched_b.push_back(end_node);
        pq_b.push({0.0, end_node});

        double best_mu = INF_D;
        uint32_t meet_node = NONE;

        while (!pq_f.empty() || !pq_b.empty()) {
            const double min_f = pq_f.empty() ? INF_D : pq_f.top().first;
            const double min_b = pq_b.empty() ? INF_D : pq_b.top().first;
            if (min_f >= best_mu && min_b >= best_mu) {
                break;
            }

            const bool step_forward = !pq_f.empty() &&
                                      (pq_b.empty() || pq_f.top().first <= pq_b.top().first);

            if (step_forward) {
                const auto [d, u] = pq_f.top();
                pq_f.pop();

                if (d > ws.dist_f[u]) {
                    continue;
                }

                if (std::isfinite(ws.dist_b[u])) {
                    const double total = d + ws.dist_b[u];
                    if (total < best_mu) {
                        best_mu = total;
                        meet_node = u;
                    }
                }

                if (stall_on_demand) {
                    bool stalled = false;
                    for (uint32_t i = down_offsets_view[u]; i < down_offsets_view[u + 1]; ++i) {
                        const CHEdge& in_up = down_edges_view[i];
                        const uint32_t w = in_up.target;
                        if (ws.dist_f[w] + static_cast<double>(in_up.weight) < d - 1e-6) {
                            stalled = true;
                            break;
                        }
                    }
                    if (stalled) {
                        ++res.stalled_nodes;
                        continue;
                    }
                }

                ++res.nodes_explored;
                res.explored_fwd.push_back(u);

                for (uint32_t i = up_offsets_view[u]; i < up_offsets_view[u + 1]; ++i) {
                    const CHEdge& e = up_edges_view[i];
                    const double nd = d + static_cast<double>(e.weight);
                    if (nd < ws.dist_f[e.target]) {
                        if (!std::isfinite(ws.dist_f[e.target])) {
                            ws.touched_f.push_back(e.target);
                        }
                        ws.dist_f[e.target] = nd;
                        ws.parent_f_node[e.target] = u;
                        ws.parent_f_edge[e.target] = e.raw_edge_id;
                        pq_f.push({nd, e.target});

                        if (std::isfinite(ws.dist_b[e.target])) {
                            const double total = nd + ws.dist_b[e.target];
                            if (total < best_mu) {
                                best_mu = total;
                                meet_node = e.target;
                            }
                        }
                    }
                }
            } else {
                const auto [d, v] = pq_b.top();
                pq_b.pop();

                if (d > ws.dist_b[v]) {
                    continue;
                }

                if (std::isfinite(ws.dist_f[v])) {
                    const double total = ws.dist_f[v] + d;
                    if (total < best_mu) {
                        best_mu = total;
                        meet_node = v;
                    }
                }

                if (stall_on_demand) {
                    bool stalled = false;
                    for (uint32_t i = up_offsets_view[v]; i < up_offsets_view[v + 1]; ++i) {
                        const CHEdge& out_up = up_edges_view[i];
                        const uint32_t w = out_up.target;
                        if (ws.dist_b[w] + static_cast<double>(out_up.weight) < d - 1e-6) {
                            stalled = true;
                            break;
                        }
                    }
                    if (stalled) {
                        ++res.stalled_nodes;
                        continue;
                    }
                }

                ++res.nodes_explored;
                res.explored_bwd.push_back(v);

                for (uint32_t i = down_offsets_view[v]; i < down_offsets_view[v + 1]; ++i) {
                    const CHEdge& e = down_edges_view[i];
                    const double nd = d + static_cast<double>(e.weight);
                    if (nd < ws.dist_b[e.target]) {
                        if (!std::isfinite(ws.dist_b[e.target])) {
                            ws.touched_b.push_back(e.target);
                        }
                        ws.dist_b[e.target] = nd;
                        ws.parent_b_node[e.target] = v;
                        ws.parent_b_edge[e.target] = e.raw_edge_id;
                        pq_b.push({nd, e.target});

                        if (std::isfinite(ws.dist_f[e.target])) {
                            const double total = ws.dist_f[e.target] + nd;
                            if (total < best_mu) {
                                best_mu = total;
                                meet_node = e.target;
                            }
                        }
                    }
                }
            }
        }

        if (meet_node == NONE || !std::isfinite(best_mu)) {
            ws.reset();
            return res;
        }

        res.found = true;
        res.cost = best_mu;

        std::vector<uint32_t> up_raw;
        uint32_t curr = meet_node;
        while (curr != start_node && ws.parent_f_edge[curr] != NONE) {
            up_raw.push_back(ws.parent_f_edge[curr]);
            curr = ws.parent_f_node[curr];
        }
        std::reverse(up_raw.begin(), up_raw.end());
        for (uint32_t rid : up_raw) {
            unpack_recursive(rid, res.unpacked_edges);
        }

        curr = meet_node;
        while (curr != end_node && ws.parent_b_edge[curr] != NONE) {
            unpack_recursive(ws.parent_b_edge[curr], res.unpacked_edges);
            curr = ws.parent_b_node[curr];
        }

        ws.reset();
        return res;
    }

    double verify_up_down_cost(
        uint32_t start_node,
        uint32_t end_node,
        std::vector<uint32_t>* unpacked_edges = nullptr
    ) const {
        CHQueryResult res = query(start_node, end_node, true);
        if (unpacked_edges != nullptr) {
            *unpacked_edges = std::move(res.unpacked_edges);
        }
        return res.cost;
    }
};

class CHArchive {
private:
    const uint8_t* mapped_data = nullptr;
    size_t mapped_size = 0;
    double mmap_load_us = 0.0;

    void close_mapping() noexcept {
        if (mapped_data != nullptr && mapped_size > 0) {
            ::munmap(const_cast<uint8_t*>(mapped_data), mapped_size);
        }
        mapped_data = nullptr;
        mapped_size = 0;
    }

    static void write_section(std::ofstream& out, const ContractionHierarchy& ch) {
        const auto ranks = ch.ranks();
        const auto order = ch.order();
        const auto raw = ch.raw_edges();
        const auto up_off = ch.forward_offsets();
        const auto up_ed = ch.forward_edges();
        const auto dn_off = ch.backward_offsets();
        const auto dn_ed = ch.backward_edges();

        out.write(reinterpret_cast<const char*>(ranks.data()),
                  static_cast<std::streamsize>(ranks.size() * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(order.data()),
                  static_cast<std::streamsize>(order.size() * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(raw.data()),
                  static_cast<std::streamsize>(raw.size() * sizeof(RawCHEdge)));
        out.write(reinterpret_cast<const char*>(up_off.data()),
                  static_cast<std::streamsize>(up_off.size() * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(up_ed.data()),
                  static_cast<std::streamsize>(up_ed.size() * sizeof(CHEdge)));
        out.write(reinterpret_cast<const char*>(dn_off.data()),
                  static_cast<std::streamsize>(dn_off.size() * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(dn_ed.data()),
                  static_cast<std::streamsize>(dn_ed.size() * sizeof(CHEdge)));
    }

    static size_t section_bytes(size_t n, uint32_t n_raw, uint32_t n_up, uint32_t n_dn) noexcept {
        return n * sizeof(uint32_t) +
               n * sizeof(uint32_t) +
               static_cast<size_t>(n_raw) * sizeof(RawCHEdge) +
               (n + 1) * sizeof(uint32_t) +
               static_cast<size_t>(n_up) * sizeof(CHEdge) +
               (n + 1) * sizeof(uint32_t) +
               static_cast<size_t>(n_dn) * sizeof(CHEdge);
    }

    static size_t bind_section(
        const uint8_t* base,
        size_t offset,
        size_t n,
        uint32_t n_raw,
        uint32_t n_up,
        uint32_t n_dn,
        uint32_t orig_edges,
        uint32_t shortcut_edges,
        uint32_t max_level,
        double load_ms,
        ContractionHierarchy& out_ch
    ) noexcept {
        const auto ranks_span = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(base + offset), n
        );
        offset += n * sizeof(uint32_t);

        const auto order_span = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(base + offset), n
        );
        offset += n * sizeof(uint32_t);

        const auto raw_span = std::span<const RawCHEdge>(
            reinterpret_cast<const RawCHEdge*>(base + offset), n_raw
        );
        offset += static_cast<size_t>(n_raw) * sizeof(RawCHEdge);

        const auto up_off_span = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(base + offset), n + 1
        );
        offset += (n + 1) * sizeof(uint32_t);

        const auto up_ed_span = std::span<const CHEdge>(
            reinterpret_cast<const CHEdge*>(base + offset), n_up
        );
        offset += static_cast<size_t>(n_up) * sizeof(CHEdge);

        const auto dn_off_span = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(base + offset), n + 1
        );
        offset += (n + 1) * sizeof(uint32_t);

        const auto dn_ed_span = std::span<const CHEdge>(
            reinterpret_cast<const CHEdge*>(base + offset), n_dn
        );
        offset += static_cast<size_t>(n_dn) * sizeof(CHEdge);

        CHStats st{};
        st.num_nodes = n;
        st.original_edges = orig_edges;
        st.shortcut_edges = shortcut_edges;
        st.up_edge_count = n_up;
        st.down_edge_count = n_dn;
        st.max_level = max_level;
        st.build_time_ms = load_ms;
        st.loaded_from_mmap = true;

        out_ch.bind_mapped_views(
            st, ranks_span, order_span, raw_span,
            up_off_span, up_ed_span, dn_off_span, dn_ed_span
        );
        return offset;
    }

public:
    CHArchive() = default;
    ~CHArchive() {
        close_mapping();
    }

    CHArchive(const CHArchive&) = delete;
    CHArchive& operator=(const CHArchive&) = delete;

    CHArchive(CHArchive&& other) noexcept
        : mapped_data(other.mapped_data),
          mapped_size(other.mapped_size),
          mmap_load_us(other.mmap_load_us) {
        other.mapped_data = nullptr;
        other.mapped_size = 0;
    }

    CHArchive& operator=(CHArchive&& other) noexcept {
        if (this != &other) {
            close_mapping();
            mapped_data = other.mapped_data;
            mapped_size = other.mapped_size;
            mmap_load_us = other.mmap_load_us;
            other.mapped_data = nullptr;
            other.mapped_size = 0;
        }
        return *this;
    }

    static uint64_t compute_graph_fingerprint(const Graph& graph) noexcept {
        uint64_t hash = 14695981039346656037ULL;
        auto mix_bytes = [&](const void* ptr, size_t len) {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < len; ++i) {
                hash ^= static_cast<uint64_t>(p[i]);
                hash *= 1099511628211ULL;
            }
        };

        const uint64_t n = graph.nodes.size();
        const uint64_t m = graph.edges.size();
        mix_bytes(&n, sizeof(n));
        mix_bytes(&m, sizeof(m));

        if (!graph.offsets.empty()) {
            mix_bytes(graph.offsets.data(), graph.offsets.size() * sizeof(uint32_t));
        }
        if (!graph.edges.empty()) {
            mix_bytes(graph.edges.data(), graph.edges.size() * sizeof(Edge));
        }
        return hash;
    }

    static void save_to_binary(
        const std::string& filepath,
        const Graph& graph,
        const ContractionHierarchy& ch_time,
        const ContractionHierarchy& ch_dist
    ) {
        const std::string tmp_path = filepath + ".tmp";
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to open CH cache for writing: " + tmp_path);
        }

        const CHStats& st_t = ch_time.stats();
        const CHStats& st_d = ch_dist.stats();

        CHFileHeader hdr{};
        std::memcpy(hdr.magic, "MTRC", 4);
        hdr.version = 1;
        hdr.num_nodes = static_cast<uint32_t>(graph.nodes.size());
        hdr.graph_num_edges = static_cast<uint32_t>(graph.edges.size());
        hdr.graph_fingerprint = compute_graph_fingerprint(graph);

        hdr.time_raw_edges = static_cast<uint32_t>(ch_time.raw_edges().size());
        hdr.time_up_edges = static_cast<uint32_t>(ch_time.forward_edges().size());
        hdr.time_down_edges = static_cast<uint32_t>(ch_time.backward_edges().size());
        hdr.time_orig_edges = static_cast<uint32_t>(st_t.original_edges);
        hdr.time_shortcut_edges = static_cast<uint32_t>(st_t.shortcut_edges);
        hdr.time_max_level = st_t.max_level;

        hdr.dist_raw_edges = static_cast<uint32_t>(ch_dist.raw_edges().size());
        hdr.dist_up_edges = static_cast<uint32_t>(ch_dist.forward_edges().size());
        hdr.dist_down_edges = static_cast<uint32_t>(ch_dist.backward_edges().size());
        hdr.dist_orig_edges = static_cast<uint32_t>(st_d.original_edges);
        hdr.dist_shortcut_edges = static_cast<uint32_t>(st_d.shortcut_edges);
        hdr.dist_max_level = st_d.max_level;

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(CHFileHeader));
        write_section(out, ch_time);
        write_section(out, ch_dist);
        out.flush();

        if (!out) {
            out.close();
            std::remove(tmp_path.c_str());
            throw std::runtime_error("Failed writing MTRC v1 binary data to: " + tmp_path);
        }
        out.close();

        if (std::rename(tmp_path.c_str(), filepath.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            throw std::runtime_error("Failed to finalize CH binary archive: " + filepath);
        }
    }

    bool load_from_binary(
        const std::string& filepath,
        const Graph& graph,
        ContractionHierarchy& out_time,
        ContractionHierarchy& out_dist
    ) {
        close_mapping();
        auto t0 = std::chrono::high_resolution_clock::now();

        const int fd = ::open(filepath.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(CHFileHeader))) {
            ::close(fd);
            return false;
        }

        const size_t file_bytes = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);

        if (ptr == MAP_FAILED) {
            return false;
        }

        mapped_data = static_cast<const uint8_t*>(ptr);
        mapped_size = file_bytes;
        ::madvise(const_cast<uint8_t*>(mapped_data), mapped_size, MADV_WILLNEED);

        const auto* hdr = reinterpret_cast<const CHFileHeader*>(mapped_data);
        if (std::strncmp(hdr->magic, "MTRC", 4) != 0 ||
            hdr->version != 1 ||
            hdr->num_nodes != static_cast<uint32_t>(graph.nodes.size()) ||
            hdr->graph_num_edges != static_cast<uint32_t>(graph.edges.size()) ||
            hdr->graph_fingerprint != compute_graph_fingerprint(graph)) {
            close_mapping();
            return false;
        }

        const size_t n = hdr->num_nodes;
        const size_t expected_bytes =
            sizeof(CHFileHeader) +
            section_bytes(n, hdr->time_raw_edges, hdr->time_up_edges, hdr->time_down_edges) +
            section_bytes(n, hdr->dist_raw_edges, hdr->dist_up_edges, hdr->dist_down_edges);

        if (mapped_size < expected_bytes) {
            close_mapping();
            return false;
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        mmap_load_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double load_ms = mmap_load_us / 1000.0;

        size_t offset = sizeof(CHFileHeader);
        offset = bind_section(
            mapped_data, offset, n,
            hdr->time_raw_edges, hdr->time_up_edges, hdr->time_down_edges,
            hdr->time_orig_edges, hdr->time_shortcut_edges, hdr->time_max_level,
            load_ms, out_time
        );
        bind_section(
            mapped_data, offset, n,
            hdr->dist_raw_edges, hdr->dist_up_edges, hdr->dist_down_edges,
            hdr->dist_orig_edges, hdr->dist_shortcut_edges, hdr->dist_max_level,
            load_ms, out_dist
        );

        return true;
    }

    double get_mmap_load_us() const noexcept {
        return mmap_load_us;
    }

    size_t get_mapped_bytes() const noexcept {
        return mapped_size;
    }
};