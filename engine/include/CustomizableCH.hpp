#pragma once

#include "Graph.hpp"
#include "TrafficManager.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

struct CCHStats {
    double topology_build_ms = 0.0;
    double last_customize_ms = 0.0;
    size_t total_arcs = 0;
    size_t shortcut_arcs = 0;
    size_t lower_triangles = 0;
    uint32_t max_up_degree = 0;
};

struct CCHQueryResult {
    bool found = false;
    uint32_t nodes_explored = 0;
    std::vector<uint32_t> explored_fwd;
    std::vector<uint32_t> explored_bwd;
    std::vector<uint32_t> unpacked_edges;
};

class CustomizableCH {
private:
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

    struct LowerTriangle {
        uint32_t x;
        uint32_t arc_xa;
        uint32_t arc_xb;
        uint32_t arc_ab;
    };

    struct QueryScratch {
        std::vector<float> dist_f;
        std::vector<float> dist_b;
        std::vector<uint32_t> parent_arc_f;
        std::vector<uint32_t> parent_arc_b;
        std::vector<uint8_t> settled_f;
        std::vector<uint8_t> settled_b;
        std::vector<uint32_t> touched_f;
        std::vector<uint32_t> touched_b;

        void ensure_size(size_t n) {
            if (dist_f.size() != n) {
                constexpr float INF = std::numeric_limits<float>::infinity();
                dist_f.assign(n, INF);
                dist_b.assign(n, INF);
                parent_arc_f.assign(n, NONE);
                parent_arc_b.assign(n, NONE);
                settled_f.assign(n, 0);
                settled_b.assign(n, 0);
            }
        }

        void reset() {
            constexpr float INF = std::numeric_limits<float>::infinity();
            for (uint32_t u : touched_f) {
                dist_f[u] = INF;
                parent_arc_f[u] = NONE;
                settled_f[u] = 0;
            }
            for (uint32_t u : touched_b) {
                dist_b[u] = INF;
                parent_arc_b[u] = NONE;
                settled_b[u] = 0;
            }
            touched_f.clear();
            touched_b.clear();
        }
    };

    uint32_t num_nodes = 0;
    uint32_t num_arcs = 0;

    std::vector<uint32_t> rank;
    std::vector<uint32_t> order;

    std::vector<uint32_t> up_offsets;
    std::vector<uint32_t> arc_from;
    std::vector<uint32_t> arc_to;

    std::vector<uint32_t> down_offsets;
    std::vector<uint32_t> down_arcs;

    std::vector<uint32_t> up_orig_offsets;
    std::vector<uint32_t> up_orig_edges;
    std::vector<uint32_t> down_orig_offsets;
    std::vector<uint32_t> down_orig_edges;

    std::vector<LowerTriangle> triangles;

    std::vector<float> up_w;
    std::vector<float> down_w;
    std::vector<uint32_t> up_mid;
    std::vector<uint32_t> down_mid;
    std::vector<uint32_t> up_orig_best;
    std::vector<uint32_t> down_orig_best;

    CCHStats stats_;

    uint32_t find_arc(uint32_t u, uint32_t v) const noexcept {
        const uint32_t begin = up_offsets[u];
        const uint32_t end = up_offsets[u + 1];
        auto it = std::lower_bound(arc_to.begin() + begin, arc_to.begin() + end, v);
        if (it != arc_to.begin() + end && *it == v) {
            return static_cast<uint32_t>(it - arc_to.begin());
        }
        return NONE;
    }

    static float edge_weight(
        const Graph& graph,
        const TrafficManager* traffic_mgr,
        uint32_t edge_idx,
        bool fastest_time
    ) noexcept {
        const Edge& e = graph.edges[edge_idx];
        if (fastest_time) {
            const float mult = (traffic_mgr != nullptr) ? traffic_mgr->multiplier(edge_idx) : 1.0f;
            return e.travel_time_s * mult;
        }
        return e.distance_m;
    }

    void unpack_arc(uint32_t arc_id, bool is_up, std::vector<uint32_t>& out_edges) const {
        std::vector<std::pair<uint32_t, bool>> stk;
        stk.reserve(32);
        stk.push_back({arc_id, is_up});

        while (!stk.empty()) {
            auto [cur_arc, cur_up] = stk.back();
            stk.pop_back();

            const uint32_t mid = cur_up ? up_mid[cur_arc] : down_mid[cur_arc];
            if (mid == NONE) {
                const uint32_t orig_e = cur_up ? up_orig_best[cur_arc] : down_orig_best[cur_arc];
                if (orig_e != NONE) {
                    out_edges.push_back(orig_e);
                }
                continue;
            }

            const uint32_t a = arc_from[cur_arc];
            const uint32_t b = arc_to[cur_arc];
            const uint32_t arc_xa = find_arc(mid, a);
            const uint32_t arc_xb = find_arc(mid, b);

            if (cur_up) {
                stk.push_back({arc_xb, true});
                stk.push_back({arc_xa, false});
            } else {
                stk.push_back({arc_xa, true});
                stk.push_back({arc_xb, false});
            }
        }
    }

public:
    void build_topology(const Graph& graph) {
        const auto t0 = std::chrono::high_resolution_clock::now();

        num_nodes = static_cast<uint32_t>(graph.nodes.size());
        const uint32_t m = static_cast<uint32_t>(graph.edges.size());
        stats_ = CCHStats{};

        if (num_nodes == 0) {
            return;
        }

        std::vector<std::vector<uint32_t>> adj(num_nodes);
        for (uint32_t u = 0; u < num_nodes; ++u) {
            for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                const uint32_t v = graph.edges[e].target;
                if (u != v) {
                    adj[u].push_back(v);
                    adj[v].push_back(u);
                }
            }
        }
        for (uint32_t u = 0; u < num_nodes; ++u) {
            std::sort(adj[u].begin(), adj[u].end());
            adj[u].erase(std::unique(adj[u].begin(), adj[u].end()), adj[u].end());
        }

        rank.assign(num_nodes, NONE);
        order.resize(num_nodes);
        std::vector<uint32_t> contracted_nb(num_nodes, 0);
        std::vector<std::vector<uint32_t>> up_adj(num_nodes);

        using PQItem = std::pair<uint32_t, uint32_t>;
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
        for (uint32_t u = 0; u < num_nodes; ++u) {
            pq.push({static_cast<uint32_t>(adj[u].size()), u});
        }

        uint32_t step = 0;
        std::vector<uint32_t> merged_buf;

        while (!pq.empty()) {
            auto [prio, x] = pq.top();
            pq.pop();

            if (rank[x] != NONE) {
                continue;
            }
            const uint32_t cur_prio = static_cast<uint32_t>(adj[x].size()) + contracted_nb[x];
            if (prio != cur_prio) {
                pq.push({cur_prio, x});
                continue;
            }

            rank[x] = step;
            order[step] = x;
            ++step;

            std::vector<uint32_t> neighbors = std::move(adj[x]);
            adj[x].clear();
            adj[x].shrink_to_fit();

            for (uint32_t u : neighbors) {
                auto& au = adj[u];
                auto it = std::lower_bound(au.begin(), au.end(), x);
                if (it != au.end() && *it == x) {
                    au.erase(it);
                }
                ++contracted_nb[u];
            }

            const size_t deg = neighbors.size();
            for (size_t i = 0; i < deg; ++i) {
                const uint32_t u = neighbors[i];
                auto& au = adj[u];

                merged_buf.clear();
                merged_buf.reserve(au.size() + deg);
                size_t p1 = 0;
                size_t p2 = 0;
                while (p1 < au.size() && p2 < deg) {
                    if (p2 == i) {
                        ++p2;
                        continue;
                    }
                    if (au[p1] < neighbors[p2]) {
                        merged_buf.push_back(au[p1++]);
                    } else if (neighbors[p2] < au[p1]) {
                        merged_buf.push_back(neighbors[p2++]);
                    } else {
                        merged_buf.push_back(au[p1++]);
                        ++p2;
                    }
                }
                while (p1 < au.size()) {
                    merged_buf.push_back(au[p1++]);
                }
                while (p2 < deg) {
                    if (p2 != i) {
                        merged_buf.push_back(neighbors[p2]);
                    }
                    ++p2;
                }
                au.swap(merged_buf);
                pq.push({static_cast<uint32_t>(au.size()) + contracted_nb[u], u});
            }

            up_adj[x] = std::move(neighbors);
        }

        up_offsets.assign(num_nodes + 1, 0);
        for (uint32_t u = 0; u < num_nodes; ++u) {
            const uint32_t deg = static_cast<uint32_t>(up_adj[u].size());
            up_offsets[u + 1] = up_offsets[u] + deg;
            stats_.max_up_degree = std::max(stats_.max_up_degree, deg);
        }

        num_arcs = up_offsets[num_nodes];
        arc_from.resize(num_arcs);
        arc_to.resize(num_arcs);

        for (uint32_t u = 0; u < num_nodes; ++u) {
            uint32_t pos = up_offsets[u];
            for (uint32_t v : up_adj[u]) {
                arc_from[pos] = u;
                arc_to[pos] = v;
                ++pos;
            }
            up_adj[u].clear();
            up_adj[u].shrink_to_fit();
        }

        down_offsets.assign(num_nodes + 1, 0);
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            ++down_offsets[arc_to[arc] + 1];
        }
        for (uint32_t u = 0; u < num_nodes; ++u) {
            down_offsets[u + 1] += down_offsets[u];
        }
        down_arcs.resize(num_arcs);
        std::vector<uint32_t> down_cursor(down_offsets.begin(), down_offsets.begin() + num_nodes);
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            const uint32_t v = arc_to[arc];
            down_arcs[down_cursor[v]++] = arc;
        }

        std::vector<std::pair<uint32_t, uint32_t>> up_pairs;
        std::vector<std::pair<uint32_t, uint32_t>> down_pairs;
        up_pairs.reserve(m);
        down_pairs.reserve(m);

        for (uint32_t e = 0; e < m; ++e) {
            const uint32_t u = graph.edge_sources[e];
            const uint32_t v = graph.edges[e].target;
            if (u == v) {
                continue;
            }
            if (rank[u] < rank[v]) {
                const uint32_t arc = find_arc(u, v);
                if (arc != NONE) {
                    up_pairs.push_back({arc, e});
                }
            } else {
                const uint32_t arc = find_arc(v, u);
                if (arc != NONE) {
                    down_pairs.push_back({arc, e});
                }
            }
        }

        std::sort(up_pairs.begin(), up_pairs.end());
        std::sort(down_pairs.begin(), down_pairs.end());

        up_orig_offsets.assign(num_arcs + 1, 0);
        up_orig_edges.resize(up_pairs.size());
        for (size_t i = 0; i < up_pairs.size(); ++i) {
            ++up_orig_offsets[up_pairs[i].first + 1];
            up_orig_edges[i] = up_pairs[i].second;
        }
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            up_orig_offsets[arc + 1] += up_orig_offsets[arc];
        }

        down_orig_offsets.assign(num_arcs + 1, 0);
        down_orig_edges.resize(down_pairs.size());
        for (size_t i = 0; i < down_pairs.size(); ++i) {
            ++down_orig_offsets[down_pairs[i].first + 1];
            down_orig_edges[i] = down_pairs[i].second;
        }
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            down_orig_offsets[arc + 1] += down_orig_offsets[arc];
        }

        size_t shortcuts = 0;
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            const bool has_up = (up_orig_offsets[arc] < up_orig_offsets[arc + 1]);
            const bool has_down = (down_orig_offsets[arc] < down_orig_offsets[arc + 1]);
            if (!has_up && !has_down) {
                ++shortcuts;
            }
        }

        triangles.clear();
        for (uint32_t s = 0; s < num_nodes; ++s) {
            const uint32_t x = order[s];
            const uint32_t begin = up_offsets[x];
            const uint32_t end = up_offsets[x + 1];

            for (uint32_t i = begin; i < end; ++i) {
                const uint32_t a = arc_to[i];
                for (uint32_t j = i + 1; j < end; ++j) {
                    const uint32_t b = arc_to[j];
                    if (rank[a] < rank[b]) {
                        const uint32_t arc_ab = find_arc(a, b);
                        if (arc_ab != NONE) {
                            triangles.push_back({x, i, j, arc_ab});
                        }
                    } else {
                        const uint32_t arc_ba = find_arc(b, a);
                        if (arc_ba != NONE) {
                            triangles.push_back({x, j, i, arc_ba});
                        }
                    }
                }
            }
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        stats_.topology_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.total_arcs = num_arcs;
        stats_.shortcut_arcs = shortcuts;
        stats_.lower_triangles = triangles.size();
    }

    void customize(
        const Graph& graph,
        const TrafficManager* traffic_mgr,
        bool fastest_time = true
    ) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        constexpr float INF = std::numeric_limits<float>::infinity();

        up_w.assign(num_arcs, INF);
        down_w.assign(num_arcs, INF);
        up_mid.assign(num_arcs, NONE);
        down_mid.assign(num_arcs, NONE);
        up_orig_best.assign(num_arcs, NONE);
        down_orig_best.assign(num_arcs, NONE);

        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            for (uint32_t idx = up_orig_offsets[arc]; idx < up_orig_offsets[arc + 1]; ++idx) {
                const uint32_t e = up_orig_edges[idx];
                const float w = edge_weight(graph, traffic_mgr, e, fastest_time);
                if (w < up_w[arc]) {
                    up_w[arc] = w;
                    up_orig_best[arc] = e;
                }
            }
            for (uint32_t idx = down_orig_offsets[arc]; idx < down_orig_offsets[arc + 1]; ++idx) {
                const uint32_t e = down_orig_edges[idx];
                const float w = edge_weight(graph, traffic_mgr, e, fastest_time);
                if (w < down_w[arc]) {
                    down_w[arc] = w;
                    down_orig_best[arc] = e;
                }
            }
        }

        for (const LowerTriangle& tri : triangles) {
            const float d_ax = down_w[tri.arc_xa];
            const float u_xb = up_w[tri.arc_xb];
            if (std::isfinite(d_ax) && std::isfinite(u_xb)) {
                const float cand_up = d_ax + u_xb;
                if (cand_up < up_w[tri.arc_ab]) {
                    up_w[tri.arc_ab] = cand_up;
                    up_mid[tri.arc_ab] = tri.x;
                }
            }

            const float d_bx = down_w[tri.arc_xb];
            const float u_xa = up_w[tri.arc_xa];
            if (std::isfinite(d_bx) && std::isfinite(u_xa)) {
                const float cand_down = d_bx + u_xa;
                if (cand_down < down_w[tri.arc_ab]) {
                    down_w[tri.arc_ab] = cand_down;
                    down_mid[tri.arc_ab] = tri.x;
                }
            }
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        stats_.last_customize_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    CCHQueryResult query(
        uint32_t start,
        uint32_t goal,
        bool use_stall_on_demand = true
    ) const {
        CCHQueryResult res;
        if (start >= num_nodes || goal >= num_nodes || up_w.empty()) {
            return res;
        }
        if (start == goal) {
            res.found = true;
            res.nodes_explored = 1;
            res.explored_fwd.push_back(start);
            return res;
        }

        thread_local QueryScratch scratch;
        scratch.ensure_size(num_nodes);

        auto touch_f = [&](uint32_t u) {
            if (!std::isfinite(scratch.dist_f[u]) && !scratch.settled_f[u]) {
                scratch.touched_f.push_back(u);
            }
        };
        auto touch_b = [&](uint32_t u) {
            if (!std::isfinite(scratch.dist_b[u]) && !scratch.settled_b[u]) {
                scratch.touched_b.push_back(u);
            }
        };

        using State = std::pair<float, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_f;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq_b;

        touch_f(start);
        scratch.dist_f[start] = 0.0f;
        pq_f.push({0.0f, start});

        touch_b(goal);
        scratch.dist_b[goal] = 0.0f;
        pq_b.push({0.0f, goal});

        constexpr float INF = std::numeric_limits<float>::infinity();
        float best_mu = INF;
        uint32_t meet_node = NONE;
        bool forward_turn = true;

        while (!pq_f.empty() || !pq_b.empty()) {
            const float top_f = pq_f.empty() ? INF : pq_f.top().first;
            const float top_b = pq_b.empty() ? INF : pq_b.top().first;
            if (top_f >= best_mu && top_b >= best_mu) {
                break;
            }

            if (pq_b.empty() || (!pq_f.empty() && forward_turn)) {
                auto [d, u] = pq_f.top();
                pq_f.pop();

                if (d > scratch.dist_f[u] || scratch.settled_f[u]) {
                    forward_turn = !pq_b.empty();
                    continue;
                }
                scratch.settled_f[u] = 1;
                ++res.nodes_explored;
                res.explored_fwd.push_back(u);

                if (std::isfinite(scratch.dist_b[u])) {
                    const float cand = d + scratch.dist_b[u];
                    if (cand < best_mu) {
                        best_mu = cand;
                        meet_node = u;
                    }
                }

                bool stalled = false;
                if (use_stall_on_demand) {
                    for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                        const float dw = down_w[arc];
                        if (!std::isfinite(dw)) {
                            continue;
                        }
                        const uint32_t w = arc_to[arc];
                        if (scratch.dist_f[w] + dw < d) {
                            stalled = true;
                            break;
                        }
                    }
                }

                if (!stalled) {
                    for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                        const float uw = up_w[arc];
                        if (!std::isfinite(uw)) {
                            continue;
                        }
                        const uint32_t v = arc_to[arc];
                        const float nd = d + uw;
                        if (nd < scratch.dist_f[v]) {
                            touch_f(v);
                            scratch.dist_f[v] = nd;
                            scratch.parent_arc_f[v] = arc;
                            pq_f.push({nd, v});
                            if (std::isfinite(scratch.dist_b[v]) && nd + scratch.dist_b[v] < best_mu) {
                                best_mu = nd + scratch.dist_b[v];
                                meet_node = v;
                            }
                        }
                    }
                }
            } else {
                auto [d, u] = pq_b.top();
                pq_b.pop();

                if (d > scratch.dist_b[u] || scratch.settled_b[u]) {
                    forward_turn = true;
                    continue;
                }
                scratch.settled_b[u] = 1;
                ++res.nodes_explored;
                res.explored_bwd.push_back(u);

                if (std::isfinite(scratch.dist_f[u])) {
                    const float cand = scratch.dist_f[u] + d;
                    if (cand < best_mu) {
                        best_mu = cand;
                        meet_node = u;
                    }
                }

                bool stalled = false;
                if (use_stall_on_demand) {
                    for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                        const float uw = up_w[arc];
                        if (!std::isfinite(uw)) {
                            continue;
                        }
                        const uint32_t w = arc_to[arc];
                        if (scratch.dist_b[w] + uw < d) {
                            stalled = true;
                            break;
                        }
                    }
                }

                if (!stalled) {
                    for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                        const float dw = down_w[arc];
                        if (!std::isfinite(dw)) {
                            continue;
                        }
                        const uint32_t v = arc_to[arc];
                        const float nd = d + dw;
                        if (nd < scratch.dist_b[v]) {
                            touch_b(v);
                            scratch.dist_b[v] = nd;
                            scratch.parent_arc_b[v] = arc;
                            pq_b.push({nd, v});
                            if (std::isfinite(scratch.dist_f[v]) && scratch.dist_f[v] + nd < best_mu) {
                                best_mu = scratch.dist_f[v] + nd;
                                meet_node = v;
                            }
                        }
                    }
                }
            }

            forward_turn = !forward_turn;
        }

        if (meet_node == NONE || !std::isfinite(best_mu)) {
            scratch.reset();
            return res;
        }

        std::vector<uint32_t> fwd_arcs;
        uint32_t cur = meet_node;
        while (cur != start) {
            const uint32_t arc = scratch.parent_arc_f[cur];
            if (arc == NONE) {
                break;
            }
            fwd_arcs.push_back(arc);
            cur = arc_from[arc];
        }
        std::reverse(fwd_arcs.begin(), fwd_arcs.end());

        std::vector<uint32_t> bwd_arcs;
        cur = meet_node;
        while (cur != goal) {
            const uint32_t arc = scratch.parent_arc_b[cur];
            if (arc == NONE) {
                break;
            }
            bwd_arcs.push_back(arc);
            cur = arc_from[arc];
        }

        scratch.reset();

        res.found = true;
        for (uint32_t arc : fwd_arcs) {
            unpack_arc(arc, true, res.unpacked_edges);
        }
        for (uint32_t arc : bwd_arcs) {
            unpack_arc(arc, false, res.unpacked_edges);
        }
        return res;
    }

    const CCHStats& stats() const noexcept {
        return stats_;
    }
};