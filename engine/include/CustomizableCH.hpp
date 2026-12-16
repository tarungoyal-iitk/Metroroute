#pragma once

#include "Graph.hpp"
#include "TrafficManager.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

struct CCHStats {
    double topology_build_ms = 0.0;
    double topology_mmap_us = 0.0;
    double last_customize_ms = 0.0;
    size_t total_arcs = 0;
    size_t shortcut_arcs = 0;
    size_t lower_triangles = 0;
    size_t archive_bytes = 0;
    uint32_t max_up_degree = 0;
    uint32_t worker_threads = 1;
    uint32_t parallel_levels = 0;
    bool loaded_from_mmap = false;
};

class CustomizableCH {
public:
    struct LowerTriangle {
        uint32_t x;
        uint32_t arc_xa;
        uint32_t arc_xb;
        uint32_t arc_ab;
    };

private:
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
    static constexpr char MAGIC[8] = {'C', 'C', 'H', 'T', 'O', 'P', 'O', '1'};

    struct BinaryHeader {
        char magic[8];
        uint64_t num_nodes;
        uint64_t num_edges;
        uint64_t num_arcs;
        uint64_t shortcut_arcs;
        uint64_t max_up_degree;
        uint64_t num_up_orig;
        uint64_t num_down_orig;
        uint64_t num_triangles;
        uint64_t graph_checksum;
    };

    struct MappedRegion {
        void* addr = nullptr;
        size_t length = 0;

        MappedRegion() = default;
        MappedRegion(const MappedRegion&) = delete;
        MappedRegion& operator=(const MappedRegion&) = delete;

        MappedRegion(MappedRegion&& other) noexcept
            : addr(other.addr), length(other.length) {
            other.addr = nullptr;
            other.length = 0;
        }

        MappedRegion& operator=(MappedRegion&& other) noexcept {
            if (this != &other) {
                reset();
                addr = other.addr;
                length = other.length;
                other.addr = nullptr;
                other.length = 0;
            }
            return *this;
        }

        void reset() noexcept {
            if (addr != nullptr && length > 0) {
                ::munmap(addr, length);
            }
            addr = nullptr;
            length = 0;
        }

        ~MappedRegion() {
            reset();
        }
    };

    struct ParallelPool {
        std::mutex mtx;
        std::condition_variable cv_start;
        std::condition_variable cv_done;
        std::vector<std::jthread> threads;
        std::function<void(size_t)> task_fn;
        size_t total_workers = 1;
        std::atomic<size_t> active_workers{0};
        std::atomic<uint64_t> generation{0};
        std::atomic<bool> stop{false};

        explicit ParallelPool(size_t requested_threads = 0) {
            const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
            total_workers = (requested_threads > 0)
                ? requested_threads
                : std::min<size_t>(8, hw);
            if (total_workers > 1) {
                threads.reserve(total_workers - 1);
                for (size_t tid = 1; tid < total_workers; ++tid) {
                    threads.emplace_back([this, tid]() { worker_loop(tid); });
                }
            }
        }

        ~ParallelPool() {
            {
                std::lock_guard<std::mutex> lock(mtx);
                stop.store(true, std::memory_order_release);
                generation.fetch_add(1, std::memory_order_release);
            }
            cv_start.notify_all();
        }

        void worker_loop(size_t tid) {
            uint64_t my_gen = 0;
            while (true) {
                uint32_t spins = 0;
                while (generation.load(std::memory_order_acquire) == my_gen &&
                       !stop.load(std::memory_order_acquire)) {
                    if (++spins < 4000) {
                        std::this_thread::yield();
                    } else {
                        std::unique_lock<std::mutex> lock(mtx);
                        cv_start.wait(lock, [&]() {
                            return stop.load(std::memory_order_acquire) ||
                                   generation.load(std::memory_order_acquire) != my_gen;
                        });
                        break;
                    }
                }
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                my_gen = generation.load(std::memory_order_acquire);
                task_fn(tid);

                if (active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lock(mtx);
                    cv_done.notify_one();
                }
            }
        }

        template <typename Fn>
        void run(Fn&& fn) {
            if (total_workers <= 1) {
                fn(0);
                return;
            }
            task_fn = std::forward<Fn>(fn);
            active_workers.store(total_workers - 1, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_release);
            cv_start.notify_all();

            fn(0);

            uint32_t spins = 0;
            while (active_workers.load(std::memory_order_acquire) != 0) {
                if (++spins < 4000) {
                    std::this_thread::yield();
                } else {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv_done.wait(lock, [&]() {
                        return active_workers.load(std::memory_order_acquire) == 0;
                    });
                    break;
                }
            }
            task_fn = nullptr;
        }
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
    uint32_t num_edges_cached = 0;
    uint32_t num_arcs = 0;
    uint64_t cached_checksum = 0;

    std::vector<uint32_t> rank_vec;
    std::vector<uint32_t> up_offsets_vec;
    std::vector<uint32_t> arc_from_vec;
    std::vector<uint32_t> arc_to_vec;
    std::vector<uint32_t> up_orig_offsets_vec;
    std::vector<uint32_t> up_orig_edges_vec;
    std::vector<uint32_t> down_orig_offsets_vec;
    std::vector<uint32_t> down_orig_edges_vec;
    std::vector<LowerTriangle> triangles_vec;

    MappedRegion mapped;

    std::span<const uint32_t> rank;
    std::span<const uint32_t> up_offsets;
    std::span<const uint32_t> arc_from;
    std::span<const uint32_t> arc_to;
    std::span<const uint32_t> up_orig_offsets;
    std::span<const uint32_t> up_orig_edges;
    std::span<const uint32_t> down_orig_offsets;
    std::span<const uint32_t> down_orig_edges;
    std::span<const LowerTriangle> triangles;

    // Cache-aligned, node-level sorted triangles for register-accumulated parallel customization
    std::vector<uint32_t> level_tri_offsets;
    std::vector<LowerTriangle> scheduled_tris;
    mutable std::unique_ptr<ParallelPool> pool;

    std::vector<float> up_w;
    std::vector<float> down_w;
    std::vector<uint32_t> up_mid;
    std::vector<uint32_t> down_mid;
    std::vector<uint32_t> up_orig_best;
    std::vector<uint32_t> down_orig_best;

    CCHStats stats_;

    static constexpr size_t align8(size_t bytes) noexcept {
        return (bytes + 7u) & ~size_t{7u};
    }

    static uint64_t compute_graph_checksum(const Graph& graph) noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(graph.nodes.size());
        mix(graph.edges.size());
        if (!graph.edges.empty()) {
            mix(graph.edges.front().target);
            mix(graph.edges.back().target);
            mix(graph.edge_sources.front());
            mix(graph.edge_sources.back());
        }
        return h;
    }

    void clear_owned_vectors() {
        rank_vec.clear();
        rank_vec.shrink_to_fit();
        up_offsets_vec.clear();
        up_offsets_vec.shrink_to_fit();
        arc_from_vec.clear();
        arc_from_vec.shrink_to_fit();
        arc_to_vec.clear();
        arc_to_vec.shrink_to_fit();
        up_orig_offsets_vec.clear();
        up_orig_offsets_vec.shrink_to_fit();
        up_orig_edges_vec.clear();
        up_orig_edges_vec.shrink_to_fit();
        down_orig_offsets_vec.clear();
        down_orig_offsets_vec.shrink_to_fit();
        down_orig_edges_vec.clear();
        down_orig_edges_vec.shrink_to_fit();
        triangles_vec.clear();
        triangles_vec.shrink_to_fit();
    }

    void bind_owned_views() noexcept {
        rank = rank_vec;
        up_offsets = up_offsets_vec;
        arc_from = arc_from_vec;
        arc_to = arc_to_vec;
        up_orig_offsets = up_orig_offsets_vec;
        up_orig_edges = up_orig_edges_vec;
        down_orig_offsets = down_orig_offsets_vec;
        down_orig_edges = down_orig_edges_vec;
        triangles = triangles_vec;
    }

    void build_parallel_schedule() {
        const size_t num_tris = triangles.size();
        level_tri_offsets.clear();
        scheduled_tris.clear();
        if (num_tris == 0 || num_nodes == 0 || num_arcs == 0) {
            stats_.parallel_levels = 0;
            return;
        }

        // Compute node contraction levels in ascending rank order
        std::vector<uint32_t> order(num_nodes);
        for (uint32_t u = 0; u < num_nodes; ++u) {
            order[rank[u]] = u;
        }

        std::vector<uint32_t> node_level(num_nodes, 0);
        uint32_t max_lvl = 0;
        for (uint32_t s = 0; s < num_nodes; ++s) {
            const uint32_t u = order[s];
            const uint32_t next_lvl = node_level[u] + 1;
            for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                const uint32_t v = arc_to[arc];
                if (next_lvl > node_level[v]) {
                    node_level[v] = next_lvl;
                    if (next_lvl > max_lvl) {
                        max_lvl = next_lvl;
                    }
                }
            }
        }

        // Bucket triangles by node_level[a] where a = arc_from[tri.arc_ab]
        level_tri_offsets.assign(static_cast<size_t>(max_lvl) + 2, 0);
        for (size_t i = 0; i < num_tris; ++i) {
            const uint32_t a = arc_from[triangles[i].arc_ab];
            ++level_tri_offsets[node_level[a] + 1];
        }
        for (uint32_t lvl = 0; lvl <= max_lvl; ++lvl) {
            level_tri_offsets[lvl + 1] += level_tri_offsets[lvl];
        }

        scheduled_tris.resize(num_tris);
        std::vector<uint32_t> cursor(
            level_tri_offsets.begin(),
            level_tri_offsets.begin() + static_cast<std::ptrdiff_t>(max_lvl) + 1
        );
        for (size_t i = 0; i < num_tris; ++i) {
            const LowerTriangle& tri = triangles[i];
            const uint32_t lvl = node_level[arc_from[tri.arc_ab]];
            scheduled_tris[cursor[lvl]++] = tri;
        }

        // Sort each level's triangles by target arc_ab so all updates to an arc are contiguous
        for (uint32_t lvl = 0; lvl <= max_lvl; ++lvl) {
            const uint32_t begin = level_tri_offsets[lvl];
            const uint32_t end = level_tri_offsets[lvl + 1];
            if (end - begin > 1) {
                std::sort(
                    scheduled_tris.begin() + begin,
                    scheduled_tris.begin() + end,
                    [](const LowerTriangle& lhs, const LowerTriangle& rhs) noexcept {
                        return lhs.arc_ab < rhs.arc_ab;
                    }
                );
            }
        }

        stats_.parallel_levels = max_lvl;
    }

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

    void relax_sorted_slice(uint32_t begin, uint32_t end) noexcept {
        uint32_t i = begin;
        while (i < end) {
            const uint32_t arc = scheduled_tris[i].arc_ab;
            float best_up = up_w[arc];
            uint32_t mid_up = NONE;
            float best_dn = down_w[arc];
            uint32_t mid_dn = NONE;

            uint32_t j = i;
            do {
                const LowerTriangle& tri = scheduled_tris[j];
                const float cand_up = down_w[tri.arc_xa] + up_w[tri.arc_xb];
                if (cand_up < best_up) {
                    best_up = cand_up;
                    mid_up = tri.x;
                }
                const float cand_dn = down_w[tri.arc_xb] + up_w[tri.arc_xa];
                if (cand_dn < best_dn) {
                    best_dn = cand_dn;
                    mid_dn = tri.x;
                }
                ++j;
            } while (j < end && scheduled_tris[j].arc_ab == arc);

            if (mid_up != NONE) {
                up_w[arc] = best_up;
                up_mid[arc] = mid_up;
            }
            if (mid_dn != NONE) {
                down_w[arc] = best_dn;
                down_mid[arc] = mid_dn;
            }
            i = j;
        }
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
    struct CCHQueryResult {
        bool found = false;
        uint32_t nodes_explored = 0;
        std::vector<uint32_t> explored_fwd;
        std::vector<uint32_t> explored_bwd;
        std::vector<uint32_t> unpacked_edges;
    };

    struct CCHMatrixResult {
        std::vector<std::vector<double>> matrix;
        uint32_t forward_states = 0;
        uint32_t backward_states = 0;
        uint64_t bucket_scans = 0;
        double query_us = 0.0;
    };

    CustomizableCH() : pool(std::make_unique<ParallelPool>()) {
        stats_.worker_threads = static_cast<uint32_t>(pool->total_workers);
    }

    CustomizableCH(const CustomizableCH&) = delete;
    CustomizableCH& operator=(const CustomizableCH&) = delete;

    void build_topology(const Graph& graph) {
        const auto t0 = std::chrono::high_resolution_clock::now();

        mapped.reset();
        clear_owned_vectors();

        num_nodes = static_cast<uint32_t>(graph.nodes.size());
        num_edges_cached = static_cast<uint32_t>(graph.edges.size());
        cached_checksum = compute_graph_checksum(graph);
        const uint32_t saved_workers = stats_.worker_threads;
        stats_ = CCHStats{};
        stats_.worker_threads = saved_workers;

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

        rank_vec.assign(num_nodes, NONE);
        std::vector<uint32_t> order(num_nodes);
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

            if (rank_vec[x] != NONE) {
                continue;
            }
            const uint32_t cur_prio = static_cast<uint32_t>(adj[x].size()) + contracted_nb[x];
            if (prio != cur_prio) {
                pq.push({cur_prio, x});
                continue;
            }

            rank_vec[x] = step;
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

        up_offsets_vec.assign(num_nodes + 1, 0);
        for (uint32_t u = 0; u < num_nodes; ++u) {
            const uint32_t deg = static_cast<uint32_t>(up_adj[u].size());
            up_offsets_vec[u + 1] = up_offsets_vec[u] + deg;
            stats_.max_up_degree = std::max(stats_.max_up_degree, deg);
        }

        num_arcs = up_offsets_vec[num_nodes];
        arc_from_vec.resize(num_arcs);
        arc_to_vec.resize(num_arcs);

        for (uint32_t u = 0; u < num_nodes; ++u) {
            uint32_t pos = up_offsets_vec[u];
            for (uint32_t v : up_adj[u]) {
                arc_from_vec[pos] = u;
                arc_to_vec[pos] = v;
                ++pos;
            }
            up_adj[u].clear();
            up_adj[u].shrink_to_fit();
        }

        up_offsets = up_offsets_vec;
        arc_to = arc_to_vec;

        std::vector<std::pair<uint32_t, uint32_t>> up_pairs;
        std::vector<std::pair<uint32_t, uint32_t>> down_pairs;
        up_pairs.reserve(num_edges_cached);
        down_pairs.reserve(num_edges_cached);

        for (uint32_t e = 0; e < num_edges_cached; ++e) {
            const uint32_t u = graph.edge_sources[e];
            const uint32_t v = graph.edges[e].target;
            if (u == v) {
                continue;
            }
            if (rank_vec[u] < rank_vec[v]) {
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

        up_orig_offsets_vec.assign(num_arcs + 1, 0);
        up_orig_edges_vec.resize(up_pairs.size());
        for (size_t i = 0; i < up_pairs.size(); ++i) {
            ++up_orig_offsets_vec[up_pairs[i].first + 1];
            up_orig_edges_vec[i] = up_pairs[i].second;
        }
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            up_orig_offsets_vec[arc + 1] += up_orig_offsets_vec[arc];
        }

        down_orig_offsets_vec.assign(num_arcs + 1, 0);
        down_orig_edges_vec.resize(down_pairs.size());
        for (size_t i = 0; i < down_pairs.size(); ++i) {
            ++down_orig_offsets_vec[down_pairs[i].first + 1];
            down_orig_edges_vec[i] = down_pairs[i].second;
        }
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            down_orig_offsets_vec[arc + 1] += down_orig_offsets_vec[arc];
        }

        size_t shortcuts = 0;
        for (uint32_t arc = 0; arc < num_arcs; ++arc) {
            const bool has_up = (up_orig_offsets_vec[arc] < up_orig_offsets_vec[arc + 1]);
            const bool has_down = (down_orig_offsets_vec[arc] < down_orig_offsets_vec[arc + 1]);
            if (!has_up && !has_down) {
                ++shortcuts;
            }
        }

        triangles_vec.clear();
        for (uint32_t s = 0; s < num_nodes; ++s) {
            const uint32_t x = order[s];
            const uint32_t begin = up_offsets_vec[x];
            const uint32_t end = up_offsets_vec[x + 1];

            for (uint32_t i = begin; i < end; ++i) {
                const uint32_t a = arc_to_vec[i];
                for (uint32_t j = i + 1; j < end; ++j) {
                    const uint32_t b = arc_to_vec[j];
                    if (rank_vec[a] < rank_vec[b]) {
                        const uint32_t arc_ab = find_arc(a, b);
                        if (arc_ab != NONE) {
                            triangles_vec.push_back({x, i, j, arc_ab});
                        }
                    } else {
                        const uint32_t arc_ba = find_arc(b, a);
                        if (arc_ba != NONE) {
                            triangles_vec.push_back({x, j, i, arc_ba});
                        }
                    }
                }
            }
        }

        bind_owned_views();
        build_parallel_schedule();

        const auto t1 = std::chrono::high_resolution_clock::now();
        stats_.topology_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.total_arcs = num_arcs;
        stats_.shortcut_arcs = shortcuts;
        stats_.lower_triangles = triangles.size();
        stats_.loaded_from_mmap = false;
    }

    bool save_topology_binary(const std::string& path) const {
        if (num_nodes == 0 || up_offsets.empty()) {
            return false;
        }

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return false;
        }

        BinaryHeader hdr{};
        std::memcpy(hdr.magic, MAGIC, sizeof(MAGIC));
        hdr.num_nodes = num_nodes;
        hdr.num_edges = num_edges_cached;
        hdr.num_arcs = num_arcs;
        hdr.shortcut_arcs = stats_.shortcut_arcs;
        hdr.max_up_degree = stats_.max_up_degree;
        hdr.num_up_orig = up_orig_edges.size();
        hdr.num_down_orig = down_orig_edges.size();
        hdr.num_triangles = triangles.size();
        hdr.graph_checksum = cached_checksum;

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        const uint64_t zero_pad = 0;
        auto write_padded = [&](const void* ptr, size_t byte_len) {
            if (byte_len > 0) {
                ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(byte_len));
            }
            const size_t pad = align8(byte_len) - byte_len;
            if (pad > 0) {
                ofs.write(reinterpret_cast<const char*>(&zero_pad), static_cast<std::streamsize>(pad));
            }
        };

        write_padded(rank.data(), rank.size_bytes());
        write_padded(up_offsets.data(), up_offsets.size_bytes());
        write_padded(arc_from.data(), arc_from.size_bytes());
        write_padded(arc_to.data(), arc_to.size_bytes());
        write_padded(up_orig_offsets.data(), up_orig_offsets.size_bytes());
        write_padded(up_orig_edges.data(), up_orig_edges.size_bytes());
        write_padded(down_orig_offsets.data(), down_orig_offsets.size_bytes());
        write_padded(down_orig_edges.data(), down_orig_edges.size_bytes());
        write_padded(triangles.data(), triangles.size_bytes());

        ofs.flush();
        return ofs.good();
    }

    bool load_topology_mmap(const std::string& path, const Graph& graph) {
        const auto t0 = std::chrono::high_resolution_clock::now();

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(BinaryHeader))) {
            ::close(fd);
            return false;
        }

        const size_t file_size = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) {
            return false;
        }

        ::madvise(addr, file_size, MADV_WILLNEED);

        BinaryHeader hdr{};
        std::memcpy(&hdr, addr, sizeof(BinaryHeader));

        const uint64_t expected_checksum = compute_graph_checksum(graph);
        if (std::memcmp(hdr.magic, MAGIC, sizeof(MAGIC)) != 0 ||
            hdr.num_nodes != graph.nodes.size() ||
            hdr.num_edges != graph.edges.size() ||
            hdr.graph_checksum != expected_checksum) {
            ::munmap(addr, file_size);
            return false;
        }

        const size_t b_rank = align8(static_cast<size_t>(hdr.num_nodes) * sizeof(uint32_t));
        const size_t b_up_off = align8(static_cast<size_t>(hdr.num_nodes + 1) * sizeof(uint32_t));
        const size_t b_arc_from = align8(static_cast<size_t>(hdr.num_arcs) * sizeof(uint32_t));
        const size_t b_arc_to = align8(static_cast<size_t>(hdr.num_arcs) * sizeof(uint32_t));
        const size_t b_up_orig_off = align8(static_cast<size_t>(hdr.num_arcs + 1) * sizeof(uint32_t));
        const size_t b_up_orig_ed = align8(static_cast<size_t>(hdr.num_up_orig) * sizeof(uint32_t));
        const size_t b_dn_orig_off = align8(static_cast<size_t>(hdr.num_arcs + 1) * sizeof(uint32_t));
        const size_t b_dn_orig_ed = align8(static_cast<size_t>(hdr.num_down_orig) * sizeof(uint32_t));
        const size_t b_tri = align8(static_cast<size_t>(hdr.num_triangles) * sizeof(LowerTriangle));

        const size_t expected_size = sizeof(BinaryHeader) + b_rank + b_up_off + b_arc_from +
                                     b_arc_to + b_up_orig_off + b_up_orig_ed +
                                     b_dn_orig_off + b_dn_orig_ed + b_tri;

        if (file_size != expected_size) {
            ::munmap(addr, file_size);
            return false;
        }

        clear_owned_vectors();
        mapped.reset();
        mapped.addr = addr;
        mapped.length = file_size;

        num_nodes = static_cast<uint32_t>(hdr.num_nodes);
        num_edges_cached = static_cast<uint32_t>(hdr.num_edges);
        num_arcs = static_cast<uint32_t>(hdr.num_arcs);
        cached_checksum = hdr.graph_checksum;

        const auto* base = static_cast<const std::byte*>(addr) + sizeof(BinaryHeader);
        auto take_u32 = [&](size_t count, size_t aligned_bytes) -> std::span<const uint32_t> {
            std::span<const uint32_t> sp(reinterpret_cast<const uint32_t*>(base), count);
            base += aligned_bytes;
            return sp;
        };

        rank = take_u32(num_nodes, b_rank);
        up_offsets = take_u32(num_nodes + 1, b_up_off);
        arc_from = take_u32(num_arcs, b_arc_from);
        arc_to = take_u32(num_arcs, b_arc_to);
        up_orig_offsets = take_u32(num_arcs + 1, b_up_orig_off);
        up_orig_edges = take_u32(static_cast<size_t>(hdr.num_up_orig), b_up_orig_ed);
        down_orig_offsets = take_u32(num_arcs + 1, b_dn_orig_off);
        down_orig_edges = take_u32(static_cast<size_t>(hdr.num_down_orig), b_dn_orig_ed);
        triangles = std::span<const LowerTriangle>(
            reinterpret_cast<const LowerTriangle*>(base),
            static_cast<size_t>(hdr.num_triangles)
        );

        const uint32_t saved_workers = stats_.worker_threads;
        stats_ = CCHStats{};
        stats_.worker_threads = saved_workers;
        build_parallel_schedule();

        const auto t1 = std::chrono::high_resolution_clock::now();
        stats_.topology_mmap_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        stats_.total_arcs = num_arcs;
        stats_.shortcut_arcs = static_cast<size_t>(hdr.shortcut_arcs);
        stats_.lower_triangles = static_cast<size_t>(hdr.num_triangles);
        stats_.archive_bytes = file_size;
        stats_.max_up_degree = static_cast<uint32_t>(hdr.max_up_degree);
        stats_.loaded_from_mmap = true;
        return true;
    }

    void customize(
        const Graph& graph,
        const TrafficManager* traffic_mgr,
        bool fastest_time = true,
        bool force_single_thread = false
    ) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        constexpr float INF = std::numeric_limits<float>::infinity();

        up_w.resize(num_arcs);
        down_w.resize(num_arcs);
        up_mid.resize(num_arcs);
        down_mid.resize(num_arcs);
        up_orig_best.resize(num_arcs);
        down_orig_best.resize(num_arcs);

        std::fill(up_mid.begin(), up_mid.end(), NONE);
        std::fill(down_mid.begin(), down_mid.end(), NONE);

        const size_t W = (!force_single_thread && pool) ? pool->total_workers : 1;

        auto init_arc_range = [&](uint32_t start_arc, uint32_t end_arc) {
            for (uint32_t arc = start_arc; arc < end_arc; ++arc) {
                float best_up = INF;
                uint32_t best_up_e = NONE;
                for (uint32_t idx = up_orig_offsets[arc]; idx < up_orig_offsets[arc + 1]; ++idx) {
                    const uint32_t e = up_orig_edges[idx];
                    const float w = edge_weight(graph, traffic_mgr, e, fastest_time);
                    if (w < best_up) {
                        best_up = w;
                        best_up_e = e;
                    }
                }
                up_w[arc] = best_up;
                up_orig_best[arc] = best_up_e;

                float best_dn = INF;
                uint32_t best_dn_e = NONE;
                for (uint32_t idx = down_orig_offsets[arc]; idx < down_orig_offsets[arc + 1]; ++idx) {
                    const uint32_t e = down_orig_edges[idx];
                    const float w = edge_weight(graph, traffic_mgr, e, fastest_time);
                    if (w < best_dn) {
                        best_dn = w;
                        best_dn_e = e;
                    }
                }
                down_w[arc] = best_dn;
                down_orig_best[arc] = best_dn_e;
            }
        };

        if (W <= 1 || num_arcs < 2048) {
            init_arc_range(0, num_arcs);
        } else {
            pool->run([&](size_t tid) {
                const uint32_t a0 = static_cast<uint32_t>((static_cast<uint64_t>(num_arcs) * tid) / W);
                const uint32_t a1 = static_cast<uint32_t>((static_cast<uint64_t>(num_arcs) * (tid + 1)) / W);
                init_arc_range(a0, a1);
            });
        }

        const uint32_t max_lvl = stats_.parallel_levels;
        if (W <= 1 || scheduled_tris.empty()) {
            for (uint32_t lvl = 0; lvl <= max_lvl && lvl + 1 < level_tri_offsets.size(); ++lvl) {
                relax_sorted_slice(level_tri_offsets[lvl], level_tri_offsets[lvl + 1]);
            }
        } else {
            for (uint32_t lvl = 0; lvl <= max_lvl; ++lvl) {
                const uint32_t begin = level_tri_offsets[lvl];
                const uint32_t end = level_tri_offsets[lvl + 1];
                const uint32_t count = end - begin;
                if (count == 0) {
                    continue;
                }
                if (count < 4096) {
                    relax_sorted_slice(begin, end);
                } else {
                    pool->run([&](size_t tid) {
                        uint32_t s0 = begin + static_cast<uint32_t>((static_cast<uint64_t>(count) * tid) / W);
                        uint32_t s1 = begin + static_cast<uint32_t>((static_cast<uint64_t>(count) * (tid + 1)) / W);
                        // Snap slice boundaries to arc_ab group boundaries so no two threads ever write to the same arc
                        if (tid > 0 && s0 < end) {
                            const uint32_t prev_arc = scheduled_tris[s0 - 1].arc_ab;
                            while (s0 < end && scheduled_tris[s0].arc_ab == prev_arc) {
                                ++s0;
                            }
                        }
                        if (tid + 1 < W && s1 < end) {
                            const uint32_t prev_arc = scheduled_tris[s1 - 1].arc_ab;
                            while (s1 < end && scheduled_tris[s1].arc_ab == prev_arc) {
                                ++s1;
                            }
                        }
                        if (s0 < s1) {
                            relax_sorted_slice(s0, s1);
                        }
                    });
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
    CCHMatrixResult compute_distance_matrix(
        const std::vector<uint32_t>& sources,
        const std::vector<uint32_t>& targets,
        bool use_stall_on_demand = false
    ) const {
        const auto t0 = std::chrono::high_resolution_clock::now();
        constexpr double INF_D = std::numeric_limits<double>::infinity();

        CCHMatrixResult res;
        const size_t num_src = sources.size();
        const size_t num_dst = targets.size();
        res.matrix.assign(num_src, std::vector<double>(num_dst, INF_D));

        if (num_src == 0 || num_dst == 0 || up_w.empty() || num_nodes == 0) {
            return res;
        }

        struct BucketEntry {
            uint32_t target_idx;
            float dist;
        };

        struct SingleConeScratch {
            std::vector<float> dist;
            std::vector<uint8_t> settled;
            std::vector<uint32_t> touched;

            void ensure(size_t n) {
                if (dist.size() != n) {
                    dist.assign(n, std::numeric_limits<float>::infinity());
                    settled.assign(n, 0);
                }
            }

            void reset() {
                for (uint32_t u : touched) {
                    dist[u] = std::numeric_limits<float>::infinity();
                    settled[u] = 0;
                }
                touched.clear();
            }
        };

        thread_local std::vector<std::vector<BucketEntry>> buckets;
        thread_local std::vector<uint8_t> bucket_marked;
        thread_local std::vector<uint32_t> bucket_touched;
        thread_local SingleConeScratch cone;

        if (buckets.size() != num_nodes) {
            buckets.assign(num_nodes, {});
            bucket_marked.assign(num_nodes, 0);
        }
        cone.ensure(num_nodes);

        using State = std::pair<float, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        // Phase 1: Backward upward cones from each target -> populate hub buckets
        for (size_t j = 0; j < num_dst; ++j) {
            const uint32_t t = targets[j];
            if (t >= num_nodes) {
                continue;
            }
  
            cone.touched.push_back(t);
            cone.dist[t] = 0.0f;
            pq.push({0.0f, t});

            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();

                if (d > cone.dist[u] || cone.settled[u]) {
                     continue;
                }
                cone.settled[u] = 1;
                ++res.backward_states;

                if (!bucket_marked[u]) {
                    bucket_marked[u] = 1;
                    bucket_touched.push_back(u);
                }
                buckets[u].push_back({static_cast<uint32_t>(j), d});

             bool stalled = false;
             if (use_stall_on_demand) {
                 for (uint32_t arc = up_offsets[u]; arc < up_offsets[u + 1]; ++arc) {
                     const float uw = up_w[arc];
                     if (!std::isfinite(uw)) {
                         continue;
                     }
                     const uint32_t w = arc_to[arc];
                     if (cone.dist[w] + uw < d) {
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
                        if (nd < cone.dist[v]) {
                            if (!std::isfinite(cone.dist[v]) && !cone.settled[v]) {
                                cone.touched.push_back(v);
                             }
                            cone.dist[v] = nd;
                            pq.push({nd, v});
                        }
                    }
                }
            }

          cone.reset();
        }

     // Phase 2: Forward upward cones from each source -> intersect target buckets
        for (size_t i = 0; i < num_src; ++i) {
            const uint32_t s = sources[i];
            if (s >= num_nodes) {
                continue;
            }

            cone.touched.push_back(s);
            cone.dist[s] = 0.0f;
            pq.push({0.0f, s});

            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();
 
                if (d > cone.dist[u] || cone.settled[u]) {
                    continue;
                }
                cone.settled[u] = 1;
                ++res.forward_states;

                if (!buckets[u].empty()) {
                    const double d_up = static_cast<double>(d);
                    for (const BucketEntry& entry : buckets[u]) {
                        ++res.bucket_scans;
                         const double cand = d_up + static_cast<double>(entry.dist);
                        if (cand < res.matrix[i][entry.target_idx]) {
                            res.matrix[i][entry.target_idx] = cand;
                        }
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
                        if (cone.dist[w] + dw < d) {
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
                        if (nd < cone.dist[v]) {
                            if (!std::isfinite(cone.dist[v]) && !cone.settled[v]) {
                                cone.touched.push_back(v);
                            }
                            cone.dist[v] = nd;
                            pq.push({nd, v});
                        }
                    }
                }
            }

            cone.reset();
        }
 
        for (uint32_t u : bucket_touched) {
            buckets[u].clear();
            bucket_marked[u] = 0;
        }
        bucket_touched.clear();

        const auto t1 = std::chrono::high_resolution_clock::now();
        res.query_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return res;
    }
    const CCHStats& stats() const noexcept {
        return stats_;
    }

    const std::vector<float>& up_weights() const noexcept { return up_w; }
    const std::vector<float>& down_weights() const noexcept { return down_w; }
};

using CCHQueryResult = CustomizableCH::CCHQueryResult;
using CCHMatrixResult = CustomizableCH::CCHMatrixResult;