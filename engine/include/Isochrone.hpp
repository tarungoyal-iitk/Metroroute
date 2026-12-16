#pragma once

#include "Graph.hpp"
#include "TrafficManager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <queue>
#include <string>
#include <utility>
#include <vector>

struct IsochroneBand {
    double cutoff_min = 0.0;
    double cutoff_s = 0.0;
    size_t reachable_nodes = 0;
    double area_km2 = 0.0;
    std::string color;
    std::vector<Node> polygon; // Closed ring: polygon.front() == polygon.back()
};

struct IsochroneResult {
    uint32_t origin_node = 0;
    Node origin{0.0, 0.0};
    size_t settled_nodes = 0;
    double compute_us = 0.0;
    std::string traffic_preset = "clear";
    double avg_multiplier = 1.0;
    std::vector<IsochroneBand> bands;
};

class IsochroneEngine {
private:
    static constexpr double PI = 3.14159265358979323846;

    struct Scratch {
        static constexpr double INF = std::numeric_limits<double>::infinity();
        std::vector<double> dist;
        std::vector<uint8_t> settled;
        std::vector<uint32_t> touched;

        void ensure(size_t n) {
            if (dist.size() != n) {
                dist.assign(n, INF);
                settled.assign(n, 0);
            }
        }

        void reset() {
            for (uint32_t u : touched) {
                dist[u] = INF;
                settled[u] = 0;
            }
            touched.clear();
        }
    };

    static std::string color_for_minutes(double mins) {
        if (mins <= 5.0)  return "#10b981"; // Emerald
        if (mins <= 10.0) return "#06b6d4"; // Cyan
        if (mins <= 15.0) return "#f59e0b"; // Amber
        return "#f43f5e";                   // Rose
    }

public:
    static IsochroneResult compute(
        const Graph& graph,
        const TrafficManager* traffic_mgr,
        uint32_t origin_node,
        std::vector<double> cutoffs_min = {5.0, 10.0, 15.0, 20.0},
        size_t num_sectors = 72
    ) {
        const auto t0 = std::chrono::high_resolution_clock::now();

        IsochroneResult res;
        if (graph.nodes.empty() || origin_node >= graph.nodes.size()) {
            return res;
        }

        if (cutoffs_min.empty()) {
            cutoffs_min = {5.0, 10.0, 15.0, 20.0};
        }
        for (double& m : cutoffs_min) {
            m = std::clamp(m, 1.0, 60.0);
        }
        std::sort(cutoffs_min.begin(), cutoffs_min.end());
        cutoffs_min.erase(
            std::unique(cutoffs_min.begin(), cutoffs_min.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-6;
            }),
            cutoffs_min.end()
        );

        num_sectors = std::clamp<size_t>(num_sectors, 24, 180);

        res.origin_node = origin_node;
        res.origin = graph.nodes[origin_node];
        if (traffic_mgr != nullptr) {
            const TrafficSummary ts = traffic_mgr->summary();
            res.traffic_preset = ts.preset;
            res.avg_multiplier = ts.avg_multiplier;
        }

        const double max_budget_s = cutoffs_min.back() * 60.0;

        thread_local Scratch scratch;
        scratch.ensure(graph.nodes.size());

        using State = std::pair<double, uint32_t>;
        std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

        scratch.touched.push_back(origin_node);
        scratch.dist[origin_node] = 0.0;
        pq.push({0.0, origin_node});

        std::vector<std::pair<uint32_t, double>> settled_list;
        settled_list.reserve(16384);

        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();

            if (d > scratch.dist[u] || scratch.settled[u]) {
                continue;
            }
            scratch.settled[u] = 1;
            settled_list.push_back({u, d});

            for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; ++e) {
                const Edge& edge = graph.edges[e];
                const float mult = (traffic_mgr != nullptr) ? traffic_mgr->multiplier(e) : 1.0f;
                const double w = static_cast<double>(edge.travel_time_s) * static_cast<double>(mult);
                if (!std::isfinite(w) || w <= 0.0) {
                    continue;
                }
                const double nd = d + w;
                if (nd <= max_budget_s && nd < scratch.dist[edge.target]) {
                    if (!std::isfinite(scratch.dist[edge.target]) && !scratch.settled[edge.target]) {
                        scratch.touched.push_back(edge.target);
                    }
                    scratch.dist[edge.target] = nd;
                    pq.push({nd, edge.target});
                }
            }
        }

        scratch.reset();
        res.settled_nodes = settled_list.size();

        // Local tangent-plane projection centered at origin
        const double lat0_rad = res.origin.lat * (PI / 180.0);
        const double m_per_deg_lat = 111132.0;
        const double m_per_deg_lon = std::max(1000.0, 111320.0 * std::cos(lat0_rad));
        const double sector_width = (2.0 * PI) / static_cast<double>(num_sectors);

        struct ProjectedNode {
            double r;
            size_t sector;
            double time_s;
        };
        std::vector<ProjectedNode> proj;
        proj.reserve(settled_list.size());

        for (const auto& [u, t_s] : settled_list) {
            const Node& pt = graph.nodes[u];
            const double dx = (pt.lon - res.origin.lon) * m_per_deg_lon;
            const double dy = (pt.lat - res.origin.lat) * m_per_deg_lat;
            const double r = std::hypot(dx, dy);
            double theta = std::atan2(dy, dx);
            if (theta < 0.0) {
                theta += 2.0 * PI;
            }
            size_t sec = static_cast<size_t>(theta / sector_width);
            if (sec >= num_sectors) {
                sec = num_sectors - 1;
            }
            proj.push_back({r, sec, t_s});
        }

        std::vector<double> prev_band_radii(num_sectors, 120.0);
        res.bands.reserve(cutoffs_min.size());

        for (double mins : cutoffs_min) {
            const double cutoff_s = mins * 60.0;
            std::vector<double> sector_max(num_sectors, 0.0);
            size_t count = 0;

            for (const ProjectedNode& pn : proj) {
                if (pn.time_s <= cutoff_s) {
                    ++count;
                    if (pn.r > sector_max[pn.sector]) {
                        sector_max[pn.sector] = pn.r;
                    }
                }
            }

            // Fill empty angular wedges by interpolating nearest populated neighbor wedges
            std::vector<double> filled = sector_max;
            for (size_t s = 0; s < num_sectors; ++s) {
                if (filled[s] > 0.0) {
                    continue;
                }
                double left_r = 0.0;
                double right_r = 0.0;
                size_t left_steps = 1;
                size_t right_steps = 1;
                for (size_t step = 1; step < num_sectors; ++step) {
                    const size_t idx = (s + num_sectors - step) % num_sectors;
                    if (sector_max[idx] > 0.0) {
                        left_r = sector_max[idx];
                        left_steps = step;
                        break;
                    }
                }
                for (size_t step = 1; step < num_sectors; ++step) {
                    const size_t idx = (s + step) % num_sectors;
                    if (sector_max[idx] > 0.0) {
                        right_r = sector_max[idx];
                        right_steps = step;
                        break;
                    }
                }
                if (left_r > 0.0 && right_r > 0.0) {
                    const double w_l = static_cast<double>(right_steps);
                    const double w_r = static_cast<double>(left_steps);
                    filled[s] = (left_r * w_l + right_r * w_r) / (w_l + w_r);
                } else {
                    filled[s] = std::max({left_r, right_r, 150.0});
                }
            }

            // Circular 3-tap smoothing + monotonic nesting guarantee
            std::vector<double> smooth(num_sectors, 0.0);
            for (size_t s = 0; s < num_sectors; ++s) {
                const size_t prev = (s + num_sectors - 1) % num_sectors;
                const size_t next = (s + 1) % num_sectors;
                const double avg = 0.2 * filled[prev] + 0.6 * filled[s] + 0.2 * filled[next];
                smooth[s] = std::max(avg, prev_band_radii[s]);
            }
            prev_band_radii = smooth;

            IsochroneBand band;
            band.cutoff_min = mins;
            band.cutoff_s = cutoff_s;
            band.reachable_nodes = count;
            band.color = color_for_minutes(mins);
            band.polygon.reserve(num_sectors + 1);

            std::vector<std::pair<double, double>> xy_ring;
            xy_ring.reserve(num_sectors);

            for (size_t s = 0; s < num_sectors; ++s) {
                const double angle = (static_cast<double>(s) + 0.5) * sector_width;
                const double x = smooth[s] * std::cos(angle);
                const double y = smooth[s] * std::sin(angle);
                xy_ring.push_back({x, y});

                const double lat = res.origin.lat + (y / m_per_deg_lat);
                const double lon = res.origin.lon + (x / m_per_deg_lon);
                band.polygon.push_back(Node{lat, lon});
            }
            if (!band.polygon.empty()) {
                band.polygon.push_back(band.polygon.front());
            }

            // Shoelace polygon area in km^2
            double twice_area_m2 = 0.0;
            for (size_t s = 0; s < xy_ring.size(); ++s) {
                const size_t nxt = (s + 1) % xy_ring.size();
                twice_area_m2 += (xy_ring[s].first * xy_ring[nxt].second) -
                                 (xy_ring[nxt].first * xy_ring[s].second);
            }
            band.area_km2 = (0.5 * std::abs(twice_area_m2)) / 1e6;

            res.bands.push_back(std::move(band));
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        res.compute_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return res;
    }

    static void write_geojson(std::ostream& out, const IsochroneResult& res) {
        out << std::fixed << std::setprecision(6)
            << "{\"type\":\"FeatureCollection\","
            << "\"properties\":{"
            << "\"origin_node\":" << res.origin_node << ","
            << "\"origin_lat\":" << res.origin.lat << ","
            << "\"origin_lon\":" << res.origin.lon << ","
            << "\"traffic_preset\":\"" << res.traffic_preset << "\","
            << std::setprecision(2)
            << "\"avg_multiplier\":" << res.avg_multiplier << ","
            << "\"settled_nodes\":" << res.settled_nodes << ","
            << "\"compute_us\":" << res.compute_us << "},"
            << "\"features\":[";

        // Emit outer bands first so inner (shorter-time) bands render on top in Leaflet
        bool first_feat = true;
        for (size_t idx = res.bands.size(); idx > 0; --idx) {
            const IsochroneBand& b = res.bands[idx - 1];
            if (!first_feat) {
                out << ',';
            }
            first_feat = false;

            out << std::fixed << std::setprecision(2)
                << "{\"type\":\"Feature\","
                << "\"properties\":{"
                << "\"cutoff_min\":" << b.cutoff_min << ","
                << "\"cutoff_s\":" << b.cutoff_s << ","
                << "\"reachable_nodes\":" << b.reachable_nodes << ","
                << "\"area_km2\":" << b.area_km2 << ","
                << "\"color\":\"" << b.color << "\"},"
                << "\"geometry\":{\"type\":\"Polygon\",\"coordinates\":[[";

            out << std::setprecision(6);
            for (size_t p = 0; p < b.polygon.size(); ++p) {
                if (p > 0) {
                    out << ',';
                }
                out << '[' << b.polygon[p].lon << ',' << b.polygon[p].lat << ']';
            }
            out << "]]}}";
        }
        out << "]}";
    }
};