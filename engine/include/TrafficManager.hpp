#pragma once

#include "Directions.hpp"
#include "Graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <numbers>
#include <ostream>
#include <string>
#include <vector>

struct TrafficIncident {
    double lat = 0.0;
    double lon = 0.0;
    double radius_m = 450.0;
    float multiplier = 4.5f;
    std::string label = "Traffic Incident";
};

struct TrafficSummary {
    std::string preset = "clear";
    size_t congested_edges = 0;
    size_t severe_edges = 0;
    size_t incident_count = 0;
    double avg_multiplier = 1.0;
};

class TrafficManager {
private:
    const Graph& graph;
    std::string current_preset = "clear";
    std::vector<float> multipliers;
    std::vector<TrafficIncident> incidents;
    bool active = false;
    uint64_t version_ = 1;
    static double haversine_meters(double lat1, double lon1, double lat2, double lon2) {
        constexpr double EARTH_RADIUS_M = 6371000.0;
        constexpr double DEG_TO_RAD = std::numbers::pi / 180.0;

        const double rlat1 = lat1 * DEG_TO_RAD;
        const double rlat2 = lat2 * DEG_TO_RAD;
        const double dlat = (lat2 - lat1) * DEG_TO_RAD;
        const double dlon = (lon2 - lon1) * DEG_TO_RAD;

        const double sin_dlat = std::sin(dlat * 0.5);
        const double sin_dlon = std::sin(dlon * 0.5);

        const double h = sin_dlat * sin_dlat +
                         std::cos(rlat1) * std::cos(rlat2) * sin_dlon * sin_dlon;

        return 2.0 * EARTH_RADIUS_M * std::asin(std::min(1.0, std::sqrt(h)));
    }

    static float deterministic_jitter(uint32_t edge_idx, uint32_t seed) noexcept {
        uint32_t x = edge_idx * 747796405u + seed * 2891336453u + 277803737u;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        const float unit = static_cast<float>(x & 0xFFFFu) / 65535.0f;
        return 0.88f + 0.28f * unit; // [0.88, 1.16]
    }

    void recompute_multipliers() {
        const size_t m = graph.edges.size();
        multipliers.assign(m, 1.0f);

        struct Hub {
            double lat;
            double lon;
            double radius_m;
            float peak_boost;
        };

        std::vector<Hub> hubs;
        uint32_t seed = 1;

        if (current_preset == "morning_rush") {
            seed = 101;
            hubs = {
                {26.9157, 75.8087, 6500.0, 1.35f}, // MI Road / Panch Batti
                {26.9218, 75.7925, 5500.0, 1.25f}, // Jaipur Junction / Sindhi Camp
                {26.8986, 75.8090, 6000.0, 1.20f}, // Tonk Road / Rambagh
                {26.9056, 75.7745, 5000.0, 1.10f}  // Ajmer Road / Sodala
            };
        } else if (current_preset == "evening_rush") {
            seed = 202;
            hubs = {
                {26.9239, 75.8267, 7000.0, 1.65f}, // Old City / Johari Bazaar / Hawa Mahal
                {26.9157, 75.8087, 7500.0, 1.50f}, // MI Road / Ajmeri Gate
                {26.8986, 75.8090, 8000.0, 1.45f}, // Tonk Road Corridor
                {26.8549, 75.8140, 6500.0, 1.25f}  // JLN Marg / Malviya Nagar
            };
        } else if (current_preset == "monsoon") {
            seed = 303;
            hubs = {
                {26.9056, 75.7745, 8500.0, 1.15f}, // Sodala / Low-lying underpasses
                {26.9218, 75.7925, 8000.0, 1.10f}, // Station Road
                {26.8820, 75.8050, 9000.0, 1.05f}  // Tonk Road / Gopalpura
            };
        }

        if (!hubs.empty()) {
            for (uint32_t e = 0; e < static_cast<uint32_t>(m); ++e) {
                const uint32_t u = graph.edge_sources[e];
                const uint32_t v = graph.edges[e].target;
                const double mid_lat = 0.5 * (graph.nodes[u].lat + graph.nodes[v].lat);
                const double mid_lon = 0.5 * (graph.nodes[u].lon + graph.nodes[v].lon);

                float max_hub_effect = 0.0f;
                for (const Hub& h : hubs) {
                    const double d = haversine_meters(mid_lat, mid_lon, h.lat, h.lon);
                    if (d < h.radius_m) {
                        const float proximity = static_cast<float>(1.0 - (d / h.radius_m));
                        max_hub_effect = std::max(max_hub_effect, h.peak_boost * proximity);
                    }
                }

                const uint16_t rt = graph.edges[e].road_type;
                float road_scale = 0.65f;
                if (current_preset == "monsoon") {
                    road_scale = (rt >= 9) ? 1.25f : 0.85f;
                } else {
                    if (rt <= 6) {
                        road_scale = 1.15f; // Primary / trunk arteries
                    } else if (rt <= 10) {
                        road_scale = 0.90f; // Secondary / tertiary collectors
                    } else {
                        road_scale = 0.35f; // Residential streets
                    }
                }

                const float base_floor = (current_preset == "monsoon") ? 1.25f : 1.0f;
                const float jitter = deterministic_jitter(e, seed);
                float mult = base_floor + max_hub_effect * road_scale * jitter;
                multipliers[e] = std::max(1.0f, mult);
            }
        }

        for (const TrafficIncident& inc : incidents) {
            apply_incident_to_array(inc);
        }

        active = (current_preset != "clear") || !incidents.empty();
    }

    void apply_incident_to_array(const TrafficIncident& inc) {
        const size_t m = graph.edges.size();
        const double lat_deg_pad = (inc.radius_m / 111320.0) * 1.25;
        const double lon_deg_pad = lat_deg_pad * 1.25;

        for (uint32_t e = 0; e < static_cast<uint32_t>(m); ++e) {
            const uint32_t u = graph.edge_sources[e];
            const uint32_t v = graph.edges[e].target;
            const double mid_lat = 0.5 * (graph.nodes[u].lat + graph.nodes[v].lat);
            const double mid_lon = 0.5 * (graph.nodes[u].lon + graph.nodes[v].lon);

            if (std::abs(mid_lat - inc.lat) > lat_deg_pad ||
                std::abs(mid_lon - inc.lon) > lon_deg_pad) {
                continue;
            }

            const double d = haversine_meters(mid_lat, mid_lon, inc.lat, inc.lon);
            if (d <= inc.radius_m) {
                const float ratio = static_cast<float>(1.0 - (d / inc.radius_m));
                const float eff = 1.0f + (inc.multiplier - 1.0f) * (0.45f + 0.55f * ratio);
                multipliers[e] = std::max(multipliers[e], eff);
            }
        }
    }

public:
    explicit TrafficManager(const Graph& g)
        : graph(g), multipliers(g.edges.size(), 1.0f) {}

    void set_preset(const std::string& preset) {
        if (preset == "morning_rush" || preset == "evening_rush" || preset == "monsoon") {
            current_preset = preset;
        } else {
             current_preset = "clear";
            }
         recompute_multipliers();
         ++version_;
    }

     void add_incident(
         double lat,
         double lon,
         double radius_m = 450.0,
          float multiplier = 4.5f,
          const std::string& label = "Traffic Incident"
        ) {
         const float clamped_mult = std::max(1.2f, multiplier);
         const double clamped_rad = std::clamp(radius_m, 50.0, 5000.0);
          TrafficIncident inc{lat, lon, clamped_rad, clamped_mult, label};
         incidents.push_back(inc);
           apply_incident_to_array(inc);
         active = true;
          ++version_;
    }

     void clear_incidents() {
        incidents.clear();
        recompute_multipliers();
        ++version_;
    }

    bool is_active() const noexcept {
        return active;
    }

    uint64_t version() const noexcept {
        return version_;
    }

    const std::string& preset() const noexcept {
        return current_preset;
    }

    const std::vector<TrafficIncident>& active_incidents() const noexcept {
        return incidents;
    }

    float multiplier(uint32_t edge_idx) const noexcept {
        if (!active || edge_idx >= multipliers.size()) {
            return 1.0f;
        }
        return multipliers[edge_idx];
    }

    TrafficSummary summary() const noexcept {
        TrafficSummary s;
        s.preset = current_preset;
        s.incident_count = incidents.size();
        if (!active || multipliers.empty()) {
            return s;
        }

        double sum = 0.0;
        for (float m : multipliers) {
            sum += static_cast<double>(m);
            if (m >= 1.35f) {
                ++s.congested_edges;
            }
            if (m >= 2.60f) {
                ++s.severe_edges;
            }
        }
        s.avg_multiplier = sum / static_cast<double>(multipliers.size());
        return s;
    }

    void write_overlay_geojson(std::ostream& out) const {
        TrafficSummary s = summary();
        out << std::fixed << std::setprecision(6);
        out << "{\"type\":\"FeatureCollection\",\"properties\":{"
            << "\"preset\":\"" << json_escape(s.preset) << "\","
            << "\"congested_edges\":" << s.congested_edges << ","
            << "\"severe_edges\":" << s.severe_edges << ","
            << "\"incident_count\":" << s.incident_count << ","
            << "\"avg_multiplier\":" << std::setprecision(3) << s.avg_multiplier
            << std::setprecision(6) << "},\"features\":[";

        bool first = true;
        if (active) {
            for (uint32_t e = 0; e < static_cast<uint32_t>(graph.edges.size()); ++e) {
                const float mult = multipliers[e];
                if (mult < 1.35f) {
                    continue;
                }

                const char* severity = "moderate";
                if (mult >= 2.60f) {
                    severity = "severe";
                } else if (mult >= 1.85f) {
                    severity = "heavy";
                }

                if (!first) {
                    out << ",";
                }
                first = false;

                const Edge& edge = graph.edges[e];
                const std::string_view st_name = graph.street_name(edge.name_offset);

                out << "{\"type\":\"Feature\",\"properties\":{"
                    << "\"severity\":\"" << severity << "\","
                    << "\"multiplier\":" << std::setprecision(2) << mult << std::setprecision(6) << ","
                    << "\"street\":\"" << json_escape(st_name) << "\""
                    << "},\"geometry\":{\"type\":\"LineString\",\"coordinates\":[";

                if (edge.geom_count > 0 &&
                    static_cast<size_t>(edge.geom_offset) + edge.geom_count <= graph.geom_points.size()) {
                    for (uint16_t k = 0; k < edge.geom_count; ++k) {
                        const Node& pt = graph.geom_points[edge.geom_offset + k];
                        out << "[" << pt.lon << "," << pt.lat << "]";
                        if (k + 1 < edge.geom_count) {
                            out << ",";
                        }
                    }
                } else {
                    const Node& u_node = graph.nodes[graph.edge_sources[e]];
                    const Node& v_node = graph.nodes[edge.target];
                    out << "[" << u_node.lon << "," << u_node.lat << "],"
                        << "[" << v_node.lon << "," << v_node.lat << "]";
                }

                out << "]}}";
            }
        }

        for (size_t i = 0; i < incidents.size(); ++i) {
            if (!first) {
                out << ",";
            }
            first = false;
            out << "{\"type\":\"Feature\",\"properties\":{"
                << "\"role\":\"incident\","
                << "\"index\":" << (i + 1) << ","
                << "\"multiplier\":" << std::setprecision(2) << incidents[i].multiplier << std::setprecision(6) << ","
                << "\"label\":\"" << json_escape(incidents[i].label) << "\""
                << "},\"geometry\":{\"type\":\"Point\",\"coordinates\":["
                << incidents[i].lon << "," << incidents[i].lat << "]}}";
        }

        out << "]}";
    }
};