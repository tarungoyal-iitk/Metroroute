#pragma once

#include "Graph.hpp"
#include "KDTree.hpp"
#include "Router.hpp"
#include "TrafficManager.hpp"
#include "Isochrone.hpp"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <queue>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

class HttpServer {
public:
    using RouteFn = std::function<std::string(
        const std::vector<Node>& waypoints,
        const std::string& algo,
        const std::string& mode,
        bool use_turns,
        bool optimize
    )>;

private:
    const Graph& graph;
    const KDTree& kdtree;
    Router& router;
    TrafficManager& traffic;
    RouteFn route_handler;

    std::filesystem::path web_root;
    uint16_t port = 8000;
    size_t num_workers = 4;

    int listen_fd = -1;
    std::atomic<bool> running{false};
    std::atomic<uint64_t> requests_served{0};

    mutable std::shared_mutex state_mtx;
    std::mutex queue_mtx;
    std::condition_variable queue_cv;
    std::queue<int> client_queue;
    std::vector<std::thread> workers;

    static std::string json_escape(std::string_view sv) {
        std::string out;
        out.reserve(sv.size() + 8);
        for (char c : sv) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:   out.push_back(c); break;
            }
        }
        return out;
    }

    static int hex_val(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    static std::string url_decode(std::string_view sv) {
        std::string out;
        out.reserve(sv.size());
        for (size_t i = 0; i < sv.size(); ++i) {
            if (sv[i] == '%' && i + 2 < sv.size()) {
                const int hi = hex_val(sv[i + 1]);
                const int lo = hex_val(sv[i + 2]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back(static_cast<char>((hi << 4) | lo));
                    i += 2;
                    continue;
                }
            } else if (sv[i] == '+') {
                out.push_back(' ');
                continue;
            }
            out.push_back(sv[i]);
        }
        return out;
    }

    static std::unordered_map<std::string, std::string> parse_query(std::string_view query) {
        std::unordered_map<std::string, std::string> params;
        size_t pos = 0;
        while (pos < query.size()) {
            const size_t amp = query.find('&', pos);
            const std::string_view pair = (amp == std::string_view::npos)
                ? query.substr(pos)
                : query.substr(pos, amp - pos);
            const size_t eq = pair.find('=');
            if (eq != std::string_view::npos) {
                params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
            } else if (!pair.empty()) {
                params[url_decode(pair)] = "";
            }
            if (amp == std::string_view::npos) {
                break;
            }
            pos = amp + 1;
        }
        return params;
    }

    static bool parse_waypoints(std::string_view raw, std::vector<Node>& out) {
        out.clear();
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t semi = raw.find(';', pos);
            const std::string_view item = (semi == std::string_view::npos)
                ? raw.substr(pos)
                : raw.substr(pos, semi - pos);
            const size_t comma = item.find(',');
            if (comma == std::string_view::npos) {
                return false;
            }
            try {
                const double lat = std::stod(std::string(item.substr(0, comma)));
                const double lon = std::stod(std::string(item.substr(comma + 1)));
                out.push_back(Node{lat, lon});
            } catch (...) {
                return false;
            }
            if (semi == std::string_view::npos) {
                break;
            }
            pos = semi + 1;
        }
        return out.size() >= 1 && out.size() <= 25;
    }

    static std::string mime_type_for(const std::filesystem::path& p) {
        const std::string ext = p.extension().string();
        if (ext == ".html") return "text/html; charset=utf-8";
        if (ext == ".css")  return "text/css; charset=utf-8";
        if (ext == ".js")   return "application/javascript; charset=utf-8";
        if (ext == ".json") return "application/json; charset=utf-8";
        if (ext == ".svg")  return "image/svg+xml";
        if (ext == ".png")  return "image/png";
        return "application/octet-stream";
    }

    static std::string build_http_response(
        int status_code,
        std::string_view status_text,
        std::string_view content_type,
        std::string_view body
    ) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << ' ' << status_text << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Cache-Control: no-store\r\n"
            << "Connection: close\r\n\r\n";
        std::string resp = hdr.str();
        resp.append(body.data(), body.size());
        return resp;
    }

    static void send_all(int fd, std::string_view data) noexcept {
        size_t sent = 0;
        while (sent < data.size()) {
            const ssize_t n = ::send(
                fd,
                data.data() + sent,
                data.size() - sent,
                MSG_NOSIGNAL
            );
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                break;
            }
            sent += static_cast<size_t>(n);
        }
    }

    std::string handle_request(std::string_view method, std::string_view target) {
        if (method == "OPTIONS") {
            return build_http_response(204, "No Content", "text/plain", "");
        }
        if (method != "GET") {
            return build_http_response(
                405, "Method Not Allowed", "application/json",
                "{\"error\":\"Only GET is supported\"}"
            );
        }

        const size_t qpos = target.find('?');
        const std::string_view raw_path = (qpos == std::string_view::npos)
            ? target
            : target.substr(0, qpos);
        const std::string_view query_str = (qpos == std::string_view::npos)
            ? std::string_view{}
            : target.substr(qpos + 1);

        const std::string path = url_decode(raw_path);
        const auto params = parse_query(query_str);

        if (path == "/api/health") {
            std::shared_lock<std::shared_mutex> lock(state_mtx);
            const CCHStats& cchs = router.get_cch_stats();
            const TrafficSummary ts = traffic.summary();
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"engine\":\"MetroRoute C++20 Native HTTP\","
                << "\"nodes\":" << graph.nodes.size() << ","
                << "\"edges\":" << graph.edges.size() << ","
                << "\"ch_shortcuts\":" << router.get_ch_stats().shortcut_edges << ","
                << "\"cch_triangles\":" << cchs.lower_triangles << ","
                << "\"cch_mmap\":" << (cchs.loaded_from_mmap ? "true" : "false") << ","
                << "\"traffic_preset\":\"" << json_escape(ts.preset) << "\","
                << "\"active_incidents\":" << ts.incident_count << ","
                << "\"worker_threads\":" << num_workers << ","
                << "\"requests_served\":" << requests_served.load() << "}";
            return build_http_response(200, "OK", "application/json", oss.str());
        }

        if (path == "/api/route") {
            auto wp_it = params.find("waypoints");
            std::vector<Node> waypoints;
            if (wp_it == params.end() ||
                !parse_waypoints(wp_it->second, waypoints) ||
                waypoints.size() < 2 ||
                waypoints.size() > 10) {
                return build_http_response(
                    400, "Bad Request", "application/json",
                    "{\"error\":\"Expected 2..10 waypoints as lat,lon;lat,lon\"}"
                );
            }

            const std::string algo = params.count("algo") ? params.at("algo") : "ch";
            const std::string mode = params.count("mode") ? params.at("mode") : "time";
            const bool use_turns = !params.count("turns") || params.at("turns") != "0";
            const bool optimize = params.count("optimize") && params.at("optimize") == "1";

            std::shared_lock<std::shared_mutex> lock(state_mtx);
            const std::string geojson = route_handler(waypoints, algo, mode, use_turns, optimize);
            return build_http_response(200, "OK", "application/json", geojson);
        }

        if (path == "/api/matrix") {
            auto src_it = params.find("sources");
            std::vector<Node> src_coords;
            if (src_it == params.end() || !parse_waypoints(src_it->second, src_coords)) {
                return build_http_response(
                    400, "Bad Request", "application/json",
                   "{\"error\":\"Expected 1..25 sources as lat,lon;lat,lon\"}"
                );
            }

            std::vector<Node> dst_coords = src_coords;
            auto dst_it = params.find("targets");
            if (dst_it != params.end() && !dst_it->second.empty()) {
                if (!parse_waypoints(dst_it->second, dst_coords)) {
                    return build_http_response(
                        400, "Bad Request", "application/json",
                        "{\"error\":\"Expected 1..25 targets as lat,lon;lat,lon\"}"
                    );
                }
            }

            const std::string mode_str = params.count("mode") ? params.at("mode") : "time";
            const RoutingMode rmode = (mode_str == "distance")
                ? RoutingMode::SHORTEST_DISTANCE
                : RoutingMode::FASTEST_TIME;
 
            std::vector<uint32_t> src_nodes;
            src_nodes.reserve(src_coords.size());
            for (const Node& pt : src_coords) {
                src_nodes.push_back(kdtree.find_nearest(pt.lat, pt.lon).first);
            }

            std::vector<uint32_t> dst_nodes;
            dst_nodes.reserve(dst_coords.size());
            for (const Node& pt : dst_coords) {
                dst_nodes.push_back(kdtree.find_nearest(pt.lat, pt.lon).first);
            }

            std::shared_lock<std::shared_mutex> lock(state_mtx);
            const CCHMatrixResult mres = router.compute_cost_matrix(src_nodes, dst_nodes, rmode);
            const TrafficSummary ts = traffic.summary();

            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "{\"mode\":\"" << (rmode == RoutingMode::FASTEST_TIME ? "time" : "distance") << "\","
                << "\"unit\":\"" << (rmode == RoutingMode::FASTEST_TIME ? "seconds" : "meters") << "\","
                << "\"sources\":" << src_nodes.size() << ","
                << "\"targets\":" << dst_nodes.size() << ","
                << "\"forward_states\":" << mres.forward_states << ","
                << "\"backward_states\":" << mres.backward_states << ","
                << "\"bucket_scans\":" << mres.bucket_scans << ","
                << "\"query_us\":" << mres.query_us << ","
                << "\"traffic_preset\":\"" << json_escape(ts.preset) << "\","
                << "\"matrix\":[";

            for (size_t i = 0; i < mres.matrix.size(); ++i) {
                if (i > 0) oss << ',';
                oss << '[';
                for (size_t j = 0; j < mres.matrix[i].size(); ++j) {
                     if (j > 0) oss << ',';
                    const double val = mres.matrix[i][j];
                    if (std::isfinite(val)) {
                        oss << val;
                    } else {
                        oss << "null";
                    }
                }
                oss << ']';
            }
            oss << "]}";
            return build_http_response(200, "OK", "application/json", oss.str());
        }

            if (path == "/api/isochrone") {
            if (!params.count("lat") || !params.count("lon")) {
                return build_http_response(
                    400, "Bad Request", "application/json",
                    "{\"error\":\"Expected lat and lon query parameters\"}"
                );
            }

            double lat = 0.0;
            double lon = 0.0;
            try {
                lat = std::stod(params.at("lat"));
                lon = std::stod(params.at("lon"));
            } catch (...) {
                return build_http_response(
                    400, "Bad Request", "application/json",
                    "{\"error\":\"Invalid lat/lon coordinates\"}"
                );
            }

            std::vector<double> cutoffs = {5.0, 10.0, 15.0, 20.0};
            if (params.count("cutoffs") && !params.at("cutoffs").empty()) {
                cutoffs.clear();
                std::string_view raw = params.at("cutoffs");
                size_t pos = 0;
                while (pos < raw.size() && cutoffs.size() < 8) {
                    const size_t comma = raw.find(',', pos);
                    const std::string_view tok = (comma == std::string_view::npos)
                        ? raw.substr(pos)
                        : raw.substr(pos, comma - pos);
                    try {
                        cutoffs.push_back(std::stod(std::string(tok)));
                    } catch (...) {
                        return build_http_response(
                             400, "Bad Request", "application/json",
                            "{\"error\":\"Invalid cutoffs list\"}"
                        );
                    }
                    if (comma == std::string_view::npos) {
                        break;
                    }
                    pos = comma + 1;
                }
            }

            size_t sectors = 72;
            if (params.count("sectors")) {
                try {
                    sectors = static_cast<size_t>(std::stoul(params.at("sectors")));
                } catch (...) {
                    sectors = 72;
                }
            }

            const uint32_t origin_node = kdtree.find_nearest(lat, lon).first;

            std::shared_lock<std::shared_mutex> lock(state_mtx);
            const IsochroneResult iso = IsochroneEngine::compute(
                graph, &traffic, origin_node, cutoffs, sectors
            );
            std::ostringstream oss;
            IsochroneEngine::write_geojson(oss, iso);
            return build_http_response(200, "OK", "application/json", oss.str());
        }

        if (path == "/api/traffic") {
            const std::string action = params.count("action") ? params.at("action") : "overlay";

            if (action == "overlay") {
                std::shared_lock<std::shared_mutex> lock(state_mtx);
                std::ostringstream oss;
                traffic.write_overlay_geojson(oss);
                return build_http_response(200, "OK", "application/json", oss.str());
            }

            std::unique_lock<std::shared_mutex> lock(state_mtx);
            if (action == "preset") {
                const std::string preset = params.count("preset") ? params.at("preset") : "clear";
                traffic.set_preset(preset);
            } else if (action == "incident") {
                try {
                    const double lat = std::stod(params.at("lat"));
                    const double lon = std::stod(params.at("lon"));
                    const double radius_m = params.count("radius_m")
                        ? std::stod(params.at("radius_m"))
                        : 450.0;
                    const float mult = params.count("multiplier")
                        ? std::stof(params.at("multiplier"))
                        : 6.0f;
                    traffic.add_incident(lat, lon, radius_m, mult, "Road Incident");
                } catch (...) {
                    return build_http_response(
                        400, "Bad Request", "application/json",
                        "{\"error\":\"Invalid lat/lon/multiplier parameters\"}"
                    );
                }
            } else if (action == "clear_incidents") {
                traffic.clear_incidents();
            } else {
                return build_http_response(
                    400, "Bad Request", "application/json",
                    "{\"error\":\"Unknown traffic action\"}"
                );
            }

            const TrafficSummary s = traffic.summary();
            std::ostringstream oss;
            oss << "{\"ok\":true,\"preset\":\"" << json_escape(s.preset) << "\","
                << "\"congested_edges\":" << s.congested_edges << ","
                << "\"severe_edges\":" << s.severe_edges << ","
                << "\"incident_count\":" << s.incident_count << ","
                << "\"avg_multiplier\":" << s.avg_multiplier << "}";
            return build_http_response(200, "OK", "application/json", oss.str());
        }

        // Static frontend serving from web_root
        if (path.find("..") != std::string::npos) {
            return build_http_response(
                403, "Forbidden", "text/plain", "Forbidden"
            );
        }

        const std::string rel = (path == "/" || path.empty()) ? "index.html" : path.substr(1);
        const std::filesystem::path file_path = web_root / rel;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file_path, ec)) {
            return build_http_response(
                404, "Not Found", "application/json",
                "{\"error\":\"Not Found\"}"
            );
        }

        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) {
            return build_http_response(
                500, "Internal Server Error", "text/plain",
                "Failed to read static asset"
            );
        }
        std::ostringstream content;
        content << ifs.rdbuf();
        return build_http_response(200, "OK", mime_type_for(file_path), content.str());
    }

    void handle_client(int client_fd) {
        timeval tv{};
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        char buf[8192];
        std::string req;
        while (req.size() < 32768) {
            const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
            if (n <= 0) {
                break;
            }
            req.append(buf, static_cast<size_t>(n));
            if (req.find("\r\n\r\n") != std::string::npos) {
                break;
            }
        }

        const size_t line_end = req.find("\r\n");
        if (line_end != std::string::npos) {
            const std::string_view line(req.data(), line_end);
            const size_t sp1 = line.find(' ');
            const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : line.find(' ', sp1 + 1);
            if (sp1 != std::string_view::npos && sp2 != std::string_view::npos) {
                const std::string_view method = line.substr(0, sp1);
                const std::string_view target = line.substr(sp1 + 1, sp2 - (sp1 + 1));
                const std::string resp = handle_request(method, target);
                send_all(client_fd, resp);
                ++requests_served;
            }
        }

        ::close(client_fd);
    }

    void worker_loop() {
        while (true) {
            int client_fd = -1;
            {
                std::unique_lock<std::mutex> lock(queue_mtx);
                queue_cv.wait(lock, [&]() {
                    return !running.load() || !client_queue.empty();
                });
                if (!running.load() && client_queue.empty()) {
                    return;
                }
                client_fd = client_queue.front();
                client_queue.pop();
            }
            if (client_fd >= 0) {
                handle_client(client_fd);
            }
        }
    }

public:
    HttpServer(
        const Graph& g,
        const KDTree& kd,
        Router& r,
        TrafficManager& tm,
        RouteFn fn,
        std::filesystem::path root_dir = "../web",
        uint16_t listen_port = 8000,
        size_t threads = 0
    )
        : graph(g),
          kdtree(kd),
          router(r),
          traffic(tm),
          route_handler(std::move(fn)),
          web_root(std::move(root_dir)),
          port(listen_port),
          num_workers(threads > 0 ? threads : std::max<size_t>(2, std::thread::hardware_concurrency())) {
        (void)kdtree;
    }

    ~HttpServer() {
        stop();
    }

    bool start() {
        if (running.load()) {
            return true;
        }
        std::signal(SIGPIPE, SIG_IGN);

        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            return false;
        }

        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(port);

        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(listen_fd);
            listen_fd = -1;
            return false;
        }

        if (::listen(listen_fd, 128) < 0) {
            ::close(listen_fd);
            listen_fd = -1;
            return false;
        }

        running.store(true);
        workers.reserve(num_workers);
        for (size_t i = 0; i < num_workers; ++i) {
            workers.emplace_back(&HttpServer::worker_loop, this);
        }
        return true;
    }

    void serve_forever() {
        while (running.load()) {
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            const int client_fd = ::accept(
                listen_fd,
                reinterpret_cast<sockaddr*>(&client_addr),
                &client_len
            );
            if (client_fd < 0) {
                if (!running.load()) {
                    break;
                }
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            {
                std::lock_guard<std::mutex> lock(queue_mtx);
                client_queue.push(client_fd);
            }
            queue_cv.notify_one();
        }
    }

    void stop() {
        if (!running.exchange(false)) {
            return;
        }
        if (listen_fd >= 0) {
            ::shutdown(listen_fd, SHUT_RDWR);
            ::close(listen_fd);
            listen_fd = -1;
        }
        queue_cv.notify_all();
        for (std::thread& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
    }

    uint16_t bound_port() const noexcept {
        return port;
    }

    size_t worker_count() const noexcept {
        return num_workers;
    }
};