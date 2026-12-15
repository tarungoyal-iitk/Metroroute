import json
import os
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENGINE_DIR = os.path.join(PROJECT_ROOT, "engine")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
ROUTER_BIN = os.environ.get("ROUTER_BIN", "/tmp/router")


class RouterDaemon:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            [ROUTER_BIN, "--serve"],
            cwd=ENGINE_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send_command(self, line: str) -> str:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline()
            if not resp:
                raise RuntimeError("Router daemon returned empty response")
            return resp.strip()

    def query(self, waypoints, algo, mode, turns, optimize):
        wp_str = " ".join(f"{lat} {lon}" for lat, lon in waypoints)
        line = f"ROUTE {algo} {mode} {turns} {optimize} {len(waypoints)} {wp_str}\n"
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            response = self.proc.stdout.readline()
            if not response:
                raise RuntimeError("Router daemon returned empty response")
            return response


daemon = RouterDaemon()


class MetroRouteHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def _send_json(self, status_code, payload_str):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload_str.encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/route":
            self.handle_route_api(parse_qs(parsed.query))
            return
        if parsed.path == "/api/traffic":
            self.handle_traffic_api(parse_qs(parsed.query))
            return
        super().do_GET()

    def handle_traffic_api(self, params):
        try:
            action = params.get("action", ["overlay"])[0]
            if action == "overlay":
                payload = daemon.send_command("TRAFFIC_OVERLAY")
            elif action == "preset":
                preset = str(params.get("preset", ["clear"])[0]).split()[0]
                payload = daemon.send_command(f"TRAFFIC_SET {preset}")
            elif action == "incident":
                lat = float(params["lat"][0])
                lon = float(params["lon"][0])
                radius_m = float(params.get("radius_m", ["450"])[0])
                mult = float(params.get("multiplier", ["6.0"])[0])
                payload = daemon.send_command(
                    f"TRAFFIC_INCIDENT {lat:.6f} {lon:.6f} {radius_m:.1f} {mult:.2f}"
                )
            elif action == "clear_incidents":
                payload = daemon.send_command("TRAFFIC_CLEAR_INCIDENTS")
            else:
                self._send_json(400, json.dumps({"error": f"Unknown traffic action: {action}"}))
                return

            self._send_json(200, payload)
        except Exception as exc:
            self._send_json(400, json.dumps({"error": str(exc)}))

    def handle_route_api(self, params):
        try:
            if "waypoints" in params:
                waypoints = []
                for item in params["waypoints"][0].split(";"):
                    item = item.strip()
                    if not item:
                        continue
                    lat_s, lon_s = item.split(",")
                    waypoints.append((float(lat_s), float(lon_s)))
            else:
                waypoints = [
                    (float(params["start_lat"][0]), float(params["start_lon"][0])),
                    (float(params["end_lat"][0]), float(params["end_lon"][0])),
                ]

            if len(waypoints) < 2:
                raise ValueError("At least 2 waypoints are required")

            algo = params.get("algo", ["ch"])[0]
            mode = params.get("mode", ["time"])[0]
            turns = 1 if params.get("turns", ["1"])[0] == "1" else 0
            optimize = 1 if params.get("optimize", ["0"])[0] == "1" else 0

            if algo not in ("ch", "astar", "bidir_astar", "alt", "bidir_alt", "dijkstra", "bidir_dijkstra"):
                algo = "ch"
            if mode not in ("time", "distance"):
                mode = "time"

            payload = daemon.query(waypoints, algo, mode, turns, optimize)
            self._send_json(200, payload)

        except Exception as exc:
            self._send_json(400, json.dumps({"error": str(exc)}))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), MetroRouteHandler)
    print("MetroRoute persistent daemon running at http://localhost:8000")
    server.serve_forever()