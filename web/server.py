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

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/route":
            self.handle_route_api(parse_qs(parsed.query))
            return
        super().do_GET()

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

            algo = params.get("algo", ["astar"])[0]
            mode = params.get("mode", ["time"])[0]
            turns = 1 if params.get("turns", ["1"])[0] == "1" else 0
            optimize = 1 if params.get("optimize", ["0"])[0] == "1" else 0

            if algo not in ("astar", "bidir_astar", "alt", "bidir_alt", "dijkstra", "bidir_dijkstra"):
             algo = "bidir_alt"
            if mode not in ("time", "distance"):
                mode = "time"

            payload = daemon.query(waypoints, algo, mode, turns, optimize)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

        except Exception as exc:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), MetroRouteHandler)
    print("MetroRoute persistent daemon running at http://localhost:8000")
    server.serve_forever()