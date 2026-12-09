import json
import os
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENGINE_DIR = os.path.join(PROJECT_ROOT, "engine")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
ROUTER_BIN = "/tmp/router"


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
            start_lat = str(float(params["start_lat"][0]))
            start_lon = str(float(params["start_lon"][0]))
            end_lat = str(float(params["end_lat"][0]))
            end_lon = str(float(params["end_lon"][0]))
            algo = params.get("algo", ["astar"])[0]
            mode = params.get("mode", ["time"])[0]

            if algo not in ("astar", "dijkstra"):
                algo = "astar"
            if mode not in ("time", "distance"):
                mode = "time"

            proc = subprocess.run(
                [ROUTER_BIN, start_lat, start_lon, end_lat, end_lon, algo, mode],
                cwd=ENGINE_DIR,
                capture_output=True,
                text=True,
                check=True,
            )

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(proc.stdout.encode("utf-8"))

        except Exception as exc:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), MetroRouteHandler)
    print("MetroRoute server running at http://localhost:8000")
    server.serve_forever()