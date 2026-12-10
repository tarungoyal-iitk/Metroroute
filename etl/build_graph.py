import os
import struct
import osmnx as ox

JAIPUR_CENTER = (26.9124, 75.7873)
RADIUS_M = 16000
OUTPUT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "graph.bin"))

ROAD_TYPES = {
    "motorway": 1,
    "motorway_link": 1,
    "trunk": 2,
    "trunk_link": 2,
    "primary": 3,
    "primary_link": 3,
    "secondary": 4,
    "secondary_link": 4,
    "tertiary": 5,
    "tertiary_link": 5,
    "residential": 6,
    "living_street": 6,
    "unclassified": 7,
}


def build_mtrt_v2():
    ox.settings.log_console = True
    ox.settings.requests_timeout = 60

    print("Fetching drivable OSM graph for Jaipur urban area...")
    G = ox.graph_from_point(
        JAIPUR_CENTER,
        dist=RADIUS_M,
        dist_type="bbox",
        network_type="drive",
    )

    if hasattr(ox, "routing"):
        G = ox.routing.add_edge_speeds(G)
        G = ox.routing.add_edge_travel_times(G)
    else:
        G = ox.add_edge_speeds(G)
        G = ox.add_edge_travel_times(G)

    osm_nodes = list(G.nodes(data=True))
    osm_to_idx = {osm_id: idx for idx, (osm_id, _) in enumerate(osm_nodes)}
    nodes = [(float(data["y"]), float(data["x"])) for _, data in osm_nodes]
    num_nodes = len(nodes)

    string_pool = bytearray()
    string_offsets = {}

    def intern_string(text: str) -> int:
        if text in string_offsets:
            return string_offsets[text]
        offset = len(string_pool)
        string_offsets[text] = offset
        string_pool.extend(text.encode("utf-8"))
        string_pool.append(0)
        return offset

    unnamed_offset = intern_string("Unnamed Road")

    adj = [[] for _ in range(num_nodes)]
    geom_points = []

    for u_osm, v_osm, _, data in G.edges(keys=True, data=True):
        if u_osm not in osm_to_idx or v_osm not in osm_to_idx:
            continue

        u_idx = osm_to_idx[u_osm]
        v_idx = osm_to_idx[v_osm]
        u_lat, u_lon = nodes[u_idx]
        v_lat, v_lon = nodes[v_idx]

        dist_m = float(data.get("length", 1.0))
        time_s = float(data.get("travel_time", max(dist_m / 11.11, 0.1)))

        if "geometry" in data and data["geometry"] is not None:
            pts = [(float(lat), float(lon)) for lon, lat in data["geometry"].coords]
            d_start = (pts[0][0] - u_lat) ** 2 + (pts[0][1] - u_lon) ** 2
            d_end = (pts[-1][0] - u_lat) ** 2 + (pts[-1][1] - u_lon) ** 2
            if d_end < d_start:
                pts.reverse()
        else:
            pts = [(u_lat, u_lon), (v_lat, v_lon)]

        geom_offset = len(geom_points)
        geom_count = min(len(pts), 65535)
        geom_points.extend(pts[:geom_count])

        raw_name = data.get("name")
        if isinstance(raw_name, list):
            clean_name = " / ".join(str(n).strip() for n in raw_name if n)
        elif raw_name:
            clean_name = str(raw_name).strip()
        else:
            clean_name = ""

        name_offset = intern_string(clean_name) if clean_name else unnamed_offset

        raw_hw = data.get("highway")
        if isinstance(raw_hw, list):
            raw_hw = raw_hw[0] if raw_hw else ""
        road_type = ROAD_TYPES.get(str(raw_hw), 0)

        adj[u_idx].append((v_idx, dist_m, time_s, geom_offset, geom_count, road_type, name_offset))

    offsets = [0]
    flat_edges = []
    for u_idx in range(num_nodes):
        flat_edges.extend(adj[u_idx])
        offsets.append(len(flat_edges))

    num_edges = len(flat_edges)
    num_geom_points = len(geom_points)
    string_pool_bytes = len(string_pool)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "wb") as f:
        f.write(struct.pack(
            "<4sIIIII",
            b"MTRT",
            2,
            num_nodes,
            num_edges,
            num_geom_points,
            string_pool_bytes,
        ))

        for lat, lon in nodes:
            f.write(struct.pack("<dd", lat, lon))

        for off in offsets:
            f.write(struct.pack("<I", off))

        for edge in flat_edges:
            f.write(struct.pack("<IffIHHI", *edge))

        for lat, lon in geom_points:
            f.write(struct.pack("<dd", lat, lon))

        f.write(string_pool)

    file_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print(f"Saved MTRT v2 binary to {OUTPUT_PATH} ({file_mb:.2f} MB)")
    print(f"  Nodes           : {num_nodes:,}")
    print(f"  Directed Edges  : {num_edges:,}")
    print(f"  Geometry Points : {num_geom_points:,}")
    print(f"  Unique Streets  : {len(string_offsets):,} ({string_pool_bytes:,} bytes)")


if __name__ == "__main__":
    build_mtrt_v2()