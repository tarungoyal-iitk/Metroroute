import argparse
import os
import struct
import time
import osmnx as ox

ROAD_SPEEDS_KMPH = {
    "motorway": (1, 90.0),
    "motorway_link": (2, 60.0),
    "trunk": (3, 70.0),
    "trunk_link": (4, 50.0),
    "primary": (5, 55.0),
    "primary_link": (6, 40.0),
    "secondary": (7, 45.0),
    "secondary_link": (8, 35.0),
    "tertiary": (9, 38.0),
    "tertiary_link": (10, 30.0),
    "residential": (11, 25.0),
    "unclassified": (12, 25.0),
    "living_street": (13, 15.0),
    "service": (14, 15.0),
}


def classify_road(highway_val):
    if isinstance(highway_val, list):
        highway_val = highway_val[0] if highway_val else "unclassified"
    key = str(highway_val or "unclassified").lower()
    return ROAD_SPEEDS_KMPH.get(key, (15, 30.0))


def normalize_name(name_val):
    if name_val is None:
        return "Unnamed Road"
    if isinstance(name_val, list):
        cleaned = [str(x).strip() for x in name_val if x]
        return " / ".join(dict.fromkeys(cleaned)) or "Unnamed Road"
    text = str(name_val).strip()
    return text if text else "Unnamed Road"


def build_mtrt_v2(lat: float, lon: float, radius_km: float, output_path: str):
    t0 = time.perf_counter()
    dist_m = int(radius_km * 1000)
    print(f"Downloading drivable OSM network ({radius_km:.1f} km radius around {lat}, {lon})...")

    G = ox.graph_from_point((lat, lon), dist=dist_m, network_type="drive", simplify=True)
    largest_cc = max(ox.utils_graph.get_largest_component(G, strongly=True).nodes)
    G = ox.truncate.largest_component(G, strongly=True)

    osm_nodes = list(G.nodes(data=True))
    node_to_idx = {osm_id: idx for idx, (osm_id, _) in enumerate(osm_nodes)}
    num_nodes = len(osm_nodes)

    adjacency = [[] for _ in range(num_nodes)]
    geom_points = []
    string_offsets = {}
    string_pool = bytearray()

    def intern_string(s: str) -> int:
        if s in string_offsets:
            return string_offsets[s]
        off = len(string_pool)
        string_offsets[s] = off
        string_pool.extend(s.encode("utf-8"))
        string_pool.append(0)
        return off

    intern_string("Unnamed Road")

    for u_osm, v_osm, data in G.edges(data=True):
        if u_osm not in node_to_idx or v_osm not in node_to_idx:
            continue
        u = node_to_idx[u_osm]
        v = node_to_idx[v_osm]
        if u == v:
            continue

        length_m = max(float(data.get("length", 1.0)), 1.0)
        road_type, default_kmph = classify_road(data.get("highway"))
        speed_mps = (default_kmph * 1000.0) / 3600.0
        travel_time_s = max(length_m / speed_mps, 0.05)

        if "geometry" in data and data["geometry"] is not None:
            coords = list(data["geometry"].coords)
            pts = [(y, x) for (x, y) in coords]
        else:
            u_attr = G.nodes[u_osm]
            v_attr = G.nodes[v_osm]
            pts = [(u_attr["y"], u_attr["x"]), (v_attr["y"], v_attr["x"])]

        geom_offset = len(geom_points)
        geom_count = min(len(pts), 65535)
        geom_points.extend(pts[:geom_count])

        name_offset = intern_string(normalize_name(data.get("name")))
        adjacency[u].append((v, length_m, travel_time_s, geom_offset, geom_count, road_type, name_offset))

    offsets = [0]
    flat_edges = []
    for u in range(num_nodes):
        flat_edges.extend(adjacency[u])
        offsets.append(len(flat_edges))

    num_edges = len(flat_edges)
    num_geom_points = len(geom_points)
    string_pool_bytes = len(string_pool)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"MTRT", 2, num_nodes, num_edges, num_geom_points, string_pool_bytes))
        for _, attr in osm_nodes:
            f.write(struct.pack("<dd", float(attr["y"]), float(attr["x"])))
        for off in offsets:
            f.write(struct.pack("<I", off))
        for edge in flat_edges:
            f.write(struct.pack("<IffIHHI", *edge))
        for plat, plon in geom_points:
            f.write(struct.pack("<dd", float(plat), float(plon)))
        f.write(string_pool)

    size_mb = os.path.getsize(output_path) / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    print(f"Wrote {output_path}: {num_nodes:,} nodes, {num_edges:,} edges, {size_mb:.2f} MB in {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build MTRT v2 binary road graph from OpenStreetMap")
    parser.add_argument("--lat", type=float, default=26.9124, help="Center latitude")
    parser.add_argument("--lon", type=float, default=75.7873, help="Center longitude")
    parser.add_argument("--radius-km", type=float, default=14.0, help="Extraction radius in km")
    parser.add_argument("--output", type=str, default="data/graph.bin", help="Output binary path")
    args = parser.parse_args()
    build_mtrt_v2(args.lat, args.lon, args.radius_km, args.output)