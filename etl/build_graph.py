import os
import struct
import osmnx as ox
import networkx as nx

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.requests_timeout = 180
ox.settings.http_user_agent = "MetroRouteJaipur/1.0 (student-research-project)"

def build_jaipur_graph(output_path="../data/graph.bin"):
    print("1. Downloading Jaipur drivable road network from OpenStreetMap...")
    # 10km radius around central Jaipur (~45,000+ intersections, downloads in ~10-15s)
    G = ox.graph_from_point((26.9124, 75.7873), dist=10000, network_type="drive")

    print("2. Keeping largest strongly connected component...")
    G = ox.truncate.largest_component(G, strongly=True)

    print("3. Imputing road speeds (km/h) and travel times (seconds)...")
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    # Collapse parallel multi-edges by keeping the fastest segment
    D = ox.convert.to_digraph(G, weight="travel_time")

    # Map massive 64-bit OSM IDs -> contiguous C++ indices [0, num_nodes - 1]
    osm_nodes = list(D.nodes())
    id_map = {osm_id: idx for idx, osm_id in enumerate(osm_nodes)}
    num_nodes = len(osm_nodes)

    # Sort edges by source node index to build Compressed Sparse Row (CSR)
    adj = [[] for _ in range(num_nodes)]
    for u, v, data in D.edges(data=True):
        u_idx = id_map[u]
        v_idx = id_map[v]
        length_m = float(data.get("length", 1.0))
        travel_time_s = float(data.get("travel_time", 1.0))
        road_flags = 1 if data.get("oneway", False) else 0
        adj[u_idx].append((v_idx, length_m, travel_time_s, road_flags))

    num_edges = sum(len(neighbors) for neighbors in adj)
    print(f"4. Compiled Jaipur Graph: {num_nodes:,} intersections | {num_edges:,} directed road segments")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        # 16-byte Header: Magic "MTRT", version=1, num_nodes, num_edges
        f.write(struct.pack("<4sIII", b"MTRT", 1, num_nodes, num_edges))

        # Nodes Block: num_nodes * 16 bytes (double lat, double lon)
        for osm_id in osm_nodes:
            node_data = D.nodes[osm_id]
            f.write(struct.pack("<dd", float(node_data["y"]), float(node_data["x"])))

        # CSR Offsets Block: (num_nodes + 1) * 4 bytes (uint32)
        offset = 0
        for neighbors in adj:
            f.write(struct.pack("<I", offset))
            offset += len(neighbors)
        f.write(struct.pack("<I", offset))

        # Edges Block: num_edges * 16 bytes (uint32 target, float dist, float time, uint32 flags)
        for neighbors in adj:
            for v_idx, length_m, travel_time_s, flags in neighbors:
                f.write(struct.pack("<IffI", v_idx, length_m, travel_time_s, flags))

    expected_size = 16 + (num_nodes * 16) + ((num_nodes + 1) * 4) + (num_edges * 16)
    actual_size = os.path.getsize(output_path)
    assert expected_size == actual_size, f"Byte mismatch: {expected_size} != {actual_size}"
    print(f"5. Success! Saved {output_path} ({actual_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    build_jaipur_graph()