# MetroRoute

High-performance C++20 and Python shortest-path routing engine built on real OpenStreetMap road networks, benchmarked on Jaipur, India (66,243 road intersections).

## System Architecture

```text
OpenStreetMap (OSMnx)
        │
        ▼
┌───────────────────────┐
│  etl/build_graph.py   │  Extracts drivable road graph, computes edge distances
└───────────┬───────────┘  & travel times, serializes packed binary arrays
            │
            ▼
     data/graph.bin        Custom "MTRT" binary format (zero-parse mmap/fread)
            │
            ▼
┌───────────────────────┐
│  C++20 Core Engine    │  • CSR Graph (contiguous nodes, offsets, directed edges)
│  (--serve IPC daemon) │  • Flat 2D KD-Tree for GPS-to-intersection snapping
└───────────┬───────────┘  • Dijkstra & Haversine A* shortest-path solvers
            │
            │  GeoJSON FeatureCollection (stdin / stdout pipe)
            ▼
┌───────────────────────┐
│  web/server.py & UI   │  Python HTTP bridge + Leaflet Canvas map visualizing
└───────────────────────┘  optimal routes and explored search frontiers