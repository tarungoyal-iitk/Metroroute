# MetroRoute — High-Performance C++20 Routing Engine

MetroRoute is a self-contained, full-stack routing engine built in **C++20** and **Python** over OpenStreetMap road networks (Jaipur, India). It extracts drivable road graphs into a packed binary format (`MTRT` v2) and serves curved polylines, turn-by-turn navigation, alternative routes, and multi-stop TSP trip optimization over a persistent IPC daemon and interactive Leaflet web map.

## Architecture
OpenStreetMap (OSMnx)
│
▼  etl/build_graph.py
data/graph.bin  ──► Packed "MTRT" v2 binary (CSR graph + curved polylines + UTF-8 string pool)
│
▼  engine/ (C++20, -O3)
┌──────────────────────────────────────────────────────────────────────┐
│  Graph.hpp      : Zero-parse CSR adjacency & string-pool loader      │
│  KDTree.hpp     : 2D spatial index for GPS-to-intersection snapping  │
│  Directions.hpp : Spherical compass bearings & turn maneuver builder │
│  Router.hpp     : Edge-based Dijkstra & A*, k-paths, 2-opt/Or-opt TSP│
│  main.cpp       : Persistent stdin/stdout GeoJSON worker (--serve)   │
└──────────────────────────────────────────────────────────────────────┘
│
▼  web/server.py & web/index.html
Interactive Dark-Mode Leaflet UI (Curved Routes, Search Space, Multi-Stop)

## Key Features

* **`MTRT` v2 Packed Binary Schema:** Stores intersection coordinates, CSR offsets, 24-byte directed edges, full curved road polyline vertices, and a deduplicated UTF-8 street name string pool.
* **Edge-Expanded Search & Left-Hand Traffic Turn Modeling:** Tracks directed edge states (`edge_idx`) to apply realistic intersection delays (`+5s` left turn, `+12s` right turn across traffic, `+45s` U-turn) while preserving A\* heuristic admissibility.
* **Turn-by-Turn Navigation:** Computes spherical entry/exit bearings on curved road geometries, classifies turn angles, and merges consecutive segments sharing the same street name.
* **Alternative Routes ($k$-Paths):** Iterative edge penalization (`1.65x`–`4.50x`) surfaces up to 3 distinct arterial corridors with less than 78% overlap while reporting true unpenalized travel times.
* **Multi-Stop Waypoint & TSP Optimizer:** Computes pairwise shortest-path matrices and runs Nearest-Neighbor + 2-opt / Or-opt local search to reorder intermediate stops for minimum drive time.

## Quick Start

### 1. Build and Run the Verification Test Suite
```bash
cd engine
g++ -std=c++20 -O3 -Wall -Wextra -Werror tests/test_suite.cpp -Iinclude -o /tmp/test_suite
/tmp/test_suite