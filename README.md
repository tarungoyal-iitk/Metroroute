# MetroRoute — High-Performance C++20 Routing Engine

MetroRoute is a self-contained, full-stack routing engine built in **C++20** and **Python** over OpenStreetMap road networks (Jaipur, India). It compiles drivable road networks into zero-copy `mmap()` binary archives (`MTRT` v2 + `MTRC` v1) and serves microsecond Contraction Hierarchies queries, 16-landmark ALT routing, curved polylines, turn-by-turn navigation, alternative routes, and multi-stop TSP optimization over a persistent IPC daemon and interactive Leaflet web map.

## Architecture
OpenStreetMap (OSMnx)
│
▼  etl/build_graph.py (--radius-km 14 / 28)
data/graph.bin     ──► Zero-copy "MTRT" v2 binary (CSR + reverse CSR + curves + string pool)
data/graph.bin.ch  ──► Zero-copy "MTRC" v1 binary (Dual time/distance Contraction Hierarchies)
│
▼  engine/ (C++20, -O3, POSIX mmap + std::span)
┌──────────────────────────────────────────────────────────────────────────────┐
│  Graph.hpp                : Zero-copy mmap() CSR & reverse-CSR loader        │
│  KDTree.hpp               : Exact Haversine 2D KD-Tree spatial index         │
│  Directions.hpp           : Spherical bearings & turn maneuver builder       │
│  ContractionHierarchy.hpp : Importance ordering, witness search, Stall-on-D  │
│  Router.hpp               : CH, ALT, Bidir A*, Dijkstra, k-paths, 2-opt TSP  │
│  main.cpp                 : Persistent stdin/stdout GeoJSON worker (--serve) │
└──────────────────────────────────────────────────────────────────────────────┘
│
▼  web/server.py & web/index.html
Interactive Dark-Mode Leaflet UI (Dual Search Cones, ALT Landmarks, Multi-Stop)
## Key Features

* **Zero-Copy `mmap()` Binary Archives (`MTRT` v2 & `MTRC` v1):** Maps road graphs and precomputed Contraction Hierarchies directly into virtual address space via POSIX `mmap()` and C++20 `std::span` in tens of microseconds with zero heap copies.
* **7 Routing Algorithms:**
  * **Contraction Hierarchies (`ch`):** Bidirectional upward/downward DAG search with Stall-on-Demand pruning and $O(\text{hops})$ recursive shortcut unpacking (~15–40 µs per query).
  * **ALT & Bidirectional ALT (`alt`, `bidir_alt`):** 16 peripheral landmarks selected via Farthest-Point Sampling with triangle-inequality lower bounds.
  * **Bidirectional & Unidirectional A\* (`bidir_astar`, `astar`):** Balanced consistent potentials over spherical Haversine bounds.
  * **Bidirectional & Unidirectional Dijkstra (`bidir_dijkstra`, `dijkstra`):** Exact baseline solvers over forward and reverse CSR adjacency arrays.
* **Left-Hand Traffic Turn Modeling & Navigation:** Edge-expanded search models intersection turn delays (`+5s` left, `+12s` right across traffic, `+45s` U-turn) and merges consecutive segments into clean turn-by-turn directions.
* **Alternative Routes ($k$-Paths) & Multi-Stop TSP:** Iterative edge penalization surfaces up to 3 distinct arterial corridors, while Nearest-Neighbor + 2-opt / Or-opt local search reorders multi-stop tours.

## Quick Start

### 1. Build and Run the 8-Suite Verification Runner
```bash
cd engine
g++ -std=c++20 -O3 -Wall -Wextra -Werror tests/test_suite.cpp -Iinclude -o /tmp/test_suite
/tmp/test_suite