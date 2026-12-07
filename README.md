cat << 'EOF' > README.md
# MetroRoute

High-performance C++20 and Python shortest-path routing engine built on real OpenStreetMap road networks (tested on Jaipur, India).

## Roadmap & Progress
- [x] **ETL Pipeline (`etl/`):** Extracts OpenStreetMap road networks via OSMnx and compiles them into a compact binary format (`graph.bin`).
- [x] **CSR Graph Loader (`engine/include/Graph.hpp`):** Loads nodes and directed edges into contiguous Compressed Sparse Row arrays for cache-friendly traversal.
- [x] **Spatial Indexing (`engine/include/KDTree.hpp`):** Flat 2D KD-Tree snapping arbitrary GPS coordinates to the nearest road intersection in microseconds.
- [ ] **Routing Engine:** Dijkstra and A* shortest-path algorithms (fastest time & shortest distance).
- [ ] **Visualization:** Interactive web map frontend for route inspection.

## Build & Run (Ubuntu / WSL)
```bash
cd engine
g++ -std=c++20 -O3 src/main.cpp -Iinclude -o router
./router
