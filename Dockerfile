FROM gcc:13-bookworm AS builder

WORKDIR /build
COPY engine/ ./engine/
RUN g++ -std=c++20 -O3 engine/src/main.cpp -Iengine/include -o /build/router

FROM python:3.12-slim

WORKDIR /app
RUN mkdir -p /app/engine
COPY --from=builder /build/router /usr/local/bin/router
COPY data/graph.bin ./data/graph.bin
COPY web/ ./web/

ENV ROUTER_BIN=/usr/local/bin/router
EXPOSE 8000

CMD ["python3", "web/server.py"]