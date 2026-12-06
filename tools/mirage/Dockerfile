# syntax=docker/dockerfile:1
# Needs vendor/ from tools/engine/fetch.sh (pinned libcactus.so + mirage.cact).
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY vendor/cactus ./vendor/cactus
RUN --mount=type=cache,id=mirage-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=mirage-target,target=/src/target \
    find crates -name '*.rs' -exec touch {} + \
    && cargo build --release --locked && cp target/release/mirage-frigate /mirage-frigate

FROM debian:bookworm-slim
COPY --from=build /mirage-frigate /app/mirage-frigate
COPY vendor/cactus/libcactus.so /app/libcactus.so
COPY vendor/models/mirage.cact /models/mirage.cact
USER 65532:65532
ENTRYPOINT ["/app/mirage-frigate"]
