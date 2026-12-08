FROM rust:1.99.1-bookworm AS build

RUN rustup component add rustfmt clippy \
    && rustup target add wasm32-unknown-unknown \
    && cargo install wasm-bindgen-cli --version 0.2.129 --locked

RUN apt-get update && apt-get install -y --no-install-recommends \
    nodejs \
    python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . .

CMD ["sh", "-c", "cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test --all-targets"]

FROM python:3.12-slim AS play

WORKDIR /app
COPY --from=build /workspace /app

EXPOSE 8000
CMD ["./scripts/serve.sh", "8000"]
