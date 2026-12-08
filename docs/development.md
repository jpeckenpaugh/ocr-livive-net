# Development & Deployment

## Prerequisites

- Rust `1.99.1` (pinned in `rust-toolchain.toml`)
- `wasm-bindgen-cli` `0.2.129`:

```bash
cargo install wasm-bindgen-cli --version 0.2.129 --locked
```

## Common Commands

```bash
make check        # fmt + clippy + tests + JS syntax check
make test         # cargo test --all-targets
make eval         # native train + test accuracy using config/default.toml
make wasm         # build WebAssembly package into pkg/
make serve        # serve locally at http://localhost:8000/
make play         # build and serve in Docker at http://localhost:8000/
make build-env    # run fmt, clippy, and tests inside the build container
```

Rebuild the dataset (already committed) with `python3 data/build.py`.

## Deploy

`.github/workflows/ci.yml` runs the Rust checks, builds `pkg/`, and deploys to GitHub Pages on every push to `main`. In the repo settings, set Pages → Source to **GitHub Actions**.
