<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive.net" />
  </a>
</p>

# ocr-livive-net

Browser-native OCR from scratch in WebAssembly. Four transparent classifiers (Centroid, k-NN, Perceptron, hand-written MLP), zero ML dependencies, and paper-and-pencil auditable arithmetic.

**▶ [Try it live](https://ocr.livive.net)**

[![ocr-livive-net demo](docs/assets/demos/latest/demo.gif)](https://ocr.livive.net/)

## Quick Start

```bash
make test         # run Rust tests
make eval         # native train + test accuracy (uses config/default.toml)
make wasm         # build WebAssembly package into pkg/
make serve        # serve locally at http://localhost:8000/
make play         # serve via Docker Compose at http://localhost:8000/
```

## Documentation

- [Architecture & Classifiers](docs/architecture.md) — classifier table, MNIST preprocessing, and repository layout
- [Development & Deployment](docs/development.md) — toolchain setup, `Makefile` targets, and GitHub Pages CI

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/ocr-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/ocr-livive-net)
