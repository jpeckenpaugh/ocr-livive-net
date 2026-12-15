<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# ocr-livive-net

Browser-native OCR written from scratch in Rust and compiled to WebAssembly — four transparent classifiers train and run entirely client-side, with zero ML dependencies.

[![CI](https://github.com/jpeckenpaugh/ocr-livive-net/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/ocr-livive-net/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-ocr.livive.net-blue.svg)](https://ocr.livive.net/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

**▶ [Try it in the browser](https://ocr.livive.net/)** — draw a character, train a
model, and watch four classifiers vote in real time.

<p align="center">
  <a href="https://ocr.livive.net/">
    <img src="docs/assets/demos/latest/demo.gif" alt="30-second ocr-livive-net demo: drawing a digit, training the four classifiers, and inspecting accuracy, confusion matrices, and ONNX export" width="100%">
  </a>
</p>
<p align="center"><sub>30-second demo · <a href="https://ocr.livive.net/">Try live</a> · <a href="https://www.livive.net/p/ocr-livive-net/">Livive project page</a></sub></p>

## What it is

- **Four classifiers, one page.** Centroid (~77%), 3-NN (~92%), perceptron
  (~88%), and a hand-written 784→64→10 MLP (~94%) train on 10,000 MNIST images
  and score on 1,000. The MLP width is the fixed compile-time constant
  `HIDDEN = 64` in `src/mlp.rs` (no width presets).
- **Zero ML dependencies.** Only `wasm-bindgen` and `serde` at the JS boundary;
  every distance, vote, and gradient is inspectable arithmetic.
- **MNIST-grade preprocessing.** Bounding box, box filter to 20×20, and
  center-of-mass placement in a 28×28 frame — all in Rust.
- **Digits, letters, or both.** Train on MNIST, EMNIST Letters, or the combined
  36-class alphabet, from 10 to 60,000 samples.
- **Analytics and export.** Live learning curves, confusion matrices, hard-case
  galleries, IndexedDB model caching, and a zero-dependency ONNX serializer.

## Quick start

```sh
make check        # fmt + clippy + tests + JS syntax check
make test         # run the Rust test suite
make eval         # native train + test accuracy via config/default.toml
make eval-onnx    # ONNX checker + Rust/ONNX parity on 200 held-out samples (needs uv)
make wasm         # build the wasm package into pkg/
make serve        # serve the app at http://localhost:8000/
```

`make wasm` requires `wasm-bindgen-cli` 0.2.129; `make play` runs the same app
through Docker Compose.

## Documentation

| Doc | Contents |
| --- | --- |
| [Architecture & Classifiers](docs/architecture.md) | classifier table, MNIST preprocessing, repository layout |
| [Development & Deployment](docs/development.md) | toolchain setup, `Makefile` targets, GitHub Pages CI |

## Project layout

```
src/        Rust crate: preprocessing and the four classifiers
web/        browser UI, training worker, IndexedDB model cache
examples/   eval.rs — native train + test accuracy
tests/      classifier integration tests
scripts/    wasm build, local server, showcase recorder
data/       MNIST/EMNIST subsets as raw bytes + build scripts
config/     default.toml run settings
docker/     build and play images
docs/       architecture, development, and demo media
pkg/        prebuilt wasm-bindgen package served by index.html
```

## License

MIT — see [LICENSE](LICENSE).

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/ocr-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/ocr-livive-net)
