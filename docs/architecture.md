# Architecture & Classifiers

All four classifiers train in the browser on 10,000 MNIST images (28×28) and are scored on 1,000 test images. Zero ML, tensor, or autograd crates are used—only `wasm-bindgen` and `serde` at the JS boundary.

## Classifiers

| Method | Model | Test accuracy |
|---|---|---|
| Centroid | 10 per-digit mean images; nearest by Euclidean distance | ~77% |
| k-NN (k=3) | the training set; 3 nearest vote | ~92% |
| Perceptron | 10×784 weights + softmax, mini-batch SGD | ~88% |
| MLP | 784→64 (ReLU)→10 softmax, hand-written backprop | ~94% |

The MLP hidden width is the compile-time constant `mlp::HIDDEN = 64` in `src/mlp.rs`; it is used by training, prediction, model metadata (`hyperparams.hidden_units`), and ONNX export. There are no width presets, and `config/default.toml` does not set architecture. Changing `HIDDEN` requires retraining and refreshing `data/baseline.json`.

For letters the output layer has 26 classes and for alphanumeric 36 (MLP `784→64→C`). The digit baseline (`data/baseline.json`) is produced by `make baseline`, which runs `examples/eval.rs` over the committed training subsets; `make eval-onnx` checks ONNX export shapes and Rust parity on 200 fixed held-out test images.

## Preprocessing

Drawn digits go through `src/preprocess.rs`: integer grayscale, bounding box, box filter to 20×20, and center of mass placed at the center of the 28×28 frame (MNIST's own normalization).

## Repository Layout

```text
src/        Rust crate: image.rs, preprocess.rs, centroid.rs, knn.rs, perceptron.rs, mlp.rs, onnx.rs, lib.rs (wasm boundary)
tests/      cargo tests
examples/   eval.rs: native train + test accuracy, ONNX parity artifacts, baseline refresh
config/     default.toml: run settings for examples/eval.rs only
data/       build.py and the MNIST subset as raw bytes (*.u8)
web/        app.js, worker.js (training off the main thread), styles.css
scripts/    build-web.sh, serve.sh, verify_onnx.py, requirements-onnx.txt
docker/     Dockerfile and compose.yaml for containerized build/test/serve
.github/    CI: test, ONNX parity, build wasm, deploy to GitHub Pages
```
