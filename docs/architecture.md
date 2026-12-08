# Architecture & Classifiers

All four classifiers train in the browser on 10,000 MNIST images (28×28) and are scored on 1,000 test images. Zero ML, tensor, or autograd crates are used—only `wasm-bindgen` and `serde` at the JS boundary.

## Classifiers

| Method | Model | Test accuracy |
|---|---|---|
| Centroid | 10 per-digit mean images; nearest by Euclidean distance | ~77% |
| k-NN (k=3) | the training set; 3 nearest vote | ~92% |
| Perceptron | 10×784 weights + softmax, mini-batch SGD | ~88% |
| MLP | 784→32 (ReLU)→10 softmax, hand-written backprop | ~93% |

## Preprocessing

Drawn digits go through `src/preprocess.rs`: integer grayscale, bounding box, box filter to 20×20, and center of mass placed at the center of the 28×28 frame (MNIST's own normalization).

## Repository Layout

```text
src/        Rust crate: image.rs, preprocess.rs, centroid.rs, knn.rs, perceptron.rs, mlp.rs, lib.rs (wasm boundary)
tests/      cargo tests
examples/   eval.rs: native train + test accuracy
config/     default.toml: run settings for native eval and local serving
data/       build.py and the MNIST subset as raw bytes (*.u8)
web/        app.js, worker.js (training off the main thread), styles.css
scripts/    build-web.sh, serve.sh
docker/     Dockerfile and compose.yaml for containerized build/test/serve
.github/    CI: test, build wasm, deploy to GitHub Pages
```
