# Development & Deployment

## Prerequisites

- Rust `1.99.1` (pinned in `rust-toolchain.toml`)
- `wasm-bindgen-cli` `0.2.129`:

```bash
cargo install wasm-bindgen-cli --version 0.2.129 --locked
```

- For ONNX parity checks only: Python 3.12 with the pinned tools in `scripts/requirements-onnx.txt` (`onnx`, `onnxruntime`, `numpy`). The Rust crate itself keeps zero ML/ONNX dependencies.

## Common Commands

```bash
make check          # fmt + clippy + tests + JS syntax check
make test           # cargo test --all-targets
make eval           # native train + test accuracy using config/default.toml
make eval-artifacts # write parity artifacts into target/eval
make verify-onnx    # validate target/eval ONNX models and compare with Rust (needs uv)
make eval-onnx      # eval-artifacts + verify-onnx
make baseline       # refresh data/baseline.json for 10/100/1000/10000/60000
make wasm           # build WebAssembly package into pkg/
make serve          # serve locally at http://localhost:8000/
make play           # build and serve in Docker at http://localhost:8000/
make build-env      # run fmt, clippy, and tests inside the build container
```

Rebuild the dataset (already committed) with `python3 data/build.py`.

`config/default.toml` holds run settings for `examples/eval.rs` only: `data_dir`, `seed`, and the `classifiers` list. Model architecture is compiled into `src/` (the MLP width is the fixed constant `mlp::HIDDEN = 64`, with no presets); the local server port comes from `make serve PORT=...`, not from the config file.

## Native evaluation

```bash
cargo run --release --example eval -- --config config/default.toml \
  [--train-size 10000] [--sample-count 200] \
  [--emit-dir target/eval | --write-baseline data/baseline.json]
```

- Training data is `data/train-{train-size}.u8` with `train-{train-size}-labels.u8` (committed sizes: 10, 100, 1000, 10000, 60000). Default is 10000.
- Accuracy is measured on `data/test-1000.u8` (1,000 test images).
- The eval fails with a nonzero exit code on a missing or malformed `--config`, an unknown classifier, an unknown flag, or a sample count larger than the held-out test set.
- `--write-baseline data/baseline.json` evaluates every size plotted by the browser (`10, 100, 1000, 10000, 60000`) with the configured classifiers and rewrites the JSON used by the learning-curve chart.

### Fixed held-out parity sample

`--emit-dir DIR` writes a deterministic report for the first `--sample-count` images of `data/test-1000.u8` (default **200**, indices `0..199`; these images are never used for training):

```text
DIR/meta.json            hidden width, train size, sample count, per-method class counts
DIR/sample.u8            sample_count × 784 raw bytes (row-major 28×28, 0..255)
DIR/sample-labels.u8     sample_count labels
DIR/rust.csv             method,i,label,pred,vals  (Rust predictions + per-sample values)
DIR/onnx/centroid.onnx
DIR/onnx/knn.onnx
DIR/onnx/perceptron.onnx
DIR/onnx/mlp.onnx
```

`rust.csv` `vals` are Euclidean distances for centroid, neighbour labels for kNN, and class probabilities for perceptron/MLP.

### ONNX parity verification

```bash
make eval-onnx
# or, with an existing artifact directory and pinned tools:
uv run --python 3.12 --with onnx==1.23.2 --with onnxruntime==1.32.0 \
  --with numpy==2.5.5 python scripts/verify_onnx.py target/eval
```

`scripts/verify_onnx.py` runs `onnx.checker.check_model(..., full_check=True)`, strict shape inference, output/initializer shape checks against the trained instance, and an ONNX Runtime comparison against `rust.csv`. It exits nonzero on any invalid graph, shape drift, or disagreement.

Agreed checks on the 200-sample default run:

| Method | Output compared | Agreement required | Tolerance |
| --- | --- | --- | --- |
| Perceptron | `probabilities [1, C]` | 100% argmax | max abs diff ≤ `1e-4` |
| MLP | `probabilities [1, C]` | 100% argmax | max abs diff ≤ `1e-4` |
| Centroid | `distances [1, C]` | 100% argmin | max abs diff ≤ `1e-2` |
| kNN | `neighbor_labels [1, 3]`, `prediction [1]` | 100% exact | exact labels and prediction |

The verifier prints the sample count, per-method maximum absolute difference, tolerance, and a PASS/FAIL summary, which is also the evidence to quote in reports. Perceptron and MLP graphs divide raw pixels by 255 internally; centroid and kNN consume raw 0..255 pixels directly, so all four take the same raw input bytes as Rust.

Observed with `make eval-onnx` on the default configuration (train 10,000, seed 0, 200 held-out samples, Python 3.12, `onnx` 1.23.2, `onnxruntime` 1.32.0): centroid max abs distance difference `2.90e-4`, perceptron `1.43e-6`, MLP `6.56e-7`, kNN 200/200 exact neighbor labels and prediction. The tolerances above leave headroom for float32 summation order across platforms; any tighter disagreement fails CI for review.

### ONNX input/output contract

- Input: exactly one tensor `input_pixels`, **float32, shape `[1, 784]`**, row-major 28×28 pixels with values in **0..255** (the raw bytes passed to `predict`, or MNIST `.u8` rows cast to float32).
- Fixed batch size 1: `[N, 784]` for `N > 1`, `[1, 1, 28, 28]`, `[1, 28, 28]`, and raw RGBA canvases are unsupported. Drawing canvases must go through `preprocess()` first; there is no ONNX-side preprocessing or resizing.
- Opset 13 / IR version 7, float32 only, Softmax on `axis=1`.
- Normalization: perceptron and MLP include `input_pixels / 255` inside the graph; centroid and kNN do not rescale. Do not pre-divide inputs.
- Outputs (exported for the number of classes `C` in the trained model: 10 digits, 26 letters, 36 alphanumeric):
  - Perceptron / MLP: `probabilities [1, C]` — prediction is `argmax`.
  - Centroid: `distances [1, C]` — prediction is `argmin`.
  - kNN: `class_scores [1, C]` (weighted majority vote, `argmax`), `prediction [1]` (int64), `neighbor_labels [1, 3]` (int64, nearest first). The vote uses rank weights `[10, 6, 5]`, which for k=3 reproduces Rust's majority vote with nearest-neighbour tie-break.
- Limits: kNN export embeds the full training set and is rejected above 10,000 samples; ONNX inputs are not validated for out-of-range values (floats are used as given).

## Deploy

`.github/workflows/ci.yml` runs the Rust checks, the ONNX parity job, builds `pkg/`, and deploys to GitHub Pages on every push to `main`. In the repo settings, set Pages → Source to **GitHub Actions**.
