#!/usr/bin/env python3
"""Validate exported ONNX models and compare them with Rust predictions.

Reads the artifacts written by:

    cargo run --release --example eval -- --config config/default.toml --emit-dir target/eval

Expected files in ARTIFACT_DIR:
    meta.json, sample.u8, sample-labels.u8, rust.csv, onnx/{method}.onnx

Checks:
  * onnx.checker full check and strict shape inference for every model
  * opset / IR version, input contract ([1, 784] float32), output names and shapes
  * initializer names, dtypes, and dimensions against the trained instance
  * ONNX Runtime predictions/probabilities/distances against rust.csv using the
    same raw 0..255 pixel inputs (the perceptron and MLP graphs divide by 255
    internally, matching Rust; centroid and kNN consume raw pixels directly)

Exit status is non-zero on any validation failure, shape drift, or disagreement.

Run (pinned versions, see scripts/requirements-onnx.txt):
    uv run --python 3.12 --with onnx==1.23.2 --with onnxruntime==1.32.0 \
        --with numpy==2.5.5 python scripts/verify_onnx.py target/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, checker, numpy_helper, shape_inference
import onnxruntime as ort

TOL_PROBS = 1e-4
TOL_DIST = 1e-2
EXPECTED_METHODS = ("centroid", "knn", "perceptron", "mlp")
EXPECTED_HIDDEN = 64
IMAGE_LEN = 784
OPSET = 13
IR_VERSION = 7
INPUT_NAME = "input_pixels"

FLOAT = TensorProto.FLOAT
INT64 = TensorProto.INT64
ORT_TO_ELEM_TYPE = {"tensor(float)": FLOAT, "tensor(int64)": INT64}


class VerifyError(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerifyError(message)


def format_diff(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3e}"


def load_rust_csv(path: pathlib.Path, sample_count: int) -> dict[str, list[dict]]:
    by_method: dict[str, dict[int, dict]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require(
            reader.fieldnames == ["method", "i", "label", "pred", "vals"],
            f"rust.csv header changed: {reader.fieldnames}",
        )
        for row in reader:
            method = row["method"]
            index = int(row["i"])
            require(
                0 <= index < sample_count,
                f"rust.csv index {index} out of range for {sample_count} samples",
            )
            slot = by_method.setdefault(method, {})
            require(index not in slot, f"rust.csv duplicate row for {method}[{index}]")
            slot[index] = row
    result: dict[str, list[dict]] = {}
    for method, rows in by_method.items():
        require(
            sorted(rows) == list(range(sample_count)),
            f"rust.csv rows for {method} do not cover 0..{sample_count - 1}",
        )
        result[method] = [rows[i] for i in range(sample_count)]
    return result


def expected_tensors(method: str, meta: dict) -> tuple[dict[str, tuple[list[int], int, object]], dict[str, tuple[list[int], str]]]:
    c = meta["num_classes"]
    hidden = meta["hidden_units"]
    train_size = meta["train_size"]
    if method == "centroid":
        inits = {
            "means": ([c, IMAGE_LEN], FLOAT, None),
            "axes": ([1], INT64, [1]),
            "out_shape": ([2], INT64, [1, -1]),
        }
        outputs = {"distances": ([1, c], "tensor(float)")}
    elif method == "perceptron":
        inits = {
            "scale_255": ([1], FLOAT, [255.0]),
            "weights": ([c, IMAGE_LEN], FLOAT, None),
            "bias": ([c], FLOAT, None),
        }
        outputs = {"probabilities": ([1, c], "tensor(float)")}
    elif method == "mlp":
        inits = {
            "scale_255": ([1], FLOAT, [255.0]),
            "w1": ([hidden, IMAGE_LEN], FLOAT, None),
            "b1": ([hidden], FLOAT, None),
            "w2": ([c, hidden], FLOAT, None),
            "b2": ([c], FLOAT, None),
        }
        outputs = {"probabilities": ([1, c], "tensor(float)")}
    elif method == "knn":
        k = 3
        inits = {
            "train_images": ([train_size, IMAGE_LEN], FLOAT, None),
            "train_labels": ([train_size], INT64, None),
            "neg_one": ([1], FLOAT, [-1.0]),
            "K": ([1], INT64, [k]),
            "depth": ([], INT64, [c]),
            "onehot_values": ([2], FLOAT, [0.0, 1.0]),
            "rank_weights": ([1, k, 1], FLOAT, [10.0, 6.0, 5.0]),
            "axes0": ([1], INT64, [0]),
            "axes1": ([1], INT64, [1]),
            "out_shape": ([2], INT64, [1, -1]),
        }
        outputs = {
            "class_scores": ([1, c], "tensor(float)"),
            "prediction": ([1], "tensor(int64)"),
            "neighbor_labels": ([1, k], "tensor(int64)"),
        }
    else:
        raise VerifyError(f"unknown method in meta.json: {method}")
    return inits, outputs


def verify_initializers(model: onnx.ModelProto, expected: dict) -> None:
    actual = {init.name: init for init in model.graph.initializer}
    for name, init in actual.items():
        require(bool(name), "initializer is missing its TensorProto.name field")
    require(
        set(actual) == set(expected),
        f"initializer names drifted: expected {sorted(expected)}, got {sorted(actual)}",
    )
    for name, (dims, elem_type, const_values) in expected.items():
        init = actual[name]
        require(
            init.data_type == elem_type,
            f"initializer {name} dtype {init.data_type} != expected {elem_type}",
        )
        require(
            list(init.dims) == dims,
            f"initializer {name} dims {list(init.dims)} != expected {dims}",
        )
        array = numpy_helper.to_array(init)
        require(
            list(array.shape) == dims,
            f"initializer {name} data shape {list(array.shape)} != declared {dims}",
        )
        if const_values is not None:
            expected_array = np.array(const_values, dtype=array.dtype).reshape(array.shape)
            require(
                np.array_equal(array, expected_array),
                f"initializer {name} values {array.tolist()} != expected {const_values}",
            )


def verify_io(model: onnx.ModelProto, session: ort.InferenceSession, outputs: dict, method: str) -> None:
    inputs = session.get_inputs()
    require(len(inputs) == 1, f"{method}: expected one input, got {[i.name for i in inputs]}")
    inp = inputs[0]
    require(inp.name == INPUT_NAME, f"{method}: input name {inp.name!r} != {INPUT_NAME!r}")
    require(inp.type == "tensor(float)", f"{method}: input type {inp.type!r} != 'tensor(float)'")
    require(
        list(inp.shape) == [1, IMAGE_LEN],
        f"{method}: input shape {inp.shape} != [1, {IMAGE_LEN}]",
    )
    actual_outputs = {out.name: out for out in session.get_outputs()}
    require(
        set(actual_outputs) == set(outputs),
        f"{method}: output names {sorted(actual_outputs)} != expected {sorted(outputs)}",
    )
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    inferred_outputs = {
        vi.name: (
            [d.dim_value for d in vi.type.tensor_type.shape.dim],
            vi.type.tensor_type.elem_type,
        )
        for vi in inferred.graph.output
    }
    for name, (dims, ort_type) in outputs.items():
        out = actual_outputs[name]
        require(
            list(out.shape) == dims,
            f"{method}: output {name} shape {out.shape} != expected {dims}",
        )
        require(
            out.type == ort_type,
            f"{method}: output {name} type {out.type!r} != expected {ort_type!r}",
        )
        inf_dims, inf_type = inferred_outputs[name]
        require(
            inf_dims == dims,
            f"{method}: inferred output {name} shape {inf_dims} != expected {dims}",
        )
        require(
            inf_type == ORT_TO_ELEM_TYPE[ort_type],
            f"{method}: inferred output {name} dtype {inf_type} != expected {ORT_TO_ELEM_TYPE[ort_type]} ({ort_type})",
        )


def compare_method(
    method: str,
    meta: dict,
    raw: np.ndarray,
    labels: np.ndarray,
    rust_rows: list[dict],
    model: onnx.ModelProto,
    session: ort.InferenceSession,
) -> dict:
    c = meta["num_classes"]
    sample_count = len(raw)
    x = raw.astype(np.float32)  # raw 0..255 float32, identical to Rust's input bytes
    max_diff = 0.0
    agreed = 0
    ort_correct = 0
    rust_correct = 0
    mismatches: list[tuple] = []

    for i in range(sample_count):
        row = rust_rows[i]
        label = int(row["label"])
        rust_pred = int(row["pred"])
        require(label == int(labels[i]), f"{method}[{i}]: rust.csv label {label} != labels file {int(labels[i])}")
        raw_values = [float(v) for v in row["vals"].split()]
        feed = {INPUT_NAME: x[i : i + 1]}
        ort_out = session.run(None, feed)

        if method == "centroid":
            values = ort_out[0][0]
            require(values.shape == (c,), f"centroid[{i}]: ORT distances shape {values.shape} != ({c},)")
            require(len(raw_values) == c, f"centroid[{i}]: rust.csv has {len(raw_values)} distances, expected {c}")
            rust_values = np.array(raw_values, dtype=np.float64)
            max_diff = max(max_diff, float(np.max(np.abs(values - rust_values))))
            ort_pred = int(np.argmin(values))
            rust_vals_pred = int(np.argmin(rust_values))
            require(
                ort_pred == rust_vals_pred,
                f"centroid[{i}]: ORT argmin {ort_pred} != Rust distances argmin {rust_vals_pred}",
            )
        elif method in ("perceptron", "mlp"):
            values = ort_out[0][0]
            require(values.shape == (c,), f"{method}[{i}]: ORT probabilities shape {values.shape} != ({c},)")
            require(len(raw_values) == c, f"{method}[{i}]: rust.csv has {len(raw_values)} probabilities, expected {c}")
            rust_values = np.array(raw_values, dtype=np.float32)
            max_diff = max(max_diff, float(np.max(np.abs(values - rust_values))))
            ort_pred = int(np.argmax(values))
            rust_vals_pred = int(np.argmax(rust_values))
            require(
                ort_pred == rust_vals_pred,
                f"{method}[{i}]: ORT argmax {ort_pred} != Rust probabilities argmax {rust_vals_pred}",
            )
            require(
                bool(np.all(np.isfinite(values))) and abs(float(values.sum()) - 1.0) < 1e-5,
                f"{method}[{i}]: ORT probabilities are not a finite distribution",
            )
        elif method == "knn":
            scores, prediction, neighbor_labels = ort_out
            require(scores.shape == (1, c), f"knn[{i}]: class_scores shape {scores.shape} != (1, {c})")
            require(prediction.shape == (1,), f"knn[{i}]: prediction shape {prediction.shape} != (1,)")
            rust_neighbors = [int(v) for v in row["vals"].split()]
            ort_neighbors = [int(v) for v in neighbor_labels[0]]
            require(
                ort_neighbors == rust_neighbors,
                f"knn[{i}]: ORT neighbor labels {ort_neighbors} != Rust {rust_neighbors}",
            )
            require(
                int(np.argmax(scores[0])) == int(prediction[0]),
                f"knn[{i}]: class_scores argmax != prediction output",
            )
            ort_pred = int(prediction[0])
            rust_vals_pred = None
        else:
            raise VerifyError(f"unexpected method {method}")

        if ort_pred != rust_pred or (rust_vals_pred is not None and rust_vals_pred != rust_pred):
            mismatches.append((i, ort_pred, rust_pred, label))
        else:
            agreed += 1
        ort_correct += int(ort_pred == label)
        rust_correct += int(rust_pred == label)

    if method == "centroid":
        tolerance = TOL_DIST
        ok = max_diff <= tolerance and not mismatches
        tolerance_text = f"<= {tolerance:g}"
    elif method in ("perceptron", "mlp"):
        tolerance = TOL_PROBS
        ok = max_diff <= tolerance and not mismatches
        tolerance_text = f"<= {tolerance:g}"
    else:
        tolerance = None
        ok = not mismatches
        tolerance_text = "exact labels + prediction"

    return {
        "method": method,
        "samples": sample_count,
        "agreed": agreed,
        "max_diff": max_diff if method != "knn" else None,
        "tolerance_text": tolerance_text,
        "ort_accuracy": ort_correct,
        "rust_accuracy": rust_correct,
        "mismatches": mismatches,
        "ok": ok,
    }


def verify_method(method: str, meta: dict, artifact_dir: pathlib.Path, raw: np.ndarray, labels: np.ndarray, rust_rows: list[dict]) -> dict:
    entry = meta["methods"][method]
    require(entry["samples"] == len(raw), f"{method}: meta samples {entry['samples']} != sample file count {len(raw)}")
    meta["num_classes"] = entry["num_classes"]
    inits, outputs = expected_tensors(method, meta)
    if method == "mlp":
        require(
            meta["hidden_units"] == EXPECTED_HIDDEN,
            f"mlp: hidden_units {meta['hidden_units']} != documented HIDDEN={EXPECTED_HIDDEN}",
        )

    path = artifact_dir / "onnx" / f"{method}.onnx"
    require(path.exists(), f"missing ONNX export: {path}")
    model = onnx.load(str(path))
    checker.check_model(model, full_check=True)
    require(model.ir_version == IR_VERSION, f"{method}: IR version {model.ir_version} != {IR_VERSION}")
    require(
        len(model.opset_import) == 1 and model.opset_import[0].version == OPSET,
        f"{method}: opset import drifted: {[(o.domain, o.version) for o in model.opset_import]}",
    )
    shape_inference.infer_shapes(model, strict_mode=True)
    verify_initializers(model, inits)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    verify_io(model, session, outputs, method)
    result = compare_method(method, meta, raw, labels, rust_rows, model, session)
    result["num_classes"] = entry["num_classes"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("artifact_dir", nargs="?", default="target/eval", help="directory written by eval --emit-dir")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="do not fail when one of centroid/knn/perceptron/mlp is absent from meta.json",
    )
    args = parser.parse_args()
    artifact_dir = pathlib.Path(args.artifact_dir)

    try:
        meta = json.loads((artifact_dir / "meta.json").read_text())
        raw = np.frombuffer((artifact_dir / "sample.u8").read_bytes(), dtype=np.uint8)
        require(
            raw.size == meta["sample_count"] * IMAGE_LEN,
            f"sample.u8 has {raw.size} bytes, expected {meta['sample_count']} * {IMAGE_LEN}",
        )
        raw = raw.reshape(-1, IMAGE_LEN)
        labels = np.frombuffer((artifact_dir / "sample-labels.u8").read_bytes(), dtype=np.uint8)
        require(
            labels.size == meta["sample_count"],
            f"sample-labels.u8 has {labels.size} labels, expected {meta['sample_count']}",
        )
        require(meta["image_len"] == IMAGE_LEN, f"meta image_len {meta['image_len']} != {IMAGE_LEN}")
        require(
            meta["hidden_units"] == EXPECTED_HIDDEN,
            f"meta hidden_units {meta['hidden_units']} != documented {EXPECTED_HIDDEN}",
        )
        rust = load_rust_csv(artifact_dir / "rust.csv", meta["sample_count"])
        methods = list(meta["methods"])
        missing = [m for m in EXPECTED_METHODS if m not in methods]
        if missing and not args.allow_missing:
            raise VerifyError(f"missing methods in artifacts: {missing} (emit all four or pass --allow-missing)")
        unknown = [m for m in methods if m not in EXPECTED_METHODS]
        require(not unknown, f"unknown methods in meta.json: {unknown}")
    except (OSError, ValueError, KeyError, VerifyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    ordered = [m for m in EXPECTED_METHODS if m in methods]
    results: list[dict] = []
    for method in ordered:
        try:
            if method not in rust:
                raise VerifyError(f"rust.csv has no rows for {method}")
            result = verify_method(method, meta, artifact_dir, raw, labels, rust[method])
        except Exception as exc:  # noqa: BLE001 - report every checker/ORT failure as a failed check
            message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            print(f"{method:<10} samples={meta.get('sample_count', '?')} FAIL: {message}")
            results.append({"method": method, "ok": False, "failed_before_compare": True})
            continue

        details = []
        if result["mismatches"]:
            details.append(f"first mismatches (i, ort, rust, label): {result['mismatches'][:5]}")
        line = (
            f"{method:<10} samples={result['samples']} "
            f"agreement={result['agreed']}/{result['samples']} "
            f"max_abs_diff={format_diff(result['max_diff'])} "
            f"tolerance={result['tolerance_text']} "
            f"accuracy: ort={result['ort_accuracy']}/{result['samples']} rust={result['rust_accuracy']}/{result['samples']} "
            f"{'PASS' if result['ok'] else 'FAIL'}"
        )
        print(line)
        for extra in details:
            print(f"  {extra}")
        results.append(result)

    ok = bool(results) and all(r["ok"] for r in results)
    numeric = [r for r in results if r.get("max_diff") is not None]
    print(
        "summary: "
        f"samples={meta['sample_count']} "
        f"max_abs_diff(probabilities)={format_diff(max((r['max_diff'] for r in numeric if r['method'] in ('perceptron', 'mlp')), default=None))} "
        f"max_abs_diff(distances)={format_diff(max((r['max_diff'] for r in numeric if r['method'] == 'centroid'), default=None))} "
        f"tolerances: probabilities<={TOL_PROBS:g}, distances<={TOL_DIST:g}, kNN exact neighbor labels+prediction "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
