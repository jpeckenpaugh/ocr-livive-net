use ocr::image::{argmax, softmax, Image, IMAGE_LEN, IMAGE_SIDE};
use ocr::mlp::HIDDEN;
use ocr::{centroid, knn, mlp, perceptron, preprocess};

const NUM_CLASSES: usize = 10;

/// Ten synthetic digits: class `c` lights row band `c` (rows 2c..2c+2).
fn synthetic() -> (Vec<Image>, Vec<u8>) {
    let mut images = Vec::new();
    let mut labels = Vec::new();
    for rep in 0..4u8 {
        for c in 0..NUM_CLASSES {
            let mut px = vec![rep * 5; IMAGE_LEN];
            for y in 2 * c + 4..2 * c + 6 {
                for x in 4..24 {
                    px[y * IMAGE_SIDE + x] = 255 - rep * 10;
                }
            }
            images.push(Image::new(px));
            labels.push(c as u8);
        }
    }
    (images, labels)
}

#[test]
fn softmax_sums_to_one_and_argmax_ties_low() {
    let p = softmax(&[1.0, 2.0, 3.0]);
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(argmax(&[0.5, 0.9, 0.9]), 1);
}

#[test]
fn centroid_means_and_prediction() {
    let (images, labels) = synthetic();
    let model = centroid::train(&images, &labels);
    // Background pixel mean for class 0 = (0 + 5 + 10 + 15) / 4.
    assert_eq!(model.means[0], 7.5);
    for (img, &l) in images.iter().zip(&labels) {
        assert_eq!(centroid::predict(&model, img).prediction, l);
    }
}

#[test]
fn knn_votes_and_neighbors() {
    let (images, labels) = synthetic();
    let model = knn::train(&images, &labels);
    let ev = knn::predict(&model, &images[3]);
    assert_eq!(ev.prediction, 3);
    assert_eq!(ev.neighbors.len(), knn::K);
    assert_eq!(ev.neighbors[0].distance, 0.0);
    assert_eq!(ev.votes.iter().map(|&v| v as usize).sum::<usize>(), knn::K);
}

#[test]
fn perceptron_and_mlp_fit_synthetic_set() {
    let (images, labels) = synthetic();
    let p = perceptron::train(&images, &labels, 0);
    let m = mlp::train(&images, &labels, 0);
    assert!(p.loss_curve.last() < p.loss_curve.first());
    assert!(m.loss_curve.last() < m.loss_curve.first());
    for (img, &l) in images.iter().zip(&labels) {
        assert_eq!(perceptron::predict(&p, img).prediction, l);
        assert_eq!(mlp::predict(&m, img).prediction, l);
    }
}

#[test]
fn mlp_gradient_matches_finite_difference() {
    let (images, labels) = synthetic();
    let x = ocr::image::scale_images(&images);
    let model = mlp::init(10, 1);
    let batch: Vec<usize> = (0..images.len()).collect();
    let g = mlp::gradient(&model, &x, &labels, &batch);
    let eps = 1e-2;
    for &i in &[0usize, 5, 17] {
        let mut plus = model.clone();
        plus.w2[i] += eps;
        let mut minus = model.clone();
        minus.w2[i] -= eps;
        let lp = mlp::gradient(&plus, &x, &labels, &batch).loss;
        let lm = mlp::gradient(&minus, &x, &labels, &batch).loss;
        let numeric = (lp - lm) / (2.0 * eps);
        assert!(
            (numeric - g.w2[i]).abs() < 1e-3,
            "w2[{i}]: {numeric} vs {}",
            g.w2[i]
        );
    }
}

#[test]
fn preprocess_grayscale_formula() {
    assert_eq!(preprocess::grayscale(&[255, 0, 0, 255], 1, 1), vec![76]);
    assert_eq!(preprocess::grayscale(&[128, 128, 128, 0], 1, 1), vec![128]);
}

#[test]
fn preprocess_blank_and_centered_square() {
    let (w, h) = (100usize, 100usize);
    let blank = vec![0u8; w * h * 4];
    assert!(preprocess::preprocess(&blank, 100, 100)
        .pixels()
        .iter()
        .all(|&p| p == 0));

    // White 40x40 square in the top-left corner → 20x20 block centered in 28x28.
    let mut rgba = blank;
    for y in 0..40 {
        for x in 0..40 {
            rgba[(y * w + x) * 4..(y * w + x) * 4 + 3].copy_from_slice(&[255, 255, 255]);
        }
    }
    let img = preprocess::preprocess(&rgba, 100, 100);
    let px = img.pixels();
    assert_eq!(px[4 * IMAGE_SIDE + 4], 255);
    assert_eq!(px[23 * IMAGE_SIDE + 23], 255);
    assert_eq!(px[3 * IMAGE_SIDE + 3], 0);
    assert_eq!(px[24 * IMAGE_SIDE + 24], 0);
}

fn read_varint(bytes: &[u8], cursor: &mut usize) -> u64 {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = bytes[*cursor];
        *cursor += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
    }
}

/// Minimal protobuf reader covering the wire types the ONNX serializer emits:
/// varints (0) and length-delimited messages, strings, and raw bytes (2).
fn parse_fields(bytes: &[u8]) -> Vec<(u32, u8, u64, &[u8])> {
    let mut fields = Vec::new();
    let mut cursor = 0;
    let empty: &[u8] = &[];
    while cursor < bytes.len() {
        let key = read_varint(bytes, &mut cursor);
        let number = (key >> 3) as u32;
        let wire = (key & 7) as u8;
        match wire {
            0 => {
                let value = read_varint(bytes, &mut cursor);
                fields.push((number, wire, value, empty));
            }
            2 => {
                let len = read_varint(bytes, &mut cursor) as usize;
                let data = &bytes[cursor..cursor + len];
                cursor += len;
                fields.push((number, wire, 0, data));
            }
            other => panic!("unexpected wire type {other} in field {number}"),
        }
    }
    fields
}

struct TensorView {
    name: String,
    dims: Vec<i64>,
    data_type: u64,
    data_len: usize,
}

fn model_tensors(model: &[u8]) -> Vec<TensorView> {
    let graph = parse_fields(model)
        .into_iter()
        .find(|&(number, wire, _, _)| number == 7 && wire == 2)
        .expect("ModelProto.graph")
        .3;
    let mut tensors = Vec::new();
    for (number, wire, _, data) in parse_fields(graph) {
        if number != 5 || wire != 2 {
            continue;
        }
        let mut tensor = TensorView {
            name: String::new(),
            dims: Vec::new(),
            data_type: 0,
            data_len: 0,
        };
        for (field, field_wire, varint, field_data) in parse_fields(data) {
            match (field, field_wire) {
                (1, 0) => tensor.dims.push(varint as i64),
                (2, 0) => tensor.data_type = varint,
                (8, 2) => tensor.name = String::from_utf8(field_data.to_vec()).expect("utf8 name"),
                (9, 2) => tensor.data_len = field_data.len(),
                _ => {}
            }
        }
        tensors.push(tensor);
    }
    tensors
}

fn assert_onnx_tensors(model: &[u8], expected: &[(&str, &[i64], u64, usize)]) {
    let tensors = model_tensors(model);
    assert_eq!(tensors.len(), expected.len(), "initializer count");
    for (name, dims, data_type, data_len) in expected {
        let tensor = tensors
            .iter()
            .find(|t| t.name == *name)
            .unwrap_or_else(|| panic!("missing initializer {name}"));
        assert_eq!(tensor.dims, *dims, "{name} dims");
        assert_eq!(tensor.data_type, *data_type, "{name} data_type");
        assert_eq!(tensor.data_len, *data_len, "{name} raw data length");
    }
}

#[test]
fn mlp_hyperparams_and_tensor_lengths_match_compiled_width() {
    assert_eq!(
        HIDDEN, 64,
        "update docs, baseline, and ONNX parity expectations with HIDDEN"
    );
    let (images, labels) = synthetic();
    for model in [mlp::init(NUM_CLASSES, 0), mlp::train(&images, &labels, 0)] {
        assert_eq!(model.num_classes, NUM_CLASSES);
        assert_eq!(model.hyperparams.num_classes as usize, NUM_CLASSES);
        assert_eq!(model.hyperparams.hidden_units as usize, HIDDEN);
        assert_eq!(model.w1.len(), HIDDEN * IMAGE_LEN);
        assert_eq!(model.b1.len(), HIDDEN);
        assert_eq!(model.w2.len(), NUM_CLASSES * HIDDEN);
        assert_eq!(model.b2.len(), NUM_CLASSES);
    }
}

#[test]
fn onnx_initializers_match_trained_model_shapes() {
    let (images, labels) = synthetic();
    let n = images.len();
    let classes = NUM_CLASSES as i64;
    let hidden = HIDDEN as i64;

    let c = centroid::train(&images, &labels);
    assert_onnx_tensors(
        &ocr::onnx::export_centroid(&c),
        &[
            (
                "means",
                &[classes, IMAGE_LEN as i64],
                1,
                NUM_CLASSES * IMAGE_LEN * 4,
            ),
            ("axes", &[1], 7, 8),
            ("out_shape", &[2], 7, 16),
        ],
    );

    let p = perceptron::train(&images, &labels, 0);
    assert_onnx_tensors(
        &ocr::onnx::export_perceptron(&p),
        &[
            ("scale_255", &[1], 1, 4),
            (
                "weights",
                &[classes, IMAGE_LEN as i64],
                1,
                NUM_CLASSES * IMAGE_LEN * 4,
            ),
            ("bias", &[classes], 1, NUM_CLASSES * 4),
        ],
    );

    let m = mlp::train(&images, &labels, 0);
    assert_onnx_tensors(
        &ocr::onnx::export_mlp(&m),
        &[
            ("scale_255", &[1], 1, 4),
            ("w1", &[hidden, IMAGE_LEN as i64], 1, HIDDEN * IMAGE_LEN * 4),
            ("b1", &[hidden], 1, HIDDEN * 4),
            ("w2", &[classes, hidden], 1, NUM_CLASSES * HIDDEN * 4),
            ("b2", &[classes], 1, NUM_CLASSES * 4),
        ],
    );

    let k = knn::train(&images, &labels);
    assert_onnx_tensors(
        &ocr::onnx::export_knn(&k),
        &[
            (
                "train_images",
                &[n as i64, IMAGE_LEN as i64],
                1,
                n * IMAGE_LEN * 4,
            ),
            ("train_labels", &[n as i64], 7, n * 8),
            ("neg_one", &[1], 1, 4),
            ("K", &[1], 7, 8),
            ("depth", &[], 7, 8),
            ("onehot_values", &[2], 1, 8),
            ("rank_weights", &[1, 3, 1], 1, 12),
            ("axes0", &[1], 7, 8),
            ("axes1", &[1], 7, 8),
            ("out_shape", &[2], 7, 16),
        ],
    );
}

#[test]
fn onnx_export_rejects_desynchronized_models() {
    let (images, labels) = synthetic();

    let mut m = mlp::train(&images, &labels, 0);
    m.hyperparams.hidden_units = 32;
    assert!(std::panic::catch_unwind(|| ocr::onnx::export_mlp(&m)).is_err());

    let mut m = mlp::train(&images, &labels, 0);
    m.w2.pop();
    assert!(std::panic::catch_unwind(|| ocr::onnx::export_mlp(&m)).is_err());

    let mut p = perceptron::train(&images, &labels, 0);
    p.bias.pop();
    assert!(std::panic::catch_unwind(|| ocr::onnx::export_perceptron(&p)).is_err());

    let mut c = centroid::train(&images, &labels);
    c.means.pop();
    assert!(std::panic::catch_unwind(|| ocr::onnx::export_centroid(&c)).is_err());

    let mut k = knn::train(&images, &labels);
    k.labels.pop();
    assert!(std::panic::catch_unwind(|| ocr::onnx::export_knn(&k)).is_err());
}

#[test]
fn docs_match_compiled_mlp_width() {
    let expected = format!("784→{}", ocr::mlp::HIDDEN);
    for (name, text) in [
        ("README.md", include_str!("../README.md")),
        (
            "docs/architecture.md",
            include_str!("../docs/architecture.md"),
        ),
    ] {
        assert!(text.contains(&expected), "{name} must describe {expected}");
        assert!(
            !text.contains("784→32"),
            "{name} still describes the old 32-unit MLP"
        );
    }
}
