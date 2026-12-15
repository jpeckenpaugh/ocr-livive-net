//! Train classifiers on `data/train-{N}.u8` and report accuracy on
//! `data/test-1000.u8`.
//!
//! Run: `cargo run --release --example eval -- --config config/default.toml`
//!
//! Flags:
//! - `--train-size N`        training subset size (default 10000; also 10, 100, 1000, 60000)
//! - `--sample-count N`      held-out parity sample size (default 200; first N of test-1000)
//! - `--emit-dir DIR`        write parity artifacts (sample, labels, rust.csv, meta.json, onnx/)
//! - `--write-baseline PATH` evaluate every baseline size and write data/baseline.json

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ocr::image::{split_images, Image, IMAGE_LEN};
use ocr::mlp::HIDDEN;
use ocr::{centroid, knn, mlp, perceptron};

const TEST_PREFIX: &str = "test-1000";
const DEFAULT_TRAIN_SIZE: usize = 10_000;
const DEFAULT_SAMPLE_COUNT: usize = 200;
/// Sizes plotted by the browser learning-curve chart (`web/app.js`).
const BASELINE_SIZES: [usize; 5] = [10, 100, 1000, 10_000, 60_000];
const CLASSIFIERS: [&str; 4] = ["centroid", "knn", "perceptron", "mlp"];

struct Config {
    data_dir: PathBuf,
    seed: u64,
    classifiers: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("data"),
            seed: 0,
            classifiers: CLASSIFIERS.iter().map(|s| s.to_string()).collect(),
        }
    }
}

struct Args {
    config: PathBuf,
    train_size: usize,
    sample_count: usize,
    emit_dir: Option<PathBuf>,
    write_baseline: Option<PathBuf>,
}

fn load_config(path: &Path) -> Result<Config, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config {}: {e}", path.display()))?;
    let mut cfg = Config::default();
    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            return Err(format!(
                "{}: expected `key = value`, found: {raw_line}",
                path.display()
            ));
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "data_dir" => {
                cfg.data_dir = PathBuf::from(val.trim_matches('"'));
            }
            "seed" => {
                cfg.seed = val
                    .parse()
                    .map_err(|_| format!("{}: invalid seed: {val}", path.display()))?;
            }
            "classifiers" => {
                let inner = val.trim_start_matches('[').trim_end_matches(']');
                let list: Vec<String> = inner
                    .split(',')
                    .map(|s| s.trim().trim_matches('"').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if list.is_empty() {
                    return Err(format!("{}: classifiers list is empty", path.display()));
                }
                cfg.classifiers = list;
            }
            _ => {}
        }
    }
    Ok(cfg)
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        config: PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/config/default.toml")),
        train_size: DEFAULT_TRAIN_SIZE,
        sample_count: DEFAULT_SAMPLE_COUNT,
        emit_dir: None,
        write_baseline: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--config" => args.config = PathBuf::from(take_value(&mut it, &flag)?),
            "--train-size" => {
                let raw = take_value(&mut it, &flag)?;
                args.train_size = raw
                    .parse()
                    .map_err(|_| format!("--train-size expects a positive integer, got: {raw}"))?;
            }
            "--sample-count" => {
                let raw = take_value(&mut it, &flag)?;
                args.sample_count = raw.parse().map_err(|_| {
                    format!("--sample-count expects a positive integer, got: {raw}")
                })?;
            }
            "--emit-dir" => args.emit_dir = Some(PathBuf::from(take_value(&mut it, &flag)?)),
            "--write-baseline" => {
                args.write_baseline = Some(PathBuf::from(take_value(&mut it, &flag)?))
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if args.train_size == 0 {
        return Err("--train-size must be greater than zero".into());
    }
    if args.sample_count == 0 {
        return Err("--sample-count must be greater than zero".into());
    }
    if args.write_baseline.is_some() && args.emit_dir.is_some() {
        return Err("--write-baseline and --emit-dir cannot be combined".into());
    }
    Ok(args)
}

fn data_path(data_dir: &Path, name: &str) -> PathBuf {
    if data_dir.is_absolute() {
        data_dir.join(name)
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(data_dir)
            .join(name)
    }
}

fn read(data_dir: &Path, name: &str) -> Vec<u8> {
    let path = data_path(data_dir, name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e} (run data/build.py)", path.display()))
}

fn load_split(data_dir: &Path, prefix: &str) -> (Vec<Image>, Vec<u8>) {
    let images = split_images(&read(data_dir, &format!("{prefix}.u8")));
    let labels = read(data_dir, &format!("{prefix}-labels.u8"));
    assert_eq!(
        images.len(),
        labels.len(),
        "{prefix}: image/label count mismatch"
    );
    assert!(!images.is_empty(), "{prefix}: empty dataset");
    (images, labels)
}

enum Trained {
    Centroid(centroid::CentroidModel),
    Knn(knn::KnnModel),
    Perceptron(perceptron::PerceptronModel),
    Mlp(mlp::MlpModel),
}

impl Trained {
    fn num_classes(&self) -> usize {
        match self {
            Trained::Centroid(m) => m.num_classes,
            Trained::Knn(m) => m.num_classes,
            Trained::Perceptron(m) => m.num_classes,
            Trained::Mlp(m) => m.num_classes,
        }
    }

    fn to_onnx(&self) -> Vec<u8> {
        match self {
            Trained::Centroid(m) => ocr::onnx::export_centroid(m),
            Trained::Knn(m) => ocr::onnx::export_knn(m),
            Trained::Perceptron(m) => ocr::onnx::export_perceptron(m),
            Trained::Mlp(m) => ocr::onnx::export_mlp(m),
        }
    }

    /// Returns the predicted class and the method's per-sample values:
    /// distances (centroid), neighbour labels (knn), or probabilities
    /// (perceptron, mlp).
    fn evaluate(&self, image: &Image) -> (u8, String) {
        match self {
            Trained::Centroid(m) => {
                let ev = centroid::predict(m, image);
                let vals = ev
                    .distances
                    .iter()
                    .map(|d| format!("{d:.9e}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                (ev.prediction, vals)
            }
            Trained::Knn(m) => {
                let ev = knn::predict(m, image);
                let vals = ev
                    .neighbors
                    .iter()
                    .map(|n| n.label.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                (ev.prediction, vals)
            }
            Trained::Perceptron(m) => {
                let ev = perceptron::predict(m, image);
                let vals = ev
                    .probs
                    .iter()
                    .map(|p| format!("{p:.9e}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                (ev.prediction, vals)
            }
            Trained::Mlp(m) => {
                let ev = mlp::predict(m, image);
                let vals = ev
                    .probs
                    .iter()
                    .map(|p| format!("{p:.9e}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                (ev.prediction, vals)
            }
        }
    }
}

fn train_model(name: &str, train: &[Image], labels: &[u8], seed: u64) -> Trained {
    match name {
        "centroid" => Trained::Centroid(centroid::train(train, labels)),
        "knn" => Trained::Knn(knn::train(train, labels)),
        "perceptron" => Trained::Perceptron(perceptron::train(train, labels, seed)),
        "mlp" => Trained::Mlp(mlp::train(train, labels, seed)),
        other => unreachable!("validated classifier: {other}"),
    }
}

fn accuracy(model: &Trained, images: &[Image], labels: &[u8]) -> f64 {
    let correct = (0..images.len())
        .filter(|&i| model.evaluate(&images[i]).0 == labels[i])
        .count();
    100.0 * correct as f64 / images.len() as f64
}

fn write_artifacts(
    dir: &Path,
    models: &[(String, Trained)],
    sample: &[Image],
    labels: &[u8],
    train_size: usize,
    seed: u64,
) -> Result<(), String> {
    let onnx_dir = dir.join("onnx");
    std::fs::create_dir_all(&onnx_dir)
        .map_err(|e| format!("cannot create {}: {e}", onnx_dir.display()))?;

    let mut sample_bytes = Vec::with_capacity(sample.len() * IMAGE_LEN);
    for image in sample {
        sample_bytes.extend_from_slice(image.pixels());
    }
    std::fs::write(dir.join("sample.u8"), sample_bytes)
        .map_err(|e| format!("cannot write sample.u8: {e}"))?;
    std::fs::write(dir.join("sample-labels.u8"), labels)
        .map_err(|e| format!("cannot write sample-labels.u8: {e}"))?;

    let mut csv = String::from("method,i,label,pred,vals\n");
    for (method, model) in models {
        for (i, image) in sample.iter().enumerate() {
            let (pred, vals) = model.evaluate(image);
            writeln!(csv, "{method},{i},{},{pred},{vals}", labels[i]).unwrap();
        }
    }
    std::fs::write(dir.join("rust.csv"), csv).map_err(|e| format!("cannot write rust.csv: {e}"))?;

    let mut meta = String::from("{\n");
    writeln!(meta, "  \"hidden_units\": {HIDDEN},").unwrap();
    writeln!(meta, "  \"image_len\": {IMAGE_LEN},").unwrap();
    writeln!(meta, "  \"train_size\": {train_size},").unwrap();
    writeln!(meta, "  \"sample_count\": {},", sample.len()).unwrap();
    writeln!(meta, "  \"seed\": {seed},").unwrap();
    writeln!(meta, "  \"methods\": {{").unwrap();
    for (i, (method, model)) in models.iter().enumerate() {
        let comma = if i + 1 < models.len() { "," } else { "" };
        writeln!(
            meta,
            "    \"{method}\": {{ \"num_classes\": {}, \"samples\": {} }}{comma}",
            model.num_classes(),
            sample.len()
        )
        .unwrap();
    }
    writeln!(meta, "  }}").unwrap();
    writeln!(meta, "}}").unwrap();
    std::fs::write(dir.join("meta.json"), meta)
        .map_err(|e| format!("cannot write meta.json: {e}"))?;

    for (method, model) in models {
        let path = onnx_dir.join(format!("{method}.onnx"));
        std::fs::write(&path, model.to_onnx())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    Ok(())
}

fn run_eval(cfg: &Config, args: &Args) -> Result<(), String> {
    let (train, train_labels) = load_split(&cfg.data_dir, &format!("train-{}", args.train_size));
    let (test, test_labels) = load_split(&cfg.data_dir, TEST_PREFIX);
    if args.sample_count > test.len() {
        return Err(format!(
            "--sample-count {} exceeds the {} held-out images in {TEST_PREFIX}.u8",
            args.sample_count,
            test.len()
        ));
    }
    println!(
        "train {} / test {} (seed={})",
        train.len(),
        test.len(),
        cfg.seed
    );
    if args.emit_dir.is_some() {
        println!(
            "parity sample: first {} held-out images of {TEST_PREFIX}.u8 (indices 0..{})",
            args.sample_count, args.sample_count
        );
        println!("MLP width: HIDDEN={HIDDEN} (compile-time constant; not configurable)");
    }

    let mut models: Vec<(String, Trained)> = Vec::new();
    for name in &cfg.classifiers {
        let start = Instant::now();
        let model = train_model(name, &train, &train_labels, cfg.seed);
        let pct = accuracy(&model, &test, &test_labels);
        println!(
            "{name:<11} {pct:>6.2}%  ({:.1}s)",
            start.elapsed().as_secs_f64()
        );
        models.push((name.clone(), model));
    }

    if let Some(dir) = &args.emit_dir {
        let count = args.sample_count;
        write_artifacts(
            dir,
            &models,
            &test[..count],
            &test_labels[..count],
            args.train_size,
            cfg.seed,
        )?;
        println!("wrote ONNX parity artifacts to {}", dir.display());
    }
    Ok(())
}

fn run_baseline(cfg: &Config, out_path: &Path) -> Result<(), String> {
    let (test, test_labels) = load_split(&cfg.data_dir, TEST_PREFIX);
    let mut json = String::from("{\n");
    for (size_idx, &size) in BASELINE_SIZES.iter().enumerate() {
        let (train, train_labels) = load_split(&cfg.data_dir, &format!("train-{size}"));
        println!(
            "== train {} / test {} (seed={})",
            train.len(),
            test.len(),
            cfg.seed
        );
        json.push_str(&format!("  \"{size}\": {{\n"));
        for (class_idx, name) in cfg.classifiers.iter().enumerate() {
            let start = Instant::now();
            let model = train_model(name, &train, &train_labels, cfg.seed);
            let pct = accuracy(&model, &test, &test_labels);
            println!(
                "{name:<11} {pct:>6.2}%  ({:.1}s)",
                start.elapsed().as_secs_f64()
            );
            let comma = if class_idx + 1 < cfg.classifiers.len() {
                ","
            } else {
                ""
            };
            json.push_str(&format!("    \"{name}\": {pct:.1}{comma}\n"));
        }
        let comma = if size_idx + 1 < BASELINE_SIZES.len() {
            ","
        } else {
            ""
        };
        json.push_str(&format!("  }}{comma}\n"));
    }
    json.push_str("}\n");

    let path = if out_path.is_absolute() {
        out_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(out_path)
    };
    std::fs::write(&path, json).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    println!("wrote baseline to {}", path.display());
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("eval: {err}");
            return ExitCode::from(2);
        }
    };
    let cfg = match load_config(&args.config) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("eval: {err}");
            return ExitCode::from(2);
        }
    };
    for name in &cfg.classifiers {
        if !CLASSIFIERS.contains(&name.as_str()) {
            eprintln!(
                "eval: unknown classifier in {}: {name}",
                args.config.display()
            );
            return ExitCode::from(2);
        }
    }

    let result = match &args.write_baseline {
        Some(out) => run_baseline(&cfg, out),
        None => run_eval(&cfg, &args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("eval: {err}");
            ExitCode::FAILURE
        }
    }
}
