//! Train classifiers on data/train-* and report accuracy on data/test-*.
//! Run: `cargo run --release --example eval -- --config config/default.toml`

use std::path::{Path, PathBuf};
use std::time::Instant;

use ocr::image::{split_images, IMAGE_LEN};
use ocr::{centroid, knn, mlp, perceptron};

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
            classifiers: vec![
                "centroid".into(),
                "knn".into(),
                "perceptron".into(),
                "mlp".into(),
            ],
        }
    }
}

fn load_config(path: &Path) -> Config {
    let mut cfg = Config::default();
    let Ok(contents) = std::fs::read_to_string(path) else {
        return cfg;
    };
    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "data_dir" => {
                cfg.data_dir = PathBuf::from(val.trim_matches('"'));
            }
            "seed" => {
                if let Ok(s) = val.parse() {
                    cfg.seed = s;
                }
            }
            "classifiers" => {
                let inner = val.trim_start_matches('[').trim_end_matches(']');
                let list: Vec<String> = inner
                    .split(',')
                    .map(|s| s.trim().trim_matches('"').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !list.is_empty() {
                    cfg.classifiers = list;
                }
            }
            _ => {}
        }
    }
    cfg
}

fn parse_config_arg() -> PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--config" {
            if let Some(p) = args.next() {
                return PathBuf::from(p);
            }
        }
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/config/default.toml"))
}

fn read(data_dir: &Path, name: &str) -> Vec<u8> {
    let path = if data_dir.is_absolute() {
        data_dir.join(name)
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(data_dir)
            .join(name)
    };
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e} (run data/build.py)", path.display()))
}

fn report(name: &str, start: Instant, labels: &[u8], predict: impl Fn(usize) -> u8) {
    let correct = (0..labels.len())
        .filter(|&i| predict(i) == labels[i])
        .count();
    println!(
        "{name:<11} {:>6.2}%  ({:.1}s)",
        100.0 * correct as f64 / labels.len() as f64,
        start.elapsed().as_secs_f64()
    );
}

fn main() {
    let cfg = load_config(&parse_config_arg());
    let train = split_images(&read(&cfg.data_dir, "train-images.u8"));
    let train_labels = read(&cfg.data_dir, "train-labels.u8");
    let test = split_images(&read(&cfg.data_dir, "test-images.u8"));
    let test_labels = read(&cfg.data_dir, "test-labels.u8");
    assert_eq!(train[0].pixels().len(), IMAGE_LEN);
    println!(
        "train {} / test {} (seed={})",
        train.len(),
        test.len(),
        cfg.seed
    );

    for name in &cfg.classifiers {
        match name.as_str() {
            "centroid" => {
                let t = Instant::now();
                let m = centroid::train(&train, &train_labels);
                report("centroid", t, &test_labels, |i| {
                    centroid::predict(&m, &test[i]).prediction
                });
            }
            "knn" => {
                let t = Instant::now();
                let m = knn::train(&train, &train_labels);
                report("knn", t, &test_labels, |i| {
                    knn::predict(&m, &test[i]).prediction
                });
            }
            "perceptron" => {
                let t = Instant::now();
                let m = perceptron::train(&train, &train_labels, cfg.seed);
                report("perceptron", t, &test_labels, |i| {
                    perceptron::predict(&m, &test[i]).prediction
                });
            }
            "mlp" => {
                let t = Instant::now();
                let m = mlp::train(&train, &train_labels, cfg.seed);
                report("mlp", t, &test_labels, |i| {
                    mlp::predict(&m, &test[i]).prediction
                });
            }
            other => eprintln!("unknown classifier in config: {other}"),
        }
    }
}
