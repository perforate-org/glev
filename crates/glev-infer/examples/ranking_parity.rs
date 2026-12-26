//! Parity of the Rust ranking path against reference logits, and its speed.
//!
//! ```text
//! cargo run --release -p glev-infer --features tokenizer --example ranking_parity -- \
//!     TOKENIZER.json REFERENCE.jsonl PACK...
//! ```
//!
//! `REFERENCE.jsonl` lines carry `query`, `passage`, `ids` (the reference tokenizer's output) and
//! `logit` (FP32). Token ids must match exactly; for each pack the mean and the largest difference
//! of the sigmoids of the logits are reported. The exit status is non-zero when ids differ or when
//! the mean difference is over `MAX_MEAN` (default 0.02).

use glev_infer::assets::load_ranker;
use serde_json::Value;

fn sigmoid(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tokenizer, reference, packs @ ..] = &args[..] else {
        return Err("usage: ranking_parity TOKENIZER.json REFERENCE.jsonl PACK...".into());
    };
    let max_mean: f64 = std::env::var("MAX_MEAN")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.02);
    let read = |path: &String| std::fs::read(path).map_err(|error| format!("{path}: {error}"));
    let tokenizer = read(tokenizer)?;
    let references = String::from_utf8(read(reference)?)
        .map_err(|error| error.to_string())?
        .lines()
        .map(|line| serde_json::from_str(line).map_err(|error| error.to_string()))
        .collect::<Result<Vec<Value>, _>>()?;
    let mut passed = true;
    for path in packs {
        let ranker = load_ranker(&tokenizer, &read(path)?)?;
        let (mut sum, mut worst, mut tokens) = (0.0f64, 0.0f64, 0usize);
        let mut spent = std::time::Duration::ZERO;
        for line in &references {
            let text = |key: &str| line[key].as_str().ok_or(format!("a line without {key}"));
            let ids = ranker.tokenize(text("query")?, text("passage")?)?;
            if line["ids"] != Value::from(ids.clone()) {
                eprintln!("ids differ: {}", text("query")?);
                passed = false;
            }
            let started = std::time::Instant::now();
            let logit = ranker.model().score_ids(&ids)?;
            spent += started.elapsed();
            tokens += ids.len();
            let expected = line["logit"].as_f64().ok_or("a line without logit")?;
            let difference = (sigmoid(f64::from(logit)) - sigmoid(expected)).abs();
            sum += difference;
            worst = worst.max(difference);
        }
        let count = references.len().max(1);
        let mean = sum / count as f64;
        println!(
            "{path}: {count} pairs, {} tokens each, difference mean {mean:.4} worst {worst:.4}, {:.1} ms a pair",
            tokens / count,
            spent.as_secs_f64() * 1e3 / count as f64,
        );
        passed &= mean <= max_mean;
    }
    Ok(passed)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    }
}
