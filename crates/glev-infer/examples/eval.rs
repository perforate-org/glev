//! End-to-end Rust evaluation of the INT8 pack against tokenized eval rows.
//!
//! Usage: cargo run --release -p glev-infer --example eval -- <pack> <tokenized.jsonl>
//! Env: EVAL_SETS=dev,hand,blind (default all), EVAL_LIMIT=N to cap rows.

use std::collections::BTreeMap;

use glev_infer::model::Model;
use glev_infer::pack::Pack;

const TEMPERATURE: f32 = 2.5;
const NONE_THRESHOLD: f32 = 0.23;
const NONE: &str = "none-of-these";

#[derive(serde::Deserialize)]
struct Row {
    set: String,
    ids: Vec<u32>,
    markers: Vec<u32>,
    gold: String,
    options: Vec<String>,
}

fn policy(probs: &[f32], options: &[String]) -> (bool, usize) {
    let logs: Vec<f32> = probs
        .iter()
        .map(|p| p.max(1e-9).ln() / TEMPERATURE)
        .collect();
    let peak = logs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = logs.iter().map(|value| (value - peak).exp()).collect();
    let total: f32 = weights.iter().sum();
    let tempered: Vec<f32> = weights.iter().map(|value| value / total).collect();
    let none_index = options
        .iter()
        .position(|name| name == NONE)
        .expect("none option");
    if tempered[none_index] >= NONE_THRESHOLD {
        return (true, none_index);
    }
    let mut best = 0;
    for (index, value) in tempered.iter().enumerate() {
        if index != none_index && *value > tempered[best] {
            best = index;
        }
    }
    (false, best)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pack_path = args.get(1).expect("pack path");
    let rows_path = args.get(2).expect("rows path");
    let sets: Vec<String> = std::env::var("EVAL_SETS")
        .unwrap_or_else(|_| "dev,hand,blind".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let limit: usize = std::env::var("EVAL_LIMIT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(usize::MAX);

    eprintln!("reading pack {pack_path}");
    let bytes = std::fs::read(pack_path).expect("read pack");
    let pack = Pack::parse(&bytes).expect("parse pack");
    eprintln!("building model");
    let model = Model::from_pack(&pack).expect("build model");
    drop(pack);
    let rows: Vec<Row> = std::fs::read_to_string(rows_path)
        .expect("read rows")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("row json"))
        .collect();

    type Budget = (u32, u32, u32, u32, u32, BTreeMap<String, (u32, u32)>);
    let mut per_set: BTreeMap<String, Budget> = BTreeMap::new();
    let mut processed = 0usize;
    for row in rows.iter() {
        if !sets.contains(&row.set) {
            continue;
        }
        if processed >= limit {
            break;
        }
        processed += 1;
        let markers: Vec<usize> = row.markers.iter().map(|m| *m as usize).collect();
        let probs = model.forward(&row.ids, &markers);
        let (abstain, pick) = policy(&probs, &row.options);
        let entry = per_set.entry(row.set.clone()).or_default();
        let is_oos = row.gold == NONE;
        if is_oos {
            entry.3 += 1;
            if abstain {
                entry.2 += 1;
            }
            continue;
        }
        entry.4 += 1;
        let op = entry.5.entry(row.gold.clone()).or_default();
        op.1 += 1;
        if !abstain {
            entry.1 += 1;
            if row.options[pick] == row.gold {
                entry.0 += 1;
                op.0 += 1;
            }
        }
    }
    for (name, (correct, routed, refused, oos, positive, per_op)) in &per_set {
        let total = *positive + *oos;
        let accuracy = (*correct + *refused) as f32 / total as f32;
        let coverage = *routed as f32 / *positive as f32;
        let precision = if *routed == 0 {
            0.0
        } else {
            *correct as f32 / *routed as f32
        };
        let oos_refusal = if *oos == 0 {
            0.0
        } else {
            *refused as f32 / *oos as f32
        };
        println!(
            "{name}: accuracy {:.3} coverage {:.3} precision {:.3} oos {:.3} ({}/{})",
            accuracy, coverage, precision, oos_refusal, refused, oos
        );
        for (op, (ok, total)) in per_op {
            println!("  {op}: {ok}/{total}");
        }
    }
}
