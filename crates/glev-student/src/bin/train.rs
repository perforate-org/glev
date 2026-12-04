//! Trains a routing student.
//!
//! ```text
//! glev-student-train --corpus target/teacher/train-input.jsonl \
//!     [--teacher target/teacher/train-27b.jsonl --alpha 1] --out target/student/student.bin \
//!     [--dim 16] [--buckets 8192] [--epochs 12] [--lr 0.05] [--base-lr 0.01] [--l2 1e-6] [--seed 7] \
//!     [--model-version 1]
//! ```
//!
//! The corpus is `experiments/teacher/build_corpus.py`'s output; the teacher file is
//! `label.py`'s output over the same corpus (joined by row index, checked by question). Rows that
//! are out of scope, or whose expected operation is the abstain option, are skipped.

use std::collections::BTreeMap;
use std::path::PathBuf;

use glev_general_router::{RoutingContext, frozen_router};
use glev_student::{Config, Example, train};
use serde::Deserialize;

#[derive(Deserialize)]
struct CorpusRow {
    question: String,
    context: RoutingContext,
    #[serde(default)]
    expected_op: Option<String>,
    #[serde(default)]
    oos: bool,
}

#[derive(Deserialize)]
struct TeacherRow {
    row: usize,
    question: String,
    probabilities: BTreeMap<String, f64>,
}

struct Args {
    corpus: PathBuf,
    teacher: Option<PathBuf>,
    out: PathBuf,
    alpha: f64,
    config: Config,
}

fn parse() -> Result<Args, String> {
    let mut corpus = None;
    let mut teacher = None;
    let mut out = None;
    let mut alpha = 1.0;
    let mut config = Config::default();
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let number = |text: String| text.parse::<f64>().map_err(|error| error.to_string());
        let whole = |text: String| text.parse::<u64>().map_err(|error| error.to_string());
        let small = |text: String| text.parse::<u32>().map_err(|error| error.to_string());
        match flag.as_str() {
            "--corpus" => corpus = Some(PathBuf::from(value()?)),
            "--teacher" => teacher = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--alpha" => alpha = number(value()?)?,
            "--dim" => config.dim = small(value()?)?,
            "--buckets" => config.buckets = small(value()?)?,
            "--epochs" => config.epochs = small(value()?)?,
            "--lr" => config.learning_rate = number(value()?)?,
            "--base-lr" => config.base_learning_rate = number(value()?)?,
            "--l2" => config.l2 = number(value()?)?,
            "--init" => config.init_scale = number(value()?)?,
            "--seed" => config.seed = whole(value()?)?,
            "--model-version" => config.model_version = small(value()?)?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if !(0.0..=1.0).contains(&alpha) {
        return Err("--alpha must be within 0..=1".to_owned());
    }
    Ok(Args {
        corpus: corpus.ok_or("--corpus is required")?,
        teacher,
        out: out.ok_or("--out is required")?,
        alpha,
        config,
    })
}

fn read_lines<T: for<'de> Deserialize<'de>>(path: &PathBuf) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path:?}: {error}"))?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str(line).map_err(|error| format!("{path:?}:{}: {error}", index + 1))
        })
        .collect()
}

fn main() -> Result<(), String> {
    let args = parse()?;
    let corpus: Vec<CorpusRow> = read_lines(&args.corpus)?;
    let teacher = match &args.teacher {
        Some(path) => read_lines::<TeacherRow>(path)?
            .into_iter()
            .map(|row| (row.row, row))
            .collect::<BTreeMap<_, _>>(),
        None => BTreeMap::new(),
    };
    let base = frozen_router()
        .map_err(|error| error.to_string())?
        .weights()
        .to_vec();

    let mut examples = Vec::new();
    let (mut skipped, mut taught) = (0usize, 0usize);
    for (index, row) in corpus.iter().enumerate() {
        let ids = row
            .context
            .operations
            .iter()
            .map(|card| card.id.as_str())
            .collect::<Vec<_>>();
        let Some(expected) = row
            .expected_op
            .as_deref()
            .filter(|op| !row.oos && ids.contains(op))
        else {
            skipped += 1;
            continue;
        };
        let hard = ids
            .iter()
            .map(|id| if *id == expected { 1.0 } else { 0.0 })
            .collect::<Vec<f64>>();
        let target = match teacher.get(&index) {
            Some(label) => {
                if label.question != row.question {
                    return Err(format!(
                        "teacher row {index} is {:?}, corpus row is {:?}: label the same corpus",
                        label.question, row.question
                    ));
                }
                let soft = ids
                    .iter()
                    .map(|id| {
                        label
                            .probabilities
                            .get(*id)
                            .copied()
                            .unwrap_or(0.0)
                            .max(0.0)
                    })
                    .collect::<Vec<f64>>();
                let total: f64 = soft.iter().sum();
                if total > 1e-9 {
                    taught += 1;
                    hard.iter()
                        .zip(&soft)
                        .map(|(h, s)| args.alpha * h + (1.0 - args.alpha) * s / total)
                        .collect()
                } else {
                    hard
                }
            }
            None => hard,
        };
        match Example::new(
            &row.question,
            &row.context,
            target,
            args.config.buckets.max(1),
        ) {
            Some(example) => examples.push(example),
            None => skipped += 1,
        }
    }
    if args.teacher.is_some() && taught == 0 {
        return Err("no teacher row matched the corpus".to_owned());
    }

    let student = train(&examples, &base, &args.config);
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    std::fs::write(&args.out, student.to_bytes()).map_err(|error| error.to_string())?;
    eprintln!(
        "trained on {} rows ({taught} with teacher, alpha {}), skipped {skipped}; wrote {:?}",
        examples.len(),
        args.alpha,
        args.out
    );
    Ok(())
}
