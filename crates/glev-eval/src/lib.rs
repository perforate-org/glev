//! Routing evaluation over any [`Decider`] that reads a [`RoutingState`].
//!
//! Every candidate model (the frozen feature router today, a distilled student later) is scored
//! by the same code on the same fixture, so a comparison measures the model and nothing else.
//! The abstain policy is the one the Gleaph routing canister applies: a judgement abstains when
//! the model's own rule says so ([`glev_decide::Judgement::abstain`]) or when its top probability
//! does not clear the suite's calibrated threshold.
//!
//! Per slice (suite and split, then per language) the report gives accuracy (top-1, top-5, MRR),
//! abstention (coverage, selective accuracy, out-of-scope abstain rate), calibration of the top
//! probability (ECE over 10 equal-width bins, multiclass Brier score) and the area under the
//! risk-coverage curve (AURC; lower is better).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use glev_decide::{Answer, Decider, Distribution, QuestionId, Threshold};
use glev_general_router::{ROUTE_QUESTION_ID, RoutingContext, RoutingState, route_request};
use serde::{Deserialize, Serialize};

const ECE_BINS: usize = 10;

/// Suites that measure routing; `slot_demo` supplies the gold operation and measures slots only.
const ROUTING_SUITES: &[&str] = &["synthetic", "gate", "holdout", "movie", "knowledge", "wild"];

/// One labelled routing question from the fixture.
#[derive(Clone, Debug, Deserialize)]
pub struct Case {
    question: String,
    context: RoutingContext,
    #[serde(default)]
    expected_op: Option<String>,
    suite: String,
    #[serde(default)]
    split: String,
    #[serde(default)]
    lang: String,
    #[serde(default)]
    oos: bool,
}

impl Case {
    fn in_domain_target(&self) -> Option<&str> {
        if self.oos {
            return None;
        }
        self.expected_op
            .as_deref()
            .filter(|op| *op != self.context.abstain_option)
    }
}

/// Reads the JSON-lines fixture.
pub fn load_cases(path: &Path) -> Result<Vec<Case>, String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path:?}: {error}"))?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str(line).map_err(|error| format!("line {}: {error}", index + 1))
        })
        .collect()
}

/// The calibrated abstain threshold of each suite (`expected.json` → `metrics.thresholds`;
/// `holdout` uses the `gate` threshold it was calibrated with).
#[derive(Clone, Debug, Deserialize)]
pub struct Thresholds(BTreeMap<String, f64>);

impl Thresholds {
    /// Reads `metrics.thresholds` from the fixture's `expected.json`.
    pub fn from_expected(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|error| format!("{path:?}: {error}"))?;
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|error| error.to_string())?;
        serde_json::from_value(value["metrics"]["thresholds"].clone())
            .map_err(|error| format!("metrics.thresholds: {error}"))
    }

    fn for_suite(&self, suite: &str) -> Result<Threshold, String> {
        let name = if suite == "holdout" { "gate" } else { suite };
        let value = self
            .0
            .get(name)
            .copied()
            .ok_or_else(|| format!("no threshold for suite {suite}"))?;
        Threshold::new(value).map_err(|error| error.to_string())
    }
}

/// The split each suite's threshold is tuned on (`wild` reuses `knowledge`, `holdout` reuses
/// `gate`), as in `experiments/general_routing/export_artifact.py`.
const CALIBRATION_SPLITS: &[(&str, &str)] = &[
    ("synthetic", "dev"),
    ("gate", "real_dev"),
    ("movie", "dev"),
    ("knowledge", "dev"),
];

impl Thresholds {
    /// Tunes each suite's threshold for `decider` on that suite's dev split with the frozen
    /// router's recipe: the highest top probability among the candidates that maximises
    /// `(in-domain coverage + out-of-scope abstention) / 2`, where a question is covered when its
    /// top probability exceeds the threshold. The rule is not consulted, only the model.
    pub fn calibrate<D>(decider: &D, cases: &[Case]) -> Result<Self, String>
    where
        D: Decider<State = RoutingState>,
    {
        let mut thresholds = BTreeMap::new();
        for (suite, split) in CALIBRATION_SPLITS {
            let mut in_domain = Vec::new();
            let mut oos = Vec::new();
            for case in cases
                .iter()
                .filter(|case| case.suite == *suite && case.split == *split)
            {
                let top = top_probability(decider, case)?;
                if case.in_domain_target().is_some() {
                    in_domain.push(top);
                } else {
                    oos.push(top);
                }
            }
            let mut candidates = in_domain.iter().chain(&oos).copied().collect::<Vec<_>>();
            candidates.sort_by(f64::total_cmp);
            candidates.dedup();
            let rate = |count: usize, total: usize| count as f64 / total.max(1) as f64;
            let mut best: Option<(f64, f64)> = None;
            for threshold in candidates {
                let covered = rate(
                    in_domain.iter().filter(|top| **top > threshold).count(),
                    in_domain.len(),
                );
                let abstained = rate(
                    oos.iter().filter(|top| **top <= threshold).count(),
                    oos.len(),
                );
                let balanced = (covered + abstained) / 2.0;
                if best.is_none_or(|(_, score)| balanced > score) {
                    best = Some((threshold, balanced));
                }
            }
            thresholds.insert(
                (*suite).to_owned(),
                best.map_or(0.0, |(threshold, _)| threshold),
            );
        }
        if let Some(knowledge) = thresholds.get("knowledge").copied() {
            thresholds.insert("wild".to_owned(), knowledge);
        }
        Ok(Self(thresholds))
    }

    /// One threshold for every suite: what a graph gets before it is calibrated.
    pub fn uniform(threshold: f64) -> Self {
        Self(
            ["synthetic", "gate", "movie", "knowledge", "wild"]
                .into_iter()
                .map(|suite| (suite.to_owned(), threshold))
                .collect(),
        )
    }

    /// The threshold of each suite, by suite name.
    pub fn by_suite(&self) -> &BTreeMap<String, f64> {
        &self.0
    }
}

fn top_probability<D>(decider: &D, case: &Case) -> Result<f64, String>
where
    D: Decider<State = RoutingState>,
{
    let request = route_request(case.question.clone(), case.context.clone())
        .map_err(|error| format!("{}: {error}", case.question))?;
    let response = decider
        .decide(&request)
        .map_err(|error| format!("{}: {error}", case.question))?;
    let id = QuestionId::new(ROUTE_QUESTION_ID).map_err(|error| error.to_string())?;
    match response.get(&id).map(|judgement| judgement.answer()) {
        Some(Answer::Choice(distribution)) => Ok(distribution.top().1.get()),
        _ => Err(format!("{}: no routing choice", case.question)),
    }
}

/// One evaluated question.
struct Outcome {
    lang: String,
    target: Option<String>,
    rank: Option<usize>,
    top_probability: f64,
    squared_error: f64,
    abstained: bool,
}

fn outcome<D>(decider: &D, case: &Case, threshold: Threshold) -> Result<Outcome, String>
where
    D: Decider<State = RoutingState>,
{
    let request = route_request(case.question.clone(), case.context.clone())
        .map_err(|error| format!("{}: {error}", case.question))?;
    let response = decider
        .decide(&request)
        .map_err(|error| format!("{}: {error}", case.question))?;
    let id = QuestionId::new(ROUTE_QUESTION_ID).map_err(|error| error.to_string())?;
    let judgement = response
        .get(&id)
        .ok_or_else(|| format!("{}: no routing judgement", case.question))?;
    let Answer::Choice(distribution) = judgement.answer() else {
        return Err(format!("{}: routing answer is not a choice", case.question));
    };
    let target = case.in_domain_target().map(str::to_owned);
    let abstained =
        judgement.abstain().is_some() || distribution.confident_top(threshold).is_none();
    Ok(Outcome {
        lang: case.lang.clone(),
        rank: target
            .as_deref()
            .and_then(|target| rank_of(distribution, target)),
        top_probability: distribution.top().1.get(),
        squared_error: target
            .as_deref()
            .map(|target| squared_error(distribution, target))
            .unwrap_or(0.0),
        target,
        abstained,
    })
}

fn rank_of(distribution: &Distribution, target: &str) -> Option<usize> {
    distribution
        .ranked()
        .iter()
        .position(|(key, _)| key.as_str() == target)
        .map(|index| index + 1)
}

fn squared_error(distribution: &Distribution, target: &str) -> f64 {
    distribution
        .iter()
        .map(|(key, probability)| {
            let truth = if key.as_str() == target { 1.0 } else { 0.0 };
            (probability.get() - truth).powi(2)
        })
        .sum()
}

/// Metrics of one slice. Rates are fractions in `[0, 1]`; a rate over zero rows is 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceMetrics {
    pub in_domain: usize,
    pub oos: usize,
    pub top1: f64,
    pub top5: f64,
    pub mrr: f64,
    pub coverage: f64,
    pub selective_accuracy: f64,
    pub oos_abstain: f64,
    pub ece: f64,
    pub brier: f64,
    pub aurc: f64,
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn slice_metrics(outcomes: &[&Outcome]) -> SliceMetrics {
    let in_domain = outcomes
        .iter()
        .filter(|outcome| outcome.target.is_some())
        .copied()
        .collect::<Vec<_>>();
    let oos = outcomes.len() - in_domain.len();
    let hit = |outcome: &Outcome| outcome.rank == Some(1);
    let answered = in_domain
        .iter()
        .filter(|outcome| !outcome.abstained)
        .collect::<Vec<_>>();
    let oos_abstained = outcomes
        .iter()
        .filter(|outcome| outcome.target.is_none() && outcome.abstained)
        .count();
    SliceMetrics {
        in_domain: in_domain.len(),
        oos,
        top1: ratio(
            in_domain.iter().filter(|outcome| hit(outcome)).count(),
            in_domain.len(),
        ),
        top5: ratio(
            in_domain
                .iter()
                .filter(|outcome| outcome.rank.is_some_and(|rank| rank <= 5))
                .count(),
            in_domain.len(),
        ),
        mrr: if in_domain.is_empty() {
            0.0
        } else {
            in_domain
                .iter()
                .map(|outcome| outcome.rank.map_or(0.0, |rank| 1.0 / rank as f64))
                .sum::<f64>()
                / in_domain.len() as f64
        },
        coverage: ratio(answered.len(), in_domain.len()),
        selective_accuracy: ratio(
            answered.iter().filter(|outcome| hit(outcome)).count(),
            answered.len(),
        ),
        oos_abstain: ratio(oos_abstained, oos),
        ece: expected_calibration_error(&in_domain),
        brier: if in_domain.is_empty() {
            0.0
        } else {
            in_domain
                .iter()
                .map(|outcome| outcome.squared_error)
                .sum::<f64>()
                / in_domain.len() as f64
        },
        aurc: area_under_risk_coverage(&in_domain),
    }
}

/// Calibration of the top probability: the gap between confidence and accuracy, averaged over
/// equal-width confidence bins weighted by their size.
fn expected_calibration_error(outcomes: &[&Outcome]) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let mut bins = vec![(0usize, 0.0f64, 0usize); ECE_BINS];
    for outcome in outcomes {
        let bin = ((outcome.top_probability * ECE_BINS as f64) as usize).min(ECE_BINS - 1);
        if let Some((count, confidence, hits)) = bins.get_mut(bin) {
            *count += 1;
            *confidence += outcome.top_probability;
            *hits += usize::from(outcome.rank == Some(1));
        }
    }
    bins.iter()
        .filter(|(count, _, _)| *count > 0)
        .map(|(count, confidence, hits)| {
            let accuracy = *hits as f64 / *count as f64;
            let mean_confidence = confidence / *count as f64;
            (*count as f64 / outcomes.len() as f64) * (accuracy - mean_confidence).abs()
        })
        .sum()
}

/// Mean risk (error rate) over every coverage level when answering the most confident first.
/// Ties keep fixture order, so the value is deterministic.
fn area_under_risk_coverage(outcomes: &[&Outcome]) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let mut ordered = outcomes.to_vec();
    ordered.sort_by(|left, right| {
        right
            .top_probability
            .partial_cmp(&left.top_probability)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut errors = 0usize;
    let mut total = 0.0;
    for (index, outcome) in ordered.iter().enumerate() {
        errors += usize::from(outcome.rank != Some(1));
        total += errors as f64 / (index + 1) as f64;
    }
    total / ordered.len() as f64
}

/// One scored question with everything an offline analysis needs: the model's whole ranked
/// distribution and whether its own rule abstained, independent of any threshold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub suite: String,
    pub split: String,
    pub lang: String,
    pub question: String,
    /// The expected operation; `None` for an out-of-scope question.
    pub target: Option<String>,
    /// The model's rule abstained, whatever the threshold.
    pub rule_abstain: bool,
    /// Operation ids and probabilities, most probable first.
    pub ranked: Vec<(String, f64)>,
}

/// Scores `decider` on every routing case except the training split, one [`Row`] per case in
/// fixture order.
pub fn rows<D>(decider: &D, cases: &[Case]) -> Result<Vec<Row>, String>
where
    D: Decider<State = RoutingState>,
{
    let id = QuestionId::new(ROUTE_QUESTION_ID).map_err(|error| error.to_string())?;
    let mut out = Vec::new();
    for case in cases {
        if !ROUTING_SUITES.contains(&case.suite.as_str()) || case.split == "train" {
            continue;
        }
        let request = route_request(case.question.clone(), case.context.clone())
            .map_err(|error| format!("{}: {error}", case.question))?;
        let response = decider
            .decide(&request)
            .map_err(|error| format!("{}: {error}", case.question))?;
        let judgement = response
            .get(&id)
            .ok_or_else(|| format!("{}: no routing judgement", case.question))?;
        let Answer::Choice(distribution) = judgement.answer() else {
            return Err(format!("{}: routing answer is not a choice", case.question));
        };
        out.push(Row {
            suite: case.suite.clone(),
            split: case.split.clone(),
            lang: case.lang.clone(),
            question: case.question.clone(),
            target: case.in_domain_target().map(str::to_owned),
            rule_abstain: judgement.abstain().is_some(),
            ranked: distribution
                .ranked()
                .iter()
                .map(|(key, probability)| (key.as_str().to_owned(), probability.get()))
                .collect(),
        });
    }
    Ok(out)
}

/// The metrics of every slice, keyed `suite/split` and `suite/split/lang`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub model: String,
    pub model_version: u32,
    pub slices: BTreeMap<String, SliceMetrics>,
}

/// Scores `decider` on every routing case except the training split.
pub fn evaluate<D>(decider: &D, cases: &[Case], thresholds: &Thresholds) -> Result<Report, String>
where
    D: Decider<State = RoutingState>,
{
    let mut groups: BTreeMap<String, Vec<Outcome>> = BTreeMap::new();
    for case in cases {
        if !ROUTING_SUITES.contains(&case.suite.as_str()) || case.split == "train" {
            continue;
        }
        let threshold = thresholds.for_suite(&case.suite)?;
        groups
            .entry(format!("{}/{}", case.suite, case.split))
            .or_default()
            .push(outcome(decider, case, threshold)?);
    }
    let mut slices = BTreeMap::new();
    for (name, outcomes) in &groups {
        slices.insert(
            name.clone(),
            slice_metrics(&outcomes.iter().collect::<Vec<_>>()),
        );
        let mut languages = outcomes
            .iter()
            .map(|outcome| outcome.lang.as_str())
            .collect::<Vec<_>>();
        languages.sort_unstable();
        languages.dedup();
        if languages.len() > 1 {
            for lang in languages {
                let rows = outcomes
                    .iter()
                    .filter(|outcome| outcome.lang == lang)
                    .collect::<Vec<_>>();
                slices.insert(format!("{name}/{lang}"), slice_metrics(&rows));
            }
        }
    }
    let model = decider.model();
    Ok(Report {
        model: model.name().to_owned(),
        model_version: model.version(),
        slices,
    })
}

impl Report {
    /// A Markdown table of every slice, percentages to one decimal.
    pub fn to_markdown(&self) -> String {
        let mut out = format!("Model: {} v{}\n\n", self.model, self.model_version);
        out.push_str(
            "| slice | in | oos | top-1 | top-5 | MRR | coverage | selective | OOS abstain | ECE | Brier | AURC |\n",
        );
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        let percent = |value: f64| format!("{:.1}%", value * 100.0);
        for (name, metrics) in &self.slices {
            let _ = writeln!(
                out,
                "| {name} | {} | {} | {} | {} | {:.3} | {} | {} | {} | {:.3} | {:.3} | {:.3} |",
                metrics.in_domain,
                metrics.oos,
                percent(metrics.top1),
                percent(metrics.top5),
                metrics.mrr,
                percent(metrics.coverage),
                percent(metrics.selective_accuracy),
                if metrics.oos == 0 {
                    "-".to_owned()
                } else {
                    percent(metrics.oos_abstain)
                },
                metrics.ece,
                metrics.brier,
                metrics.aurc,
            );
        }
        out
    }
}
