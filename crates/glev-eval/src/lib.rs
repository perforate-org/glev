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
const ROUTING_SUITES: &[&str] = &[
    "synthetic",
    "gate",
    "holdout",
    "movie",
    "knowledge",
    "wild",
    "blind",
];

/// The threshold of a graph that was never calibrated (the Gleaph routing canister's default).
/// The blind suite's schemas are unseen by construction, so it is scored at this value unless
/// thresholds are calibrated.
pub const UNCALIBRATED_THRESHOLD: f64 = 0.2;

/// Splits that tune thresholds or pick models, and splits that only report.
const DEV_SPLITS: &[&str] = &["dev", "real_dev"];
const TEST_SPLITS: &[&str] = &["test", "real_test", "wild"];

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

/// The fixture of the frozen router (`glev-general-router/tests/fixtures/cases.jsonl`), the
/// blind suite (`suites/blind-v1.jsonl`, built by `experiments/general_routing/blind_eval.py`) and
/// its out-of-scope probes without the rule's cue words (`suites/oos-probe-v1.jsonl`, splits
/// `probe_dev` and `probe_test`, and `suites/oos-probe-v2.jsonl`, splits `probe2_dev` and
/// `probe2_test`, built by `experiments/general_routing/oos_probe.py`).
pub fn default_cases() -> Result<Vec<Case>, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut cases = load_cases(&root.join("../glev-general-router/tests/fixtures/cases.jsonl"))?;
    cases.extend(load_cases(&root.join("suites/blind-v1.jsonl"))?);
    cases.extend(load_cases(&root.join("suites/oos-probe-v1.jsonl"))?);
    cases.extend(load_cases(&root.join("suites/oos-probe-v2.jsonl"))?);
    Ok(cases)
}

/// The frozen router's calibrated thresholds (`expected.json` of its fixture).
pub fn frozen_thresholds() -> Result<Thresholds, String> {
    Thresholds::from_expected(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../glev-general-router/tests/fixtures/expected.json"),
    )
}

/// Reads a JSON-lines file of cases.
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
        let value = match self.0.get(name) {
            Some(value) => *value,
            None if suite == "blind" => UNCALIBRATED_THRESHOLD,
            None => return Err(format!("no threshold for suite {suite}")),
        };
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
    ("blind", "dev"),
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
            ["synthetic", "gate", "movie", "knowledge", "wild", "blind"]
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
    /// How sure the model is that the question is in scope: the top probability, or -1 when the
    /// model's own rule abstained (a rule abstention is surer than any probability).
    in_scope_score: f64,
    squared_error: f64,
    abstained: bool,
}

impl Outcome {
    fn hit(&self) -> bool {
        self.rank == Some(1)
    }

    /// The decision the canister would act on is right: an in-scope question answered with the
    /// expected operation, or an out-of-scope question abstained.
    fn decided_right(&self) -> bool {
        match self.target {
            Some(_) => !self.abstained && self.hit(),
            None => self.abstained,
        }
    }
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
    let rule_abstained = judgement.abstain().is_some();
    let top_probability = distribution.top().1.get();
    Ok(Outcome {
        lang: case.lang.clone(),
        rank: target
            .as_deref()
            .and_then(|target| rank_of(distribution, target)),
        top_probability,
        in_scope_score: if rule_abstained {
            -1.0
        } else {
            top_probability
        },
        squared_error: target
            .as_deref()
            .map(|target| squared_error(distribution, target))
            .unwrap_or(0.0),
        target,
        abstained: rule_abstained || distribution.confident_top(threshold).is_none(),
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

/// Metrics of one slice. Rates are fractions in `[0, 1]`; a rate over zero rows is 0. The
/// intervals are 95% Wilson score intervals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceMetrics {
    pub in_domain: usize,
    pub oos: usize,
    pub top1: f64,
    pub top1_ci: (f64, f64),
    pub top5: f64,
    pub mrr: f64,
    pub coverage: f64,
    pub selective_accuracy: f64,
    pub oos_abstain: f64,
    pub oos_abstain_ci: (f64, f64),
    /// Probability that an in-scope question gets a higher in-scope score than an out-of-scope
    /// one (ties count half); threshold free. 0 when either side is empty.
    pub oos_auroc: f64,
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

/// 95% Wilson score interval of `hits` out of `total` (`(0, 0)` over zero rows).
fn wilson(hits: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    const Z: f64 = 1.959_963_984_540_054;
    let n = total as f64;
    let p = hits as f64 / n;
    let denominator = 1.0 + Z * Z / n;
    let centre = (p + Z * Z / (2.0 * n)) / denominator;
    let half = Z * (p * (1.0 - p) / n + Z * Z / (4.0 * n * n)).sqrt() / denominator;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Area under the ROC curve of the in-scope score, in-scope questions as positives.
fn oos_auroc(outcomes: &[&Outcome]) -> f64 {
    let (positives, negatives): (Vec<&Outcome>, Vec<&Outcome>) = outcomes
        .iter()
        .copied()
        .partition(|outcome| outcome.target.is_some());
    if positives.is_empty() || negatives.is_empty() {
        return 0.0;
    }
    let mut wins = 0.0;
    for positive in &positives {
        for negative in &negatives {
            wins += match positive.in_scope_score.total_cmp(&negative.in_scope_score) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
        }
    }
    wins / (positives.len() * negatives.len()) as f64
}

fn slice_metrics(outcomes: &[&Outcome]) -> SliceMetrics {
    let in_domain = outcomes
        .iter()
        .filter(|outcome| outcome.target.is_some())
        .copied()
        .collect::<Vec<_>>();
    let oos = outcomes.len() - in_domain.len();
    let hits = in_domain.iter().filter(|outcome| outcome.hit()).count();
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
        top1: ratio(hits, in_domain.len()),
        top1_ci: wilson(hits, in_domain.len()),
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
            answered.iter().filter(|outcome| outcome.hit()).count(),
            answered.len(),
        ),
        oos_abstain: ratio(oos_abstained, oos),
        oos_abstain_ci: wilson(oos_abstained, oos),
        oos_auroc: oos_auroc(outcomes),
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

/// The metrics of every slice, keyed `suite/split` and `suite/split/lang`, plus `pooled/dev`
/// and `pooled/test` (every dev split, every test split including `wild` and `blind/test`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub model: String,
    pub model_version: u32,
    pub slices: BTreeMap<String, SliceMetrics>,
}

/// Every scored routing question of one model, in case order.
pub struct Scored {
    model: String,
    model_version: u32,
    rows: Vec<(String, Outcome)>,
}

/// The pooled slice a split belongs to, if any.
fn pool(split: &str) -> Option<&'static str> {
    if DEV_SPLITS.contains(&split) {
        Some("pooled/dev")
    } else if TEST_SPLITS.contains(&split) {
        Some("pooled/test")
    } else {
        None
    }
}

/// Scores `decider` on every routing case except the training split.
pub fn score<D>(decider: &D, cases: &[Case], thresholds: &Thresholds) -> Result<Scored, String>
where
    D: Decider<State = RoutingState>,
{
    let mut rows = Vec::new();
    for case in cases {
        if !ROUTING_SUITES.contains(&case.suite.as_str()) || case.split == "train" {
            continue;
        }
        let threshold = thresholds.for_suite(&case.suite)?;
        rows.push((
            format!("{}/{}", case.suite, case.split),
            outcome(decider, case, threshold)?,
        ));
    }
    let model = decider.model();
    Ok(Scored {
        model: model.name().to_owned(),
        model_version: model.version(),
        rows,
    })
}

impl Scored {
    /// Row indices of each slice and of each pooled slice.
    fn groups(&self) -> BTreeMap<String, Vec<usize>> {
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, (slice, _)) in self.rows.iter().enumerate() {
            groups.entry(slice.clone()).or_default().push(index);
            if let Some(pooled) = slice.split('/').nth(1).and_then(pool) {
                groups.entry(pooled.to_owned()).or_default().push(index);
            }
        }
        groups
    }

    fn outcomes(&self, indices: &[usize]) -> Vec<&Outcome> {
        indices
            .iter()
            .filter_map(|index| self.rows.get(*index).map(|(_, outcome)| outcome))
            .collect()
    }

    /// The per-slice report, with a per-language breakdown where a slice mixes languages.
    pub fn report(&self) -> Report {
        let mut slices = BTreeMap::new();
        for (name, indices) in self.groups() {
            let outcomes = self.outcomes(&indices);
            slices.insert(name.clone(), slice_metrics(&outcomes));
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
                        .copied()
                        .collect::<Vec<_>>();
                    slices.insert(format!("{name}/{lang}"), slice_metrics(&rows));
                }
            }
        }
        Report {
            model: self.model.clone(),
            model_version: self.model_version,
            slices,
        }
    }
}

/// Scores `decider` on every routing case except the training split.
pub fn evaluate<D>(decider: &D, cases: &[Case], thresholds: &Thresholds) -> Result<Report, String>
where
    D: Decider<State = RoutingState>,
{
    Ok(score(decider, cases, thresholds)?.report())
}

fn percent(value: f64) -> String {
    format!("{:.1}%", value * 100.0)
}

impl Report {
    /// A Markdown table of every slice, percentages to one decimal.
    pub fn to_markdown(&self) -> String {
        let mut out = format!("Model: {} v{}\n\n", self.model, self.model_version);
        out.push_str(
            "| slice | in | oos | top-1 | top-1 95% CI | top-5 | MRR | coverage | selective | OOS abstain | OOS AUROC | ECE | Brier | AURC |\n",
        );
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for (name, metrics) in &self.slices {
            let (low, high) = metrics.top1_ci;
            let _ = writeln!(
                out,
                "| {name} | {} | {} | {} | {}–{} | {} | {:.3} | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} |",
                metrics.in_domain,
                metrics.oos,
                percent(metrics.top1),
                percent(low),
                percent(high),
                percent(metrics.top5),
                metrics.mrr,
                percent(metrics.coverage),
                percent(metrics.selective_accuracy),
                if metrics.oos == 0 {
                    "-".to_owned()
                } else {
                    percent(metrics.oos_abstain)
                },
                if metrics.oos == 0 || metrics.in_domain == 0 {
                    "-".to_owned()
                } else {
                    format!("{:.3}", metrics.oos_auroc)
                },
                metrics.ece,
                metrics.brier,
                metrics.aurc,
            );
        }
        out
    }
}

/// Resamples drawn for each paired bootstrap interval.
const BOOTSTRAP_RESAMPLES: usize = 2000;

/// SplitMix64: a fixed-seed generator so a comparison is reproducible.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Exact two-sided McNemar test: the binomial probability of a split at least as uneven as
/// `only_left` against `only_right` when each discordant pair is a fair coin.
fn mcnemar(only_left: usize, only_right: usize) -> f64 {
    let n = only_left + only_right;
    if n == 0 {
        return 1.0;
    }
    let smaller = only_left.min(only_right);
    let ln_half = -(n as f64) * std::f64::consts::LN_2;
    let mut ln_choose = 0.0f64;
    let mut tail = 0.0;
    for i in 0..=smaller {
        if i > 0 {
            ln_choose += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        tail += (ln_choose + ln_half).exp();
    }
    (2.0 * tail).min(1.0)
}

/// A paired comparison of one rate between two models on the same questions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedRate {
    pub rows: usize,
    pub baseline: f64,
    pub candidate: f64,
    /// Candidate minus baseline, with its 95% paired bootstrap interval.
    pub difference: f64,
    pub difference_ci: (f64, f64),
    /// Exact McNemar p-value over the questions only one model gets right.
    pub p_value: f64,
}

fn paired(pairs: &[(bool, bool)], rng: &mut SplitMix) -> PairedRate {
    let rows = pairs.len();
    let rate = |count: usize| ratio(count, rows);
    let baseline = pairs.iter().filter(|(left, _)| *left).count();
    let candidate = pairs.iter().filter(|(_, right)| *right).count();
    let only_left = pairs
        .iter()
        .filter(|(left, right)| *left && !*right)
        .count();
    let only_right = pairs
        .iter()
        .filter(|(left, right)| !*left && *right)
        .count();
    let mut differences = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    if rows > 0 {
        for _ in 0..BOOTSTRAP_RESAMPLES {
            let mut total = 0i64;
            for _ in 0..rows {
                if let Some((left, right)) = pairs.get(rng.below(rows)) {
                    total += i64::from(*right) - i64::from(*left);
                }
            }
            differences.push(total as f64 / rows as f64);
        }
    }
    differences.sort_by(f64::total_cmp);
    let quantile = |q: f64| {
        let index = ((differences.len() as f64 - 1.0) * q).round() as usize;
        differences.get(index).copied().unwrap_or(0.0)
    };
    PairedRate {
        rows,
        baseline: rate(baseline),
        candidate: rate(candidate),
        difference: rate(candidate) - rate(baseline),
        difference_ci: (quantile(0.025), quantile(0.975)),
        p_value: mcnemar(only_left, only_right),
    }
}

/// The paired comparison of one slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceComparison {
    /// In-scope questions whose top card is the expected one.
    pub top1: PairedRate,
    /// Out-of-scope questions abstained.
    pub oos_abstain: PairedRate,
    /// Every question decided right: answered with the expected card, or abstained when out of
    /// scope (what the canister acts on).
    pub decided_right: PairedRate,
}

/// Two models scored on the same questions, slice by slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub baseline: String,
    pub candidate: String,
    pub slices: BTreeMap<String, SliceComparison>,
}

/// Compares `candidate` with `baseline`; both must have scored the same cases.
pub fn compare(baseline: &Scored, candidate: &Scored) -> Result<Comparison, String> {
    if baseline.rows.len() != candidate.rows.len()
        || baseline
            .rows
            .iter()
            .zip(&candidate.rows)
            .any(|((left, _), (right, _))| left != right)
    {
        return Err("the two models were not scored on the same cases".to_owned());
    }
    let mut rng = SplitMix(0x5EED_61E7);
    let mut slices = BTreeMap::new();
    for (name, indices) in baseline.groups() {
        let pairs = baseline
            .outcomes(&indices)
            .into_iter()
            .zip(candidate.outcomes(&indices))
            .collect::<Vec<_>>();
        let select = |in_scope: Option<bool>, right: fn(&Outcome) -> bool| {
            pairs
                .iter()
                .filter(|(left, _)| in_scope.is_none_or(|wanted| left.target.is_some() == wanted))
                .map(|(left, other)| (right(left), right(other)))
                .collect::<Vec<_>>()
        };
        let top1 = select(Some(true), Outcome::hit);
        let oos = select(Some(false), |outcome| outcome.abstained);
        let decided = select(None, Outcome::decided_right);
        slices.insert(
            name,
            SliceComparison {
                top1: paired(&top1, &mut rng),
                oos_abstain: paired(&oos, &mut rng),
                decided_right: paired(&decided, &mut rng),
            },
        );
    }
    Ok(Comparison {
        baseline: format!("{} v{}", baseline.model, baseline.model_version),
        candidate: format!("{} v{}", candidate.model, candidate.model_version),
        slices,
    })
}

impl Comparison {
    /// A Markdown table: each rate for both models, the difference with its interval, and p.
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "Baseline: {}; candidate: {}. Differences are candidate minus baseline with a 95% \
             paired bootstrap interval; p is the exact McNemar test.\n\n",
            self.baseline, self.candidate
        );
        out.push_str("| slice | metric | n | baseline | candidate | difference | 95% CI | p |\n");
        out.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for (name, slice) in &self.slices {
            for (metric, rate) in [
                ("top-1", &slice.top1),
                ("OOS abstain", &slice.oos_abstain),
                ("decided right", &slice.decided_right),
            ] {
                if rate.rows == 0 {
                    continue;
                }
                let (low, high) = rate.difference_ci;
                let _ = writeln!(
                    out,
                    "| {name} | {metric} | {} | {} | {} | {:+.1} | {:+.1} to {:+.1} | {:.3} |",
                    rate.rows,
                    percent(rate.baseline),
                    percent(rate.candidate),
                    rate.difference * 100.0,
                    low * 100.0,
                    high * 100.0,
                    rate.p_value,
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{mcnemar, wilson};

    #[test]
    fn mcnemar_is_the_two_sided_binomial_tail() {
        // Five discordant pairs all one way: 2 * (1/2)^5.
        assert!((mcnemar(0, 5) - 0.0625).abs() < 1e-12);
        assert!((mcnemar(5, 0) - 0.0625).abs() < 1e-12);
        // An even split is no evidence at all.
        assert_eq!(mcnemar(3, 3), 1.0);
        assert_eq!(mcnemar(0, 0), 1.0);
        // 1 against 9: 2 * (1 + 10) / 1024.
        assert!((mcnemar(1, 9) - 22.0 / 1024.0).abs() < 1e-12);
    }

    #[test]
    fn wilson_stays_inside_the_unit_interval() {
        assert_eq!(wilson(0, 0), (0.0, 0.0));
        let (low, high) = wilson(10, 10);
        assert!(low > 0.69 && low < 0.73 && high > 1.0 - 1e-9 && high <= 1.0);
        let (low, high) = wilson(0, 10);
        assert!((0.0..1e-9).contains(&low) && high > 0.27 && high < 0.31);
    }
}
