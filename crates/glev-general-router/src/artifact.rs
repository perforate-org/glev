//! Versioned, checksummed model artifact (weights + feature specification versions).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::features::FEATURE_NAMES;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchemaConditionedWeights {
    pub weights: Vec<f64>,
    /// Exact IEEE-754 bits of the frozen weights; this is the canonical checksum input and the
    /// value the runtime decodes, so a JSON decimal round-trip cannot change the model by one bit.
    #[serde(default)]
    pub weights_hex: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainingInfo {
    pub seed: u64,
    pub epochs: u64,
    pub arm: String,
    pub rows: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Artifact {
    pub artifact_version: u32,
    pub model_version: u32,
    pub model: String,
    pub feature_spec: Vec<String>,
    pub schema_conditioned: SchemaConditionedWeights,
    pub cue_lexicon_version: u32,
    pub slot_rule_version: u32,
    pub training: TrainingInfo,
    pub checksum: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactError(pub String);

impl std::fmt::Display for ArtifactError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid router artifact: {}", self.0)
    }
}

impl std::error::Error for ArtifactError {}

fn checksum_payload(artifact: &serde_json::Value) -> String {
    let weights = artifact["schema_conditioned"]["weights_hex"]
        .as_array()
        .expect("weights_hex")
        .iter()
        .map(|weight| weight.as_str().expect("hex weight").to_owned())
        .collect::<Vec<_>>()
        .join("|");
    let training = &artifact["training"];
    [
        artifact["artifact_version"].to_string(),
        artifact["model_version"].to_string(),
        artifact["model"].as_str().expect("model").to_owned(),
        artifact["feature_spec"]
            .as_array()
            .expect("feature spec")
            .iter()
            .map(|name| name.as_str().expect("feature").to_owned())
            .collect::<Vec<_>>()
            .join(","),
        weights,
        artifact["cue_lexicon_version"].to_string(),
        artifact["slot_rule_version"].to_string(),
        training["seed"].to_string(),
        training["epochs"].to_string(),
        training["arm"].as_str().expect("arm").to_owned(),
        training["rows"].to_string(),
    ]
    .join("|")
}

impl Artifact {
    pub fn from_json(text: &str) -> Result<Self, ArtifactError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|error| ArtifactError(format!("JSON: {error}")))?;
        let checksum = value
            .get("checksum")
            .and_then(|value| value.as_str())
            .ok_or_else(|| ArtifactError("missing checksum".to_owned()))?
            .to_owned();
        let actual = format!("{:x}", Sha256::digest(checksum_payload(&value).as_bytes()));
        if actual != checksum {
            return Err(ArtifactError(format!(
                "checksum mismatch: artifact says {checksum}, computed {actual}"
            )));
        }
        let artifact: Artifact = serde_json::from_value(value)
            .map_err(|error| ArtifactError(format!("JSON: {error}")))?;
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn validate(&self) -> Result<(), ArtifactError> {
        if self.artifact_version != 1 || self.model_version != 1 {
            return Err(ArtifactError(format!(
                "unsupported versions artifact={} model={}",
                self.artifact_version, self.model_version
            )));
        }
        if self.feature_spec.len() != FEATURE_NAMES.len()
            || self
                .feature_spec
                .iter()
                .map(String::as_str)
                .ne(FEATURE_NAMES.iter().copied())
        {
            return Err(ArtifactError(
                "feature spec differs from this build".to_owned(),
            ));
        }
        if self.schema_conditioned.weights_hex.len() != FEATURE_NAMES.len() {
            return Err(ArtifactError(format!(
                "expected {} hex weights, got {}",
                FEATURE_NAMES.len(),
                self.schema_conditioned.weights_hex.len()
            )));
        }
        if self.schema_conditioned.weights.len() != FEATURE_NAMES.len() {
            return Err(ArtifactError(format!(
                "expected {} weights, got {}",
                FEATURE_NAMES.len(),
                self.schema_conditioned.weights.len()
            )));
        }
        if self
            .schema_conditioned
            .weights
            .iter()
            .any(|weight| !weight.is_finite())
        {
            return Err(ArtifactError("non-finite weight".to_owned()));
        }
        Ok(())
    }
}

/// The artifact checked into this crate. The checksum and feature-spec checks run on first use.
pub fn frozen_artifact() -> Result<&'static Artifact, ArtifactError> {
    static ARTIFACT: std::sync::OnceLock<Result<Artifact, ArtifactError>> =
        std::sync::OnceLock::new();
    ARTIFACT
        .get_or_init(|| Artifact::from_json(include_str!("../artifacts/general-router-v1.json")))
        .as_ref()
        .map_err(Clone::clone)
}

/// The shared frozen router used by hosts and the inference canister.
pub fn frozen_router() -> Result<&'static crate::model::Router, ArtifactError> {
    static ROUTER: std::sync::OnceLock<Result<crate::model::Router, ArtifactError>> =
        std::sync::OnceLock::new();
    ROUTER
        .get_or_init(|| {
            frozen_artifact().map(|artifact| crate::model::Router::new(artifact.clone()))
        })
        .as_ref()
        .map_err(Clone::clone)
}
