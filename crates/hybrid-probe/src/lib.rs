//! Measurement canister for the routing hybrid.
//!
//! The student, frozen router and static embedding artifacts are compiled in (as Gleaph's routing
//! canister would compile them in). Every method returns the `performance_counter(0)` delta of the
//! measured work only; parsing the Candid argument and the context JSON is outside it.

use candid::CandidType;
use glev_general_router::RoutingContext;
use ic_cdk::api::performance_counter;
use serde::Deserialize;

#[derive(Clone, Debug, CandidType, Deserialize)]
pub struct Measured {
    pub instructions: u64,
    /// The chosen card (routing) or the token count (tokenize / embed).
    pub detail: String,
}

fn measure(work: impl FnOnce() -> Result<String, String>) -> Result<Measured, String> {
    let start = performance_counter(0);
    let detail = work()?;
    Ok(Measured {
        instructions: performance_counter(0).saturating_sub(start),
        detail,
    })
}

/// First use of one artifact: `embedding`, `student`, `router`, or `hybrid` (all three).
#[ic_cdk::update]
fn load(which: String) -> Result<Measured, String> {
    measure(|| match which.as_str() {
        "embedding" => glev_embed::frozen_embedding()
            .map(|embedding| format!("{embedding:?}"))
            .map_err(|error| error.to_string()),
        "student" => glev_student::frozen_student()
            .map(|student| format!("{:?}", student.shape()))
            .map_err(|error| error.to_string()),
        "router" => glev_general_router::frozen_router()
            .map(|_| "router".to_owned())
            .map_err(|error| error.to_string()),
        "hybrid" => glev_student::frozen_hybrid()
            .map(|hybrid| format!("v{}", hybrid.version()))
            .map_err(|error| error.to_string()),
        other => Err(format!("unknown artifact {other}")),
    })
}

/// The hybrid's probabilities for one question (`version` 2, or the production version).
#[ic_cdk::update]
fn route(version: u32, question: String, context: String) -> Result<Measured, String> {
    let context: RoutingContext =
        serde_json::from_str(&context).map_err(|error| error.to_string())?;
    let hybrid = if version == 2 {
        glev_student::frozen_hybrid_v2()
    } else {
        glev_student::frozen_hybrid()
    }
    .map_err(|error| error.to_string())?;
    if hybrid.version() != version {
        return Err(format!("unknown hybrid v{version}"));
    }
    measure(|| {
        let (ordered, confidence) = hybrid.predict(&question, &context);
        Ok(format!(
            "{} {confidence:.4}",
            ordered.first().cloned().unwrap_or_default()
        ))
    })
}

/// WordPiece only.
#[ic_cdk::update]
fn tokenize(text: String) -> Result<Measured, String> {
    let embedding = glev_embed::frozen_embedding().map_err(|error| error.to_string())?;
    measure(|| Ok(embedding.tokenizer().ids(&text).len().to_string()))
}

/// WordPiece plus the pooled unit vector of one text (what one uncached card or a question
/// costs).
#[ic_cdk::update]
fn embed(text: String) -> Result<Measured, String> {
    let embedding = glev_embed::frozen_embedding().map_err(|error| error.to_string())?;
    measure(|| Ok(embedding.vector(&text).len().to_string()))
}

/// Number of cached card vectors.
#[ic_cdk::query]
fn cached_cards() -> u64 {
    glev_embed::frozen_embedding().map_or(0, |embedding| embedding.cached_cards() as u64)
}
