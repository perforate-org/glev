//! Schema/catalog-conditioned general router.
//!
//! The library reproduces the frozen Python experiment in
//! `glev/experiments/general_routing`: a conditional-logit reranker over operation cards and a
//! deterministic, schema-conditioned slot extractor. It is host-side and canister-ready: no
//! tokenizer asset or neural pack is required, only the versioned linear artifact and the graph
//! routing context.

pub mod artifact;
pub mod context;
pub mod decide;
pub mod features;
pub mod model;
pub mod oos;
pub mod slots;
pub mod tokenize;

pub use artifact::{Artifact, frozen_artifact, frozen_router};
pub use context::{GraphSchema, OperationCard, ParameterSpec, RoutingContext};
pub use decide::{
    ROUTE_QUESTION_ID, RouteRequestError, RoutingState, answer_routing, answer_routing_with,
    route_request,
};
pub use features::{FEATURE_NAMES, context_features};
pub use model::{Router, softmax};
pub use oos::rule_abstain;
pub use slots::{SlotExtraction, SlotLiteral, SlotValue, extract_slots};
