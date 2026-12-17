//! Versioned graph routing context (the Python `RoutingContext` contract).

use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

pub const PARAMETER_TYPES: &[&str] = &["string", "int", "float", "bool", "bytes", "any"];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterSpec {
    pub name: String,
    #[serde(rename = "type")]
    pub parameter_type: String,
    #[serde(default = "default_true")]
    pub required: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationCard {
    pub id: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Vec<ParameterSpec>,
    #[serde(default)]
    pub result: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelSpec {
    pub name: String,
    #[serde(default)]
    pub properties: Vec<PropertySpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertySpec {
    pub name: String,
    #[serde(rename = "type")]
    pub property_type: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeSpec {
    pub name: String,
    #[serde(rename = "from")]
    pub from_label: String,
    #[serde(rename = "to")]
    pub to_label: String,
}

/// The graph the operations act on. A store with no graph schema, such as a key-value
/// namespace whose procedures are the operations, routes with no labels: the schema only adds
/// the overlap between the question and its names to the features.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphSchema {
    pub labels: Vec<LabelSpec>,
    #[serde(default)]
    pub edges: Vec<EdgeSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingContext {
    pub schema_version: u32,
    pub graph: GraphSchema,
    pub operations: Vec<OperationCard>,
    #[serde(default = "default_abstain")]
    pub abstain_option: String,
}

fn default_abstain() -> String {
    "none-of-these".to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextError(pub String);

impl std::fmt::Display for ContextError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid routing context: {}", self.0)
    }
}

impl std::error::Error for ContextError {}

impl RoutingContext {
    /// Fail-closed validation of the context before it reaches the model.
    pub fn validate(&self) -> Result<(), ContextError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ContextError(format!(
                "unsupported context schema version {}",
                self.schema_version
            )));
        }
        if self.operations.is_empty() {
            return Err(ContextError("needs at least one operation".to_owned()));
        }
        let mut operation_ids = std::collections::HashSet::new();
        for operation in &self.operations {
            if !operation_ids.insert(operation.id.as_str()) {
                return Err(ContextError(format!(
                    "duplicate operation id {:?}",
                    operation.id
                )));
            }
            if operation.description.trim().is_empty() {
                return Err(ContextError(format!(
                    "operation {:?} needs a description",
                    operation.id
                )));
            }
            let mut names = std::collections::HashSet::new();
            for parameter in &operation.parameters {
                if !names.insert(parameter.name.as_str()) {
                    return Err(ContextError(format!(
                        "duplicate parameter {:?} on {:?}",
                        parameter.name, operation.id
                    )));
                }
                if !PARAMETER_TYPES.contains(&parameter.parameter_type.as_str()) {
                    return Err(ContextError(format!(
                        "unknown parameter type {:?}",
                        parameter.parameter_type
                    )));
                }
            }
        }
        if self
            .operations
            .iter()
            .any(|operation| operation.id == self.abstain_option)
        {
            return Err(ContextError(
                "the abstain option must not be an operation id".to_owned(),
            ));
        }
        let labels: std::collections::HashSet<&str> = self
            .graph
            .labels
            .iter()
            .map(|label| label.name.as_str())
            .collect();
        for edge in &self.graph.edges {
            if !labels.contains(edge.from_label.as_str())
                || !labels.contains(edge.to_label.as_str())
            {
                return Err(ContextError(format!(
                    "edge {:?} refers to an unknown label",
                    edge.name
                )));
            }
        }
        Ok(())
    }

    /// The text a reranker sees for one operation card.
    pub fn operation_text(card: &OperationCard) -> String {
        let parameters = card
            .parameters
            .iter()
            .map(|parameter| format!("{}:{}", parameter.name, parameter.parameter_type))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{}. {} Parameters: {}.",
            card.id, card.description, parameters
        )
    }
}
