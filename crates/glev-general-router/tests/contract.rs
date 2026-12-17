use std::fs;

use sha2::Digest;

use glev_general_router::{
    Artifact, OperationCard, ParameterSpec, Router, RoutingContext, extract_slots,
};

fn artifact() -> Artifact {
    Artifact::from_json(include_str!("../artifacts/general-router-v1.json")).expect("artifact")
}

#[test]
fn artifact_checksum_and_versions_are_valid() {
    let artifact = artifact();
    assert_eq!(artifact.model_version, 1);
    assert_eq!(artifact.feature_spec.len(), 29);
    assert_eq!(artifact.schema_conditioned.weights.len(), 29);
}

#[test]
fn fixture_checksum_matches_expected() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let expected: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root.join("tests/fixtures/expected.json")).unwrap(),
    )
    .unwrap();
    let cases = fs::read(root.join("tests/fixtures/cases.jsonl")).unwrap();
    let digest = sha2::Sha256::digest(&cases);
    assert_eq!(format!("{:x}", digest), expected["cases_sha256"]);
}

#[test]
fn route_and_slots_are_deterministic() {
    let context = RoutingContext {
        schema_version: 1,
        graph: glev_general_router::GraphSchema {
            labels: vec![glev_general_router::context::LabelSpec {
                name: "Film".to_owned(),
                properties: vec![],
            }],
            edges: vec![],
        },
        operations: vec![
            OperationCard {
                id: "films-by-conditions".to_owned(),
                description: "List films whose year is in a range and whose genre matches."
                    .to_owned(),
                parameters: vec![
                    ParameterSpec {
                        name: "from".to_owned(),
                        parameter_type: "int".to_owned(),
                        required: true,
                    },
                    ParameterSpec {
                        name: "to".to_owned(),
                        parameter_type: "int".to_owned(),
                        required: true,
                    },
                    ParameterSpec {
                        name: "genre".to_owned(),
                        parameter_type: "string".to_owned(),
                        required: true,
                    },
                ],
                result: vec![],
            },
            OperationCard {
                id: "synopsis-search".to_owned(),
                description: "Search film synopses for a text query.".to_owned(),
                parameters: vec![ParameterSpec {
                    name: "query".to_owned(),
                    parameter_type: "string".to_owned(),
                    required: true,
                }],
                result: vec![],
            },
        ],
        abstain_option: "none-of-these".to_owned(),
    };
    context.validate().expect("context");
    let router = Router::new(artifact());
    let question = "1990年代のSF映画を教えて";
    let (first, _) = router.predict(question, &context);
    let (second, _) = router.predict(question, &context);
    assert_eq!(first, second);
    assert_eq!(first[0], "films-by-conditions");
    let extraction = extract_slots(question, &context.operations[0]);
    assert!(extraction.complete());
    assert_eq!(
        extraction.values["from"].value,
        glev_general_router::SlotLiteral::Int(1990)
    );
}

#[test]
fn invalid_context_is_rejected() {
    let context = RoutingContext {
        schema_version: 1,
        graph: glev_general_router::GraphSchema {
            labels: vec![glev_general_router::context::LabelSpec {
                name: "A".to_owned(),
                properties: vec![],
            }],
            edges: vec![],
        },
        operations: vec![
            OperationCard {
                id: "a".to_owned(),
                description: "x".to_owned(),
                parameters: vec![],
                result: vec![],
            },
            OperationCard {
                id: "a".to_owned(),
                description: "y".to_owned(),
                parameters: vec![],
                result: vec![],
            },
        ],
        abstain_option: "none-of-these".to_owned(),
    };
    assert!(context.validate().is_err());
}

#[test]
fn a_store_with_no_graph_schema_routes_on_its_operations() {
    let context = RoutingContext {
        schema_version: 1,
        graph: glev_general_router::GraphSchema::default(),
        operations: vec![
            OperationCard {
                id: "shop/stamina-left".to_owned(),
                description: "How much stamina a player has left.".to_owned(),
                parameters: vec![glev_general_router::ParameterSpec {
                    name: "player".to_owned(),
                    parameter_type: "string".to_owned(),
                    required: true,
                }],
                result: vec!["stamina".to_owned()],
            },
            OperationCard {
                id: "shop/best-players".to_owned(),
                description: "The players with the highest scores.".to_owned(),
                parameters: vec![],
                result: vec!["name".to_owned(), "score".to_owned()],
            },
        ],
        abstain_option: "none-of-these".to_owned(),
    };
    context.validate().expect("no labels is a valid context");
    let (ranked, _) = Router::new(artifact()).predict("Who are the best players?", &context);
    assert_eq!(ranked.len(), 2);
}
