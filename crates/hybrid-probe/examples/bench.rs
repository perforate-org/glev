//! Driver for the hybrid probe canister: artifact load and per-question instructions over every
//! question of the router fixture and the blind suite.
//!
//! Usage (from the glev workspace):
//!   cargo build -p glev-hybrid-probe --target wasm32-unknown-unknown --release
//!   PROBE_WASM=target/wasm32-unknown-unknown/release/glev_hybrid_probe.wasm \
//!     POCKET_IC_BIN=/usr/local/bin/pocket-ic cargo run --release -p glev-hybrid-probe --example bench

use candid::{Decode, Encode, Principal};
use glev_general_router::RoutingContext;
use pocket_ic::PocketIcBuilder;

const ADMIN: Principal = Principal::from_slice(&[0xAA; 29]);

#[derive(candid::CandidType, candid::Deserialize, Debug)]
struct Measured {
    instructions: u64,
    detail: String,
}

fn call(pic: &pocket_ic::PocketIc, canister: Principal, method: &str, arg: Vec<u8>) -> Measured {
    let bytes = pic
        .update_call(canister, ADMIN, method, arg)
        .unwrap_or_else(|error| panic!("{method}: {error}"));
    Decode!(&bytes, Result<Measured, String>)
        .unwrap_or_else(|error| panic!("decode {method}: {error}"))
        .unwrap_or_else(|error| panic!("{method}: {error}"))
}

fn cases() -> Vec<(String, String, RoutingContext)> {
    [
        include_str!("../../glev-general-router/tests/fixtures/cases.jsonl"),
        include_str!("../../glev-eval/suites/blind-v1.jsonl"),
    ]
    .into_iter()
    .flat_map(str::lines)
    .filter(|line| !line.trim().is_empty())
    .map(|line| {
        let value: serde_json::Value = serde_json::from_str(line).expect("case");
        let context = value["context"].clone();
        (
            value["question"].as_str().expect("question").to_owned(),
            context.to_string(),
            serde_json::from_value(context).expect("context"),
        )
    })
    .collect()
}

fn summary(name: &str, mut values: Vec<u64>) {
    values.sort_unstable();
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    let mean = values.iter().sum::<u64>() as f64 / values.len() as f64;
    println!(
        "| {name} | {} | {:.0} | {} | {} | {} | {} |",
        values.len(),
        mean,
        at(0.0),
        at(0.5),
        at(0.95),
        at(1.0)
    );
}

fn main() {
    let wasm_path = std::env::var("PROBE_WASM").expect("set PROBE_WASM");
    let server = std::env::var("POCKET_IC_BIN").expect("set POCKET_IC_BIN");
    let wasm = std::fs::read(&wasm_path).expect("read probe wasm");
    println!("wasm: {} bytes", wasm.len());

    let pic = PocketIcBuilder::new()
        .with_server_binary(std::path::PathBuf::from(server))
        .with_application_subnet()
        .build();
    let probe = pic.create_canister();
    pic.add_cycles(probe, 200_000_000_000_000);
    pic.set_controllers(probe, None, vec![ADMIN])
        .expect("controller");
    pic.install_canister(probe, wasm, Encode!(&()).unwrap(), Some(ADMIN));

    println!("| first use | instructions | detail |\n| --- | ---: | --- |");
    for which in ["embedding", "student", "router", "hybrid"] {
        let report = call(&pic, probe, "load", Encode!(&which.to_owned()).unwrap());
        println!("| {which} | {} | {} |", report.instructions, report.detail);
    }

    let cases = cases();
    let native_v2 = glev_student::frozen_hybrid_v2().expect("v2");
    let native_v3 = glev_student::frozen_hybrid().expect("production hybrid");
    let production = native_v3.version();
    let (mut v2, mut v3, mut cold, mut tokens, mut questions) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut cards = Vec::<String>::new();
    for (question, json, context) in &cases {
        let fresh = context
            .operations
            .iter()
            .map(RoutingContext::operation_text)
            .filter(|text| !cards.contains(text))
            .collect::<Vec<_>>();
        for (version, native, out) in [
            (2u32, &native_v2, &mut v2),
            (production, &native_v3, &mut v3),
        ] {
            let report = call(
                &pic,
                probe,
                "route",
                Encode!(&version, question, json).unwrap(),
            );
            let chosen = native.predict(question, context).0[0].clone();
            assert!(
                report.detail.starts_with(&format!("{chosen} ")),
                "{question}"
            );
            if version == production && !fresh.is_empty() {
                cold.push(report.instructions);
            } else {
                out.push(report.instructions);
            }
        }
        cards.extend(fresh);
        tokens.push(call(&pic, probe, "tokenize", Encode!(question).unwrap()).instructions);
        questions.push(call(&pic, probe, "embed", Encode!(question).unwrap()).instructions);
    }
    let card_cost = cards
        .iter()
        .map(|text| call(&pic, probe, "embed", Encode!(text).unwrap()).instructions)
        .collect::<Vec<_>>();
    println!(
        "\n{} questions, {} distinct card texts\n",
        cases.len(),
        cards.len()
    );
    println!(
        "| per question | n | mean | min | median | p95 | max |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    summary("hybrid v2 (route)", v2);
    summary("production hybrid (route, cards cached)", v3);
    summary("production hybrid (route, some card not cached yet)", cold);
    summary("WordPiece of the question", tokens);
    summary("WordPiece + pooled vector of the question", questions);
    summary(
        "WordPiece + pooled vector of one card (uncached)",
        card_cost,
    );
}
