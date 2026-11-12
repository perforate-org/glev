//! Driver for the tokenizer probe canister.
//!
//! Usage (from the glev workspace):
//!   PROBE_WASM=... GLEV_TOKENIZER=... POCKET_IC_BIN=... \
//!     cargo run -p glev-tokenizer-probe --example bench

use candid::{Decode, Encode, Principal};
use pocket_ic::PocketIcBuilder;
use tokenizers::Tokenizer;

const CHUNK: usize = 1_900_000;
const ADMIN: Principal = Principal::from_slice(&[0xAA; 29]);

#[derive(candid::CandidType, candid::Deserialize, serde::Serialize)]
struct InstallChunk {
    offset: u64,
    bytes: Vec<u8>,
}

#[derive(candid::CandidType, candid::Deserialize, Debug)]
struct LoadReport {
    bytes: u64,
    instructions: u64,
}

#[derive(candid::CandidType, candid::Deserialize, Debug)]
struct EncodeReport {
    ids: Vec<u32>,
    instructions: u64,
}

fn call<T: candid::CandidType + serde::de::DeserializeOwned>(
    pic: &pocket_ic::PocketIc,
    canister: Principal,
    method: &str,
    arg: Vec<u8>,
) -> T {
    let bytes = pic
        .update_call(canister, ADMIN, method, arg)
        .unwrap_or_else(|error| panic!("{method}: {error}"));
    let result: Result<T, String> = Decode!(&bytes, Result<T, String>)
        .unwrap_or_else(|error| panic!("decode {method}: {error}"));
    result.unwrap_or_else(|error| panic!("{method}: {error}"))
}

fn samples() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "short_en",
            "Show me the shortest path between Alice and the GraphRAG team.",
        ),
        (
            "medium_en",
            "Which documents cite the GraphRAG paper and are readable by the vector index team?",
        ),
        (
            "long_en",
            "Find every document that mentions the long-context retrieval evaluation, then list the teams that can read those documents, and show the shortest path from the GraphRAG paper to each of them within three hops.",
        ),
        (
            "short_ja",
            "GraphRAGの論文を引用している文書を深さ3まで教えてください。",
        ),
        (
            "long_ja",
            "長文コンテキストの検索評価について書かれた文書をすべて探し、その文書を読めるチームを列挙したうえで、GraphRAGの論文から各チームまでの最短経路を3ホップ以内で示してください。",
        ),
        (
            "url",
            "Summarize https://example.com/papers/graphrag?q=long%20context&x=1",
        ),
    ]
}

fn main() {
    let wasm_path =
        std::env::var("PROBE_WASM").expect("set PROBE_WASM to the built glev_tokenizer_probe.wasm");
    let tokenizer_path =
        std::env::var("GLEV_TOKENIZER").expect("set GLEV_TOKENIZER to tokenizer.json");
    let server = std::env::var("POCKET_IC_BIN").expect("set POCKET_IC_BIN");
    let wasm = std::fs::read(&wasm_path).expect("read probe wasm");
    let json = std::fs::read(&tokenizer_path).expect("read tokenizer");
    let reference = Tokenizer::from_bytes(&json).expect("native tokenizer");

    let pic = PocketIcBuilder::new()
        .with_server_binary(std::path::PathBuf::from(server))
        .with_application_subnet()
        .build();
    let probe = pic.create_canister();
    pic.add_cycles(probe, 200_000_000_000_000);
    pic.set_controllers(probe, None, vec![ADMIN])
        .expect("controller");
    pic.install_canister(probe, wasm.clone(), Encode!(&()).unwrap(), Some(ADMIN));

    println!(
        "uploading {} bytes in {} chunks",
        json.len(),
        json.len().div_ceil(CHUNK)
    );
    for (index, chunk) in json.chunks(CHUNK).enumerate() {
        let offset = (index * CHUNK) as u64;
        let arg = Encode!(&InstallChunk {
            offset,
            bytes: chunk.to_vec(),
        })
        .unwrap();
        let installed: u64 = call(&pic, probe, "admin_install_chunk", arg);
        assert_eq!(installed, ((index + 1) * CHUNK).min(json.len()) as u64);
    }
    let load: LoadReport = call(&pic, probe, "admin_install_finish", Encode!(&()).unwrap());
    println!("install load: {load:?}");

    for (name, text) in samples() {
        let report: EncodeReport =
            call(&pic, probe, "tokenize", Encode!(&text.to_owned()).unwrap());
        let expected = reference.encode(text, false).expect("reference encode");
        let expected_ids = expected.get_ids().to_vec();
        assert_eq!(report.ids, expected_ids, "id mismatch for {name}");
        println!(
            "{name}: {} tokens, {} instructions",
            report.ids.len(),
            report.instructions
        );
    }

    // Upgrade measurement: post_upgrade restores and re-parses the tokenizer under the 300B budget.
    pic.upgrade_canister(probe, wasm, Encode!(&()).unwrap(), Some(ADMIN))
        .expect("upgrade probe");
    let report_bytes = pic
        .query_call(probe, ADMIN, "load_report", Encode!(&()).unwrap())
        .expect("load_report query");
    let upgraded: Option<LoadReport> =
        Decode!(&report_bytes, Option<LoadReport>).expect("decode load report");
    println!("upgrade load: {upgraded:?}");
    let report: EncodeReport = call(
        &pic,
        probe,
        "tokenize",
        Encode!(&samples()[0].1.to_owned()).unwrap(),
    );
    println!("post-upgrade tokenize: {report:?}");
}
