//! Canbench for the bekko-embedding path with the real pack and tokenizer
//! (`CANBENCH_CFG_FILE=canbench-embedding.yml canbench bench_embed`).
//!
//! The assets come from stable memory, as a canister would hold them: canbench preloads the file
//! written by `examples/embedding_bench_assets.rs` (magic, tokenizer length, pack length, the
//! tokenizer JSON, the pack). Each bench is its own call, so fixtures load outside `bench_fn`.

use std::hint::black_box;

use canbench_rs::{bench, bench_fn, bench_scope};

use crate::assets::{HEADER_LEN, Layout};
use crate::embedding::EmbeddingModel;
use crate::pack::Pack;
use crate::text::TextEmbedder;

/// Deterministic getrandom backend for wasm32-unknown-unknown: the tokenizer's hash maps need no
/// unpredictable entropy (see crates/tokenizer-probe).
#[cfg(target_family = "wasm")]
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    // SAFETY: getrandom hands us a valid writable buffer of `len` bytes.
    unsafe { core::ptr::write_bytes(dest, 0, len) };
    Ok(())
}

/// `(offset, length)` of the tokenizer JSON and of the pack in stable memory.
fn layout() -> ((u64, usize), (u64, usize)) {
    let mut header = [0u8; HEADER_LEN as usize];
    ic_cdk::stable::stable_read(0, &mut header);
    let layout = Layout::parse(&header).expect("stable memory holds the embedding assets");
    let at = |(offset, len): (u64, u64)| (offset, len as usize);
    (at(layout.tokenizer()), at(layout.pack()))
}

fn read_stable((offset, len): (u64, usize)) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    ic_cdk::stable::stable_read(offset, &mut bytes);
    bytes
}

fn load_model() -> EmbeddingModel {
    let (_, pack) = layout();
    let pack = Pack::parse(&read_stable(pack)).expect("parse pack");
    EmbeddingModel::from_pack(pack).expect("build model")
}

fn load_embedder() -> TextEmbedder {
    let (tokenizer, _) = layout();
    TextEmbedder::new(&read_stable(tokenizer), load_model()).expect("load tokenizer")
}

/// One-time load: stable memory to heap, pack parse, model build (repacking the projections),
/// tokenizer parse. Wasm memory never shrinks, so `heap_increase` is the peak of the load (the
/// pack bytes and the parsed pack coexist briefly), not the resident size afterwards.
#[bench(raw)]
fn bench_embed_load() -> canbench_rs::BenchResult {
    bench_fn(|| {
        let (tokenizer_at, pack_at) = layout();
        let pack_bytes = {
            let _scope = bench_scope("read_pack");
            read_stable(pack_at)
        };
        let pack = {
            let _scope = bench_scope("parse_pack");
            Pack::parse(&pack_bytes).expect("parse pack")
        };
        drop(pack_bytes);
        let model = {
            let _scope = bench_scope("build_model");
            EmbeddingModel::from_pack(pack).expect("build model")
        };
        let tokenizer_bytes = {
            let _scope = bench_scope("read_tokenizer");
            read_stable(tokenizer_at)
        };
        let embedder = {
            let _scope = bench_scope("parse_tokenizer");
            TextEmbedder::new(&tokenizer_bytes, model).expect("load tokenizer")
        };
        drop(tokenizer_bytes);
        black_box(embedder.model().dims());
    })
}

fn forward(tokens: usize) -> canbench_rs::BenchResult {
    let model = load_model();
    let cfg = model.config();
    let mut ids = vec![cfg.bos_token_id];
    // Arbitrary in-vocabulary ids; the forward cost does not depend on which tokens they are.
    ids.extend((0..tokens - 2).map(|index| 1000 + (index as u32 * 7919) % 200_000));
    ids.push(cfg.eos_token_id);
    bench_fn(|| {
        black_box(model.embed_ids(black_box(&ids)).expect("embed"));
    })
}

#[bench(raw)]
fn bench_embed_forward_l16() -> canbench_rs::BenchResult {
    forward(16)
}

#[bench(raw)]
fn bench_embed_forward_l32() -> canbench_rs::BenchResult {
    forward(32)
}

const QUERY_JA: &str = "東京でおすすめのラーメン屋は？";
const QUERY_EN: &str = "how do vector databases handle updates";

fn tokenize(text: &str) -> canbench_rs::BenchResult {
    let embedder = load_embedder();
    bench_fn(|| {
        black_box(embedder.tokenize(black_box(text)).expect("tokenize"));
    })
}

#[bench(raw)]
fn bench_embed_tokenize_ja() -> canbench_rs::BenchResult {
    tokenize(QUERY_JA)
}

#[bench(raw)]
fn bench_embed_tokenize_en() -> canbench_rs::BenchResult {
    tokenize(QUERY_EN)
}

/// End to end for a short query: tokenize, forward, pool, normalize.
fn text(text: &str) -> canbench_rs::BenchResult {
    let embedder = load_embedder();
    ic_cdk::println!(
        "{text:?}: {} tokens",
        embedder.tokenize(text).expect("tokenize").len()
    );
    bench_fn(|| {
        black_box(embedder.embed(black_box(text)).expect("embed"));
    })
}

#[bench(raw)]
fn bench_embed_text_ja() -> canbench_rs::BenchResult {
    text(QUERY_JA)
}

#[bench(raw)]
fn bench_embed_text_en() -> canbench_rs::BenchResult {
    text(QUERY_EN)
}

/// A canister query starts from the heap its last update left: anything the tokenizer or the
/// model builds lazily on first use is rebuilt by every query. This bench embeds the same text
/// twice on a fresh embedder; `first` is what a query pays, `second` the warm cost.
#[bench(raw)]
fn bench_embed_text_ja_cold() -> canbench_rs::BenchResult {
    let embedder = load_embedder();
    bench_fn(|| {
        {
            let _scope = bench_scope("first");
            black_box(embedder.embed(black_box(QUERY_JA)).expect("embed"));
        }
        {
            let _scope = bench_scope("second");
            black_box(embedder.embed(black_box(QUERY_JA)).expect("embed"));
        }
    })
}
