//! Write the stable-memory image the embedding canbench reads (see `src/bench_embedding.rs`):
//! the layout of `glev_infer::assets`.
//!
//! ```text
//! cargo run -p glev-infer --example embedding_bench_assets -- TOKENIZER.json PACK OUT.bin
//! ```

use glev_infer::assets;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tokenizer, pack, out] = &args[..] else {
        eprintln!("usage: embedding_bench_assets TOKENIZER.json PACK OUT.bin");
        std::process::exit(2);
    };
    let read = |path: &String| {
        std::fs::read(path).unwrap_or_else(|error| {
            eprintln!("{path}: {error}");
            std::process::exit(1);
        })
    };
    let (tokenizer, pack) = (read(tokenizer), read(pack));
    let Some(image) = assets::image(&tokenizer, &pack) else {
        eprintln!("image too large");
        std::process::exit(1);
    };
    if let Err(error) = std::fs::write(out, &image) {
        eprintln!("{out}: {error}");
        std::process::exit(1);
    }
    println!("{} bytes -> {out}", image.len());
}
