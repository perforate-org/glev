//! Write the stable-memory image the embedding canbench reads (see `src/bench_embedding.rs`):
//! `GLEVEMB1`, u64 tokenizer length, u64 pack length (little endian), tokenizer JSON, pack.
//!
//! ```text
//! cargo run -p glev-infer --example embedding_bench_assets -- TOKENIZER.json PACK OUT.bin
//! ```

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
    let mut image = b"GLEVEMB1".to_vec();
    image.extend_from_slice(&(tokenizer.len() as u64).to_le_bytes());
    image.extend_from_slice(&(pack.len() as u64).to_le_bytes());
    image.extend_from_slice(&tokenizer);
    image.extend_from_slice(&pack);
    if let Err(error) = std::fs::write(out, &image) {
        eprintln!("{out}: {error}");
        std::process::exit(1);
    }
    println!("{} bytes -> {out}", image.len());
}
