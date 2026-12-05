// Scratch (not committed): print the table rows of each stdin line's text as a JSON array.
use std::io::BufRead;
fn main() {
    let emb = glev_embed::frozen_embedding().unwrap();
    let unk = emb.tokenizer().unk_id();
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line.unwrap()).unwrap();
        let rows: Vec<u32> = emb
            .tokenizer()
            .encode(&text)
            .into_iter()
            .filter(|p| p.id != unk)
            .filter_map(|p| p.row)
            .collect();
        println!("{}", serde_json::to_string(&rows).unwrap());
    }
}
