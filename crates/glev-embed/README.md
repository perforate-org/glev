# glev-embed

Static word embeddings for Gleaph routing: a hand-written BERT WordPiece tokenizer and an INT8
token table. A text's vector is the mean of its tokens' rows (`[UNK]` and pruned rows skipped);
question and card are compared by cosine. The hybrid route (`glev-student`, `glev-hybrid` v6)
ranks cards by `ln p_student + w · cos` and keeps the frozen router's confidence, so abstain
thresholds keep their meaning.

## Shipped artifact

`artifacts/mrl128-v4.bin` (11.4 MB, provenance in `artifacts/mrl128-v4.json`, attribution in
`NOTICE`): `sentence-transformers/static-similarity-mrl-multilingual-v1` (Apache-2.0), first 128
Matryoshka dimensions, 75,512 of 105,879 rows (Latin, kana, CJK pieces), INT8 with one scale,
plus the full 105,879-entry vocabulary (model version 1, `w = 6`, written by `glev-embed-export`);
then 2,442 rows fine-tuned so that questions land nearest their operation's card (including
reach and shortest-path cards of a wider catalog), and out-of-scope questions nearest a "none of
these" card text (`experiments/static_embed/tune_table.py --none-card --path-reach`, model
version 4, `w = 12`). Loaded and verified by
`frozen_embedding()`.

Format `GLEVEMB1` (`src/artifact.rs`): magic, version, tokenizer spec version, vocabulary and row
counts, dim, f32 scale, f32 weight, SHA-256 of the source `tokenizer.json`, the vocabulary sorted
for binary search, the INT8 table row-major, and a SHA-256 trailer. Loading checks every bound and
the checksum and returns an error; it does not panic.

```sh
M=<model dir>/0_StaticEmbedding
cargo run --release -p glev-embed --bin glev-embed-export -- --tokenizer $M/tokenizer.json \
    --safetensors $M/model.safetensors --dim 128 --weight 6 --keep scripts \
    --out target/embed/mrl128-v1.bin
cargo build --release -p glev-embed --example table_rows
python3 experiments/teacher/build_corpus.py --out target/teacher/train-input.jsonl
python3 experiments/static_embed/tune_table.py --corpus target/teacher/train-input.jsonl \
    --base target/embed/mrl128-v1.bin --weight 12 --model-version 4 --none-card --path-reach \
    --out crates/glev-embed/artifacts/mrl128-v4.bin
```

`tune_table.py` is deterministic (one thread, fixed seed) and reproduces the shipped SHA-256.

## Tokenizer parity

`src/wordpiece.rs` reproduces Hugging Face `tokenizers` for this pipeline (special tokens,
`BertNormalizer`, `BertPreTokenizer`, `WordPiece`) with the same Unicode tables
(`unicode_categories`, `unicode-normalization-alignments`). `tests/wordpiece.rs` checks the ids
of every question of the router fixture and the blind suite, every card text and 39 edge cases
against `tests/fixtures/wordpiece-ids.json`, written by
`experiments/static_embed/wordpiece_fixture.py` with `tokenizers` 0.23.3.

## Cost (PocketIC, wasm32)

First use (checksum and decode): ~0.99B instructions. Per question: WordPiece ~0.2M, question
vector ~0.25M, each uncached card ~0.54M (card vectors are cached by the SHA-256 of the card text,
up to 4,096 entries). See `crates/hybrid-probe`.
