# Static word embeddings as a routing signal (offline probe, 2026-12-05)

Question: do pretrained static (per-token) embeddings fix the blind-suite errors that come from
wordings absent from the training data ("lookalikes", "along the lines of", "好きな人に合う")?
Synthetic data (paraphrase pairs, card-text paraphrases) did not.

Method (`embed_eval.py`): question and each card text (`RoutingContext::operation_text`) are the
mean of their token rows; score = cosine. Combined with the shipped student's distribution as
argmax of `log p + w·cos` (softmax of it has the same argmax). w is the smallest grid value with the
best pooled/dev top-1 (`dev`, `real_dev`, blind/dev included); nothing is trained, no labels are
used beyond picking w. Abstention is unchanged (it stays the frozen router's confidence).
The `glev-eval hybrid --rows` distribution cannot be used for this: its top entry is the router's
confidence and the rest is a near-uniform remainder, so `--rows` of the student artifact are used
(same top-1 as the hybrid on all 1,424 rows).

Models (not committed; `target/embed/models`):

| model | license | vocab × dim | tokenizer |
| --- | --- | --- | --- |
| sentence-transformers/static-similarity-mrl-multilingual-v1 (`mrl`) | Apache-2.0 | 105,879 × 1024 (MRL) | WordPiece, bert-base-multilingual-uncased |
| hotchpotch/static-embedding-japanese (`ja`) | MIT | 32,768 × 1024 (MRL) | Unigram 32k (Nmt, NFKC, lowercase, Metaspace) |
| minishlab/potion-multilingual-128M (`potion`) | MIT | 500,353 × 256 | Unigram, bge-m3 |

```sh
cargo build --release -p glev-eval
./target/release/glev-eval student:crates/glev-student/artifacts/student-v1.bin --rows > target/embed/student.rows.jsonl
python -I experiments/static_embed/embed_eval.py --rows target/embed/student.rows.jsonl \
    --model ja=target/embed/models/static-embedding-japanese --dims 256,128 --quant int8-global
```

## Results (top-1, in-domain rows; diff vs shipped hybrid, paired bootstrap 95% CI within suite, exact McNemar)

| setting | w | pooled/dev | pooled/test | blind/test | wild | knowledge/test | movie/test | gate/real_test |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| shipped hybrid | – | 84.3 | 93.4 | 92.8 | 87.5 | 95.5 | 80.0 | 94.4 |
| ja@256 | 4 | 87.3 | 95.4 (+2.0 [+0.7, +3.3], p=0.003) | 96.0 (+3.3 [+1.6, +5.1], p<0.001) | 87.5 | 95.5 | 90.0 | 91.7 (−1 row) |
| ja@128 | 3 | 87.9 | 95.0 (+1.6 [+0.6, +2.7], p=0.007) | 95.3 (+2.6 [+1.2, +4.2], p=0.001) | 87.5 | 100 | 80.0 | 91.7 (−1 row) |
| ja@64 | 4 | 84.9 | 94.7 (+1.3 [+0.1, +2.4], p=0.05) | 94.6 (+1.9) | 90.0 | 95.5 | 90.0 | 91.7 |
| mrl@256 | 4 | 86.8 | 94.5 (+1.1 [+0.3, +2.0], p=0.02) | 93.9 (+1.2) | 88.8 | 100 | 90.0 | 94.4 |
| mrl@128 | 6 | 86.8 | 95.1 (+1.7 [+0.7, +2.9], p=0.004) | 94.6 (+1.9 [+0.7, +3.3], p=0.008) | 88.8 | 100 | 100 | 94.4 |
| mrl@64 | 5 | 86.2 | 94.8 (+1.4 [+0.4, +2.4], p=0.01) | 94.4 (+1.6) | 90.0 | 95.5 | 90.0 | 94.4 |
| potion@256 | 3 | 85.6 | 94.3 (+0.9 [+0.1, +1.7], p=0.07) | 93.9 (+1.2) | 87.5 | 100 | 80.0 | 94.4 |
| potion@64 | 0 | 84.3 | = | = | = | = | = | = |

Full tables: `target/embed/report-student.md` (all dims incl. 1024), variants `target/embed/v-*.md`.

- Embedding alone is far below the hybrid (pooled/test 57–78%); it only helps as a tie-breaker.
- int8 (one absmax scale for the table, or per row) changes nothing measurable at 128/256 dims.
- Restricting `mrl` to Latin/kana/CJK pieces (75,512 of 105,879 rows) changes nothing. Pruning
  `ja` to its 16k/8k most probable Unigram pieces loses the whole gain: keep its full 32k table.
- Gains on blind/test lose no row (0 lost / 5–14 gained); they come from a few templates
  ("XにもYにも登場するZ", "If I liked X, what other … would suit me?", "閲覧者…で…を検索").
  Blind rows of one template across domains are not independent, so the intervals are optimistic.
- The named failures mostly remain: "Find lookalikes of …" is fixed by none; "along the lines of"
  is fixed for trials and repositories, not albums/recipes; "…が好きな人に合う…" only partly.
- `ja` loses one gate row ("Which urban cities are from before 2005?"); `mrl` loses none.

## Cost

Table (int8, plus one f32 scale): `ja` 32,768 × 256 = 8.0 MiB (× 128 = 4.0 MiB); `mrl` pruned
75,512 × 128 = 9.2 MiB (× 256 = 18.4 MiB; full vocab 12.9 / 25.9 MiB); `potion` 500k × 256 =
122 MiB (no).

Tokenizer, measured with `crates/tokenizer-probe` (stock `tokenizers` 0.22, PocketIC 15) on its six
samples: `ja` 3.4–5.9M instructions per question (load 0.60B), `mrl` 1.8–4.7M (load 0.83B). The
embedding arithmetic is small: ~20 tokens × 256 int8 adds + 6 cards × 256 multiply-adds ≈ 10k
element operations, well under 0.1M wasm instructions. Card vectors must be cached per context
(a card is ~30–60 tokens; tokenizing six per question would cost ~20–35M). So ≈ 2–6M per question,
dominated by the stock tokenizer; a hand-written WordPiece for `mrl` should be much cheaper (not
measured).

## Implemented (`glev-hybrid` v3)

`mrl@128`, `w = 6`, scripts-pruned rows, INT8 with one scale is shipped in `crates/glev-embed`
and used by `glev_student::frozen_hybrid()`. Its top-1 equals this script's
(`--dims 128 --quant int8-global --keep scripts`) on all 1,424 scored rows (smallest margin
between the first two scores 0.0048), and `glev-eval --compare hybrid-v2 hybrid` reproduces the
table above. `wordpiece_fixture.py` writes the tokenizer parity fixture.
