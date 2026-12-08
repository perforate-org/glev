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

## Implemented (`glev-hybrid` v3, superseded by v4 below)

`mrl@128`, `w = 6`, scripts-pruned rows, INT8 with one scale is shipped in `crates/glev-embed`
and used by `glev_student::frozen_hybrid()`. Its top-1 equals this script's
(`--dims 128 --quant int8-global --keep scripts`) on all 1,424 scored rows (smallest margin
between the first two scores 0.0048), and `glev-eval --compare hybrid-v2 hybrid` reproduces the
table above. `wordpiece_fixture.py` writes the tokenizer parity fixture.

## Fine-tuned table (`glev-hybrid` v4, 2026-12-05, superseded by v5 below)

The pretrained table knows that "resembling" is close to "similar", but not which wordings select
which operation card: on blind/dev, 20 of the 34 `similar` errors of v3 already had the expected
card first by cosine (the student's log-probability outweighed `6·cos`), while `search` errors
had it second or third by cosine too. `tune_table.py` trains the table rows themselves: for each
training question, softmax over the context's cards of `20·cos(question, card)`, cross-entropy on
the expected card (one epoch, Adam lr 0.3). Only rows of words in the training texts move (1,436
of 75,512), so a wording learned on the five training domains carries to unseen domains and card
texts through the rows it shares, which hashed n-grams cannot do.

Data: the student's corpus plus `style_templates.json`, 710 templates (six operations × EN/JA,
about 60 each) written for this by an LLM shown only the six operation definitions, never the
fixture or the blind suite, with register, synonyms and structure varied on purpose. Before any
measurement, the 10 templates whose wording overlaps known blind failures ("lookalikes", "along
the lines of", "in the vein of", "reminiscent of", "same vibe", "fans of", "好きな人", "好きなら",
"合う") were removed, so the blind numbers below do not credit leaked wordings. Even-numbered
templates train (3 fillings over the training domains); odd-numbered ones are a style-held-out
set used only to choose `w` (8 → 94.1, 16 → 95.9, 24 → 96.0, 40 → 95.7; v3 scores 87.3).

Paired against v3 (same student, same confidence, so abstention is unchanged), exact McNemar:

| slice | n | v3 | v4 | lost / gained | p |
| --- | --: | --: | --: | --: | --: |
| pooled/dev | 516 | 86.8 | 89.0 | 9 / 21 | 0.04 |
| pooled/test | 673 | 95.0 | 96.7 | 4 / 16 | 0.01 |
| blind/dev | 412 | 85.0 | 86.9 | 8 / 16 | 0.15 |
| blind/test | 429 | 94.4 | 97.9 | 1 / 16 | <0.001 |
| wild | 80 | 88.8 | 86.2 | 2 / 0 | 0.5 |
| knowledge/test | 22 | 100 | 95.5 | 1 / 0 | 1 |

- Seeds 7, 11, 13 of the same recipe give pooled/test 96.3–96.7 and blind/test 97.2–97.9.
- Named failures: "along the lines of" 6/10 → 10/10, "…が好きな人に合う…" 2/11 → 3/11,
  "Find lookalikes of" 0/12 → 1/12. In a trial with the 10 removed templates kept (not shipped,
  since it would leak into the blind suite), "lookalikes" went to 8/12 and "好きな人に合う" to
  11/11: a word is learned only if some training question contains it, so coverage of the
  training wordings is what remains to grow.
- The three wild/knowledge rows lost are fixed-depth citation questions ("…を3階層まで辿って")
  now sent to the variable-length reach card of the same catalog.
- Without the style templates (the student's corpus alone) the gain is small: pooled/test 95.3,
  blind/dev 86.4.
- Cost: the table keeps its shape, scale and format, so the canister cost is unchanged.

## More wordings and a "none of these" card (`glev-hybrid` v5, 2026-12-05, superseded by v6 below)

Two changes on top of v4, trained in one run of `tune_table.py --none-card`:

- **More wordings.** Three more LLM writers, each given only the six operation definitions and a
  persona (everyday users; professionals; terse queries and non-native speakers), added 1,440
  templates to `style_templates.json` (2,150 in all). Unlike the first writer, they were given no
  example synonyms; some of them wrote "lookalikes" and "along the lines of" on their own.
- **A none card.** `oos_templates.json` holds 300 out-of-scope templates (EN/JA) about the
  catalog's own items, from a fifth writer told only what the six operations can do. Every training
  question is also scored against `NONE_CARD_TEXT`; out-of-scope ones must land nearest it. At
  query time the hybrid abstains (`AbstainReason::OutOfScopeModel`) when the none card's cosine
  beats every operation card's by more than `NONE_CARD_MARGIN = 0.1`.

New evaluation: `crates/glev-eval/suites/oos-probe-v1.jsonl` (`experiments/general_routing/oos_probe.py`).
The blind suite's near out-of-scope templates all contain a word of the rule's cue list, so the
rule abstains on all of them. The probe has 24 hand-written templates with none of the cue words
(popularity, stock, edits, merges, opinions, exports, chit-chat), filled over the blind domains:
`probe_dev` (dev domains, even templates, 84 rows) and `probe_test` (test domains, odd templates,
84 rows). Its templates were written before v5 and not shown to any writer.

w = 12 is the best pooled/dev top-1 of 8, 12, 16 (94.0, 95.7, 95.5 with the new table before the
none card). The margin 0.1 is the largest probe_dev abstention with at most 1.5 pt more in-scope
abstention on pooled/dev (margins 0.1 / 0.05 / 0: probe_dev 85.7 / 90.5 / 94.0, extra in-scope
abstention 1.3 / 1.7 / 3.0 pt).

Paired against v4 (exact McNemar; top-1 is the ranking, abstention aside):

| slice | n | v4 | v5 | lost / gained | p |
| --- | --: | --: | --: | --: | --: |
| pooled/dev | 516 | 88.8 | 96.3 | 2 / 41 | <0.001 |
| pooled/test | 673 | 96.6 | 97.0 | 1 / 4 | 0.38 |
| blind/dev | 412 | 86.9 | 96.8 | 0 / 41 | <0.001 |
| blind/test | 429 | 97.9 | 98.4 | 0 / 2 | 0.5 |

Out-of-scope abstention (rule, threshold or none card), and in-scope questions abstained on:

| | v4 | v5 |
| --- | --: | --: |
| probe_dev | 72.6% | 85.7% |
| probe_test | 77.4% | 88.1% |
| in-scope abstained, pooled/dev | 5.3% | 6.6% |
| in-scope abstained, pooled/test | 5.6% | 5.9% |
| out-of-scope abstained, pooled/test (fixture and blind) | 98.4% | 100% |

- Named failures: "Find lookalikes of" 0/12 in v3 → 8/12, "along the lines of" 10/10,
  "…が好きな人に合う…" 11/11. "lookalikes", "along the lines of" and 「好きな人」 now appear in the training
  wordings (written unprompted), so those rows no longer test unseen wordings; blind/test, whose
  templates no writer saw, moved 97.9 → 98.4.
- The none card also helps ranking: the movie rows v4-with-more-wordings lost (2 of 10 on
  movie/test) come back.
- Cost: one more card vector per context (cached like the others); the table format is unchanged.

## Reach and shortest-path questions (`glev-hybrid` v6, 2026-12-05)

The knowledge catalog (wild and knowledge suites) has two reach cards over different relationships
(CITES, RELATED_TO) and a shortest-path card; every training catalog had one reach card and no path
card. v5 sent "follow citations two levels" to the RELATED_TO reach card and shortest-path
questions elsewhere. `path_reach_templates.json` holds 120 reach and 120 shortest-path templates
(EN/JA) from LLM writers shown only the two operation definitions, with placeholders for the item,
relationship, its plain word and the hop count. `tune_table.py --path-reach` fills the even ones
over each training domain's catalog plus a second reach card over another relationship and a
shortest-path card (`extended_context`); a reach question names one of the two relationships at
random and targets that card. Everything else is v5's recipe (`w = 12`, margin 0.1, seed 7).

Paired against v5 (exact McNemar; top-1 is the ranking, abstention aside):

| slice | n | v5 | v6 | lost / gained | p |
| --- | --: | --: | --: | --: | --: |
| wild | 80 | 86.2 | 95.0 | 0 / 7 | 0.016 |
| pooled/test | 673 | 97.0 | 97.8 | 2 / 7 | 0.18 |
| pooled/dev | 516 | 96.3 | 94.4 | 13 / 3 | 0.021 |
| blind/dev | 412 | 96.8 | 94.2 | 12 / 1 | 0.003 |
| blind/test | 429 | 98.4 | 98.1 | 1 / 0 | 1 |

- Gained: all five shortest-path wild questions and both "引用を N 段たどる" questions; one
  knowledge/dev shortest-path question. Lost: one knowledge/dev citation-reach question ("no
  deeper than…").
- The blind/dev loss is mostly seed noise in v5's favour. Over seeds 7, 11 and 13, v5's recipe gives
  blind/dev 96.8 / 94.4 / 95.9 and pooled/test 97.0 / 96.4 / 96.6; v6's gives 94.2 / 94.9 / 94.4
  and 97.8 / 97.5 / 97.9 (wild 95.0 / 95.0 / 93.8 against 86.2 every time). The rows v6 loses on
  every seed are short Japanese ones ("Xが好きな人に合うrecipes", "Xがテーマのtrials") that now go
  to the access card; fewer path fills (1 instead of 3) did not change this.
- Abstention is unchanged in effect: in-scope abstained 2.5% → 2.2% over all in-scope rows,
  probe_dev 85.7 → 83.3, probe_test 88.1 → 88.1.

Tried and not used: 600 more out-of-scope templates (four more writers). probe_dev / probe_test
abstention rose to 97.6 / 95.2, but in-scope abstention doubled (2.5% → 5.5%; real Japanese
questions such as "本文に X を含む文書" and "X を全文から拾いたい" up to 22%). Raising the margin to
0.2, filling the new templates once, or dropping those that share catalog words (検索, 本文, read,
search, …) brought it down only to 3.4–5.1%. Cue-free out-of-scope questions that still pass
(about 12%) are left to the rule list and the threshold.

## Minimal pairs for the none card (2026-12-08, not shipped)

The +600 out-of-scope templates above failed because they share catalog words with in-scope
questions, so the table learned the words as out-of-scope cues. `twin_templates.json` pairs each
out-of-scope request with an in-scope twin that reuses its words, so that only the request type
differs: 360 pairs (EN/JA) from three LLM writers given only the six operation definitions
(personas: everyday users, professionals, terse queries and non-native speakers), plus 80 pairs
from a fourth writer about ordering. The first round taught "〜順に並べて" as an out-of-scope cue
(the writers' twins never asked for an order), and in-scope questions that ask for results by
relevance or similarity ("類似度で並べて", "続編を順番に") abstained on the dev splits; the fourth
writer was told what each operation returns and wrote twins ordered by it and out-of-scope
requests ordered by what the catalog does not hold (price, popularity). Japanese pairs are filled
with Japanese nouns (`paraphrase_train.JA_NOUNS`). `tune_table.py --twins` trains on the even
pairs (three fillings); `none_eval.py` prints the none card's abstention per margin, without the
rule and the threshold, over in-scope dev (fixture and blind dev, held-out style, path/reach and
twin templates), out-of-scope dev (probe_dev, held-out out-of-scope and twin templates) and the
test sets.

The margin is chosen on dev: the largest out-of-scope abstention whose in-scope dev abstention
stays at or below v6's at 0.1 (0.43%), which gives 0.2. None card alone, mean of seeds 7, 11, 13:

| | v6 (margin 0.1) | twins (margin 0.2) |
| --- | --: | --: |
| in-scope dev (7,349–7,549) | 0.43% | 0.37% |
| in-scope real_dev (36) | 0.0% | 0.0% |
| out-of-scope dev, held-out templates and probe_dev | 35.3% | 44.9% |
| probe_dev (84) | 63.5% | 74.6% |
| in-scope test (697) | 0.4% | 0.5% |
| in-scope real_test and wild (140) | 0.2% | 2.1% |
| probe_test (84) | 63.5% | 67.9% |

In the production route (with the rule and the per-graph threshold): probe_dev 83.3 → 93.2,
but probe_test 88.1 → 86.5 (the questions the none card newly catches are mostly ones the
threshold already caught), in-scope questions abstained 0.7% → 1.0%, pooled/test top-1 97.8 →
97.4. The real test rows that now abstain are Japanese questions in unseen domains
("プライバシーが争点になった判例を全文から拾いたい。", "Platform が読めて、GraphRAG retrieval
に似ている文書を返して。"). Not shipped: the dev gain does not carry to the unseen probe
templates. The minimal pairs are kept for a later abstain model; the none card on a static
embedding appears to be near its limit for cue-free out-of-scope questions.
