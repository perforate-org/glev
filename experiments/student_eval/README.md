# Student evaluation: pooled, threshold-free and paired

Follow-up to the 27B teacher experiment (`experiments/teacher/README.md`): the per-slice tables
of `glev-eval` rest on 4-8 out-of-scope (OOS) rows per slice, where a 95% Wilson interval spans
most of [0, 1], and `--calibrate` tunes and scores a threshold on the same dev slice. These tools
read `glev-eval --rows` (one JSON line per scored question: the ranked distribution and the rule's
abstention) and compare models on the pooled dev splits (`dev`, `real_dev`: 117 in-domain, 24
OOS) and pooled test splits (`test`, `real_test`, `wild`: 268 in-domain, 60 OOS).

- `compare.py`: top-1 with Wilson intervals, AURC and OOS AUROC (threshold-free), the balanced
  abstain score at one pooled threshold (5-fold cross-fitted on dev, tuned on dev for test), and
  paired bootstrap / exact McNemar comparisons against a baseline. Several files per model are
  seeds of one setting.
- `abstain.py`: alternative abstain scores (margin, entropy, student confidence, agreement) and a
  logistic deferral head over them, against the production score (the frozen router's top
  probability, which `frozen_hybrid` keeps).

```sh
cargo build --release -p glev-eval -p glev-student
./target/release/glev-eval --rows > target/p0/frozen.rows.jsonl
./target/release/glev-eval --student crates/glev-student/artifacts/student-v1.bin --rows > target/p0/student-v1.rows.jsonl
python3 -I experiments/student_eval/compare.py frozen=target/p0/frozen.rows.jsonl \
    student=target/p0/student-v1.rows.jsonl --baseline frozen
python3 -I experiments/student_eval/abstain.py --frozen target/p0/frozen.rows.jsonl \
    --student target/p0/student-v1.rows.jsonl
```

## Findings (2026-12-04; dim 16, 8,192 buckets, 12 epochs, seeds 1-3 unless noted)

Pooled test, threshold tuned on pooled dev:

| model | top-1 | AURC | OOS AUROC | balanced |
| --- | ---: | ---: | ---: | ---: |
| frozen router | 86.2 | 0.0152 | 0.948 | 94.0 |
| hybrid (shipped: student ranking, frozen confidence) | 94.4 | 0.0131 | 0.948 | 94.0 |
| student, expected operations only (alpha 1) | 93.7 | 0.0111 | 0.940 | 89.3 |
| student, 27B teacher mixed (alpha 0.7) | 86.3 | 0.0172 | 0.949 | 91.6 |
| student, label smoothing 0.1 (uniform "teacher", alpha 0.9) | 83.5 | 0.0233 | 0.950 | 94.0 |
| student, teacher sharpened T=0.25 (alpha 0.7) | 92.5 | 0.0136 | 0.935 | 89.5 |
| student, alpha 1, paraphrase style v2 | 91.3 | 0.0174 | 0.942 | 89.3 |

1. **The teacher's tail is not what hurts; any target entropy is.** Uniform label smoothing at
   epsilon 0.1 costs more top-1 (dev 93.7 → 81.5) than mixing 30% of the teacher (→ 85.8), and a
   sharpened teacher costs least (→ 90.9). The teacher puts a median 0.98 of its card mass on the
   expected operation, so its distribution carries little beyond the label, and any softening
   caps the margins the student needs to overrule the frozen feature logit it starts from: the
   softened students fall back to the frozen router's test top-1 (≈86).
2. **The hybrid's abstain score is the right one.** The student's own confidence separates OOS
   worse (test AUROC 0.936-0.940 vs 0.948). No alternative score beats the frozen top
   probability; a logistic deferral head over eight scores, trained on the 24 dev OOS rows, gains
   +0.008 test AUROC (95% CI −0.002 to +0.022) and loses on cross-fitted dev. Not adopted.
3. **Template audit.** The teacher's disagreements exposed a generator defect: `paraphrase_train.py`
   chose the template by `index % 4` and the language by `index % 2`, so English rows only ever
   used templates 0 and 2 and Japanese rows 1 and 3, and Japanese questions carried English plural
   nouns. `--style v2` (and `build_corpus.py --paraphrase-style v2`) cycles every template in both
   languages, uses Japanese nouns and adds templates with an explicit similarity / read-access
   cue, keeping every v1 template because the fixture's real questions use the same wordings
   ("Beacon に近いプロジェクト"). It did not move accuracy (dev top-1 −1.4, 95% CI −4.2 to +1.7);
   the per-row changes are spread over unrelated families, i.e. seed-level variance. The default
   stays v1, which reproduces `data/real_style_train.jsonl` byte for byte.
4. **The dev slices cannot rank close settings.** With 24 pooled dev OOS rows the OOS-abstain
   interval is about ±15 points; compare settings on pooled AURC / AUROC with paired intervals.

Not run: generating new questions with the teacher (Clef is a decision model: it scores options,
it does not write text) and a cascade to the 27B model (it does not fit the canister).

## Removing the ambiguous templates (`--paraphrase-style v3`, 2026-12-08)

`--style v2` added explicit-cue templates but kept the three v1 templates the 27B teacher read
differently. In its labels of the v1 corpus (2,803 rows), 81 of the 88 disagreements with the
expected operation came from them: "{team} wants {items} covering {topic}." (55 rows, read as
plain search), "{topic}を{team}が読めるか" (a yes/no question about a topic, read as search) and
"What {items} are close to {item}?" (read as pathway reach for genes). `--style v3` is v2 without
those three. The others were "{item}っぽい{items}" with English nouns (v2 already uses Japanese
nouns), five hand-written movie rows and two single rows.

`build_corpus.py --style-templates` also adds the training (even) parity of
`style_templates.json` and `path_reach_templates.json` to the corpus, as the embedding table is
trained on them (`experiments/static_embed/templates.py` fills both). `glev-eval
hybrid-full:<student.bin>` scores the production route (v6: embedding, none card, the frozen
router's confidence) with another student. The recipe reproduces the shipped student and table
bit for bit from `--paraphrase-style v1`.

Top-1, mean of seeds 7, 11 and 13 (the table's seed is 7 unless noted):

| setting | pooled/dev | blind/dev | knowledge/dev | pooled/test |
| --- | --: | --: | --: | --: |
| student alone (`hybrid:`), v1 corpus | 82.7 | 79.7 | 75.4 | 93.4 |
| student alone, v3 corpus | 85.8 | 84.2 | 68.1 | 92.7 |
| production route, shipped student and table (seed 7 only) | 94.5 | 94.2 | 82.6 | 97.8 |
| production route, v3 student | 94.7 | 94.5 | 82.6 | 97.6 |
| production route, v3 student + style templates | 95.1 | 95.1 | 84.1 | 97.6 |
| production route, shipped student, table seeds 7/11/13 (v1 corpus) | 94.8 | 94.5 | 84.1 | 97.8 |
| production route, shipped student, table seeds 7/11/13 on the v3 corpus | 95.9 | 95.7 | 85.5 | 98.0 |

- The fix helps the student on its own (+3 pooled/dev, +4.5 blind/dev), but in the production
  route the embedding (`w = 12`) decides almost every row the student got wrong, and the gain
  disappears. A v3 student adds nothing on top of the shipped table.
- Retraining the table on the v3 corpus is the best setting: against the v1 table over the same
  three seeds (`compare.py`), pooled dev top-1 +1.0 (95% CI +0.3 to +1.8, McNemar p = 0.18),
  pooled test +0.2 (−0.0 to +0.4, p = 0.13). It also changes the none card: probe_dev
  abstention 84.1 → 78.2 (seed values 83.3 / 81.0 / 88.1 vs 75.0 / 83.3 / 76.2, 84 rows),
  probe_test 88.5 → 89.3.
- Adding the style templates to the student's corpus helps dev a little and costs test slices
  (gate/real_test 97.2 → 91.7 on two of three seeds, knowledge/test −5 to −14).
- The student does not affect abstention: the confidence is the frozen router's and the none
  card is the table's, so retraining the student cannot reach cue-free out-of-scope questions.

Not shipped: the gains are within seed noise on the test splits and the v3 table loses
probe_dev abstention. The shipped student and table stay; v3 is the corpus to build from when
either is retrained for another reason.

## A harder out-of-scope probe and a learned abstain head (2026-12-08, not shipped)

`suites/oos-probe-v2.jsonl` (`oos_probe.py --version v2`): 120 cue-free out-of-scope templates
(60 English and their Japanese counterparts, from an LLM writer shown only the six operation
descriptions and the rule's cue list to avoid), filled over the blind domains; template i of both
languages goes to the same split (`probe2_dev` on the dev domains, `probe2_test` on the test
domains, 240 rows each). It is much harder than v1's 24 templates: the production route abstains
on 61.2% / 66.7% (v1: 83.3% / 88.1%), the frozen router alone on 33.8% / 33.3%.

`abstain_head.py` trains a logistic head over the route's signals (`glev-student` example
`abstain_features`: the frozen router's confidence and margin, the student's top probability and
margin, the embedding's best card cosine, its gap and the none card's margin, the rule's cue
score, whether the chosen card's required parameters can be filled from the question, length) on
rows neither model saw (held-out style, path/reach and out-of-scope templates, all twin pairs),
and replaces the none card with it (rule and per-graph threshold kept). The slot features get
weights near zero. At the same in-scope cost it is no better than moving the none card's margin:

| policy | in-scope abstained, dev / test | probe2_dev | probe2_test | probe_test |
| --- | --: | --: | --: | --: |
| v6 (margin 0.1) | 5.5 / 5.6 | 61.2 | 66.7 | 88.1 |
| v6, margin 0.05 | 6.4 / 5.9 | 66.2 | 73.8 | 90.5 |
| v6, margin 0 | 7.2 / 6.6 | 70.4 | 77.5 | 90.5 |
| v6, margin −0.05 | 8.5 / 7.9 | 74.2 | 83.3 | 94.0 |
| head, p > 0.97 (chosen on dev) | 5.3 / 5.9 | 63.8 | 71.2 | 89.3 |
| head, p > 0.95 | 5.7 / 7.2 | 69.2 | 80.4 | 89.3 |
| head, p > 0.9 | 9.1 / 10.3 | 76.7 | 89.2 | 90.5 |

(In-scope abstention includes the per-graph threshold, which is most of the 5.5%.) Every signal
comes from bag-of-words models, so they share one trade-off curve; a better curve needs a new
signal that reads word order (a contextual encoder), not another combination of these.

## A contextual encoder for out-of-scope (bekko, 2026-12-08, not shipped)

`bekko_oos.py` embeds every question and card text with bekko-embedding-v1-a8m (the INT8 pack
Gleaph runs in-canister, `glev-infer` `embed_texts`) and trains the same kind of logistic head on
the same rows as `abstain_head.py`, with the regularization and threshold chosen on dev under
the production route's in-scope abstention:

| features | in-scope abstained, dev / test | probe_dev | probe2_dev | probe_test | probe2_test |
| --- | --: | --: | --: | --: | --: |
| v6 | 5.5 / 5.6 | 83.3 | 61.2 | 88.1 | 66.7 |
| v6, none margin −0.03 (for reference) | 7.9 / 7.6 | – | 73.8 | 94.0 | 81.2 |
| bekko vector (384) + card / none cosines | 5.5 / 7.3 | 89.3 | 60.4 | 85.7 | 59.6 |
| bekko vector + cosines + route signals | 5.5 / 6.9 | 95.2 | 69.6 | 89.3 | 77.9 |
| bekko cosines + route signals | 5.5 / 7.5 | 89.3 | 71.2 | 90.5 | 82.1 |

Embedding 13,180 texts takes 17 s on four cores. The contextual signals land on the same trade-off
curve as moving the static none card's margin (compare in-scope test abstention with
probe2_test): what the test domains lose in in-scope coverage buys the same out-of-scope
abstention whichever signal is used. The 384-d vector alone is worse (the strongest
regularization wins, so it mostly learns the five training domains). With training data drawn
only from the five training catalogs, the encoder is not the limit; out-of-scope detection on
unseen catalogs is a choice of operating point (the none card's margin) rather than a model to
add.
