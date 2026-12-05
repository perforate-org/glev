# glev-student

The Gleaph routing student: the frozen router's 29-feature logit plus a hashed n-gram two-tower
match between the question and each operation card,

    logit(q, c) = base · features(q, c) + pool(Q, grams(q)) · pool(C, grams(card_text(c)))

where `Q` and `C` are `buckets × dim` tables and `pool` sums the rows of the text's grams scaled by
1/sqrt(count). Grams are FNV-1a hashes of words, `^word$` trigrams and word pairs, and of CJK /
Hangul characters and character pairs (`grams.rs`); there is no tokenizer asset.

Training (`glev-student-train`) starts the feature weights from the frozen router and minimises
cross-entropy against `alpha * one_hot(expected) + (1 - alpha) * teacher`, with AdaGrad and a
seeded shuffle, so a corpus and a config always give the same artifact. Out of scope stays with
`rule_abstain` and the per-graph threshold; `glev-eval --student <bin> --calibrate` tunes the
thresholds on the dev splits the way the frozen router's were tuned.

The artifact is one binary file with a SHA-256 trailer (`artifact.rs`); `Student` implements
`glev_decide::Decider` for the same routing request as the frozen router.

See `experiments/teacher/README.md` for the corpus, teacher labels and commands.

## Shipped artifact and the hybrid route

`artifacts/student-v1.bin` (dim 16, 8,192 buckets, expected operations only, seed 7; provenance in
`artifacts/student-v1.json`) is loaded by `frozen_student()`.

On its own the student is confident on some out-of-scope questions the rule misses ("What's the
population of Paris?" against a cities graph), where the frozen router stays near uniform, so a
graph's existing abstain threshold would let them through. `frozen_hybrid()` is the production
route: the frozen router's probabilities, sorted, given to the cards in the student's order. The
top probability, which the per-graph threshold and its calibration read, is bit-for-bit the frozen
router's, so thresholds keep their meaning; the chosen card is the student's. Both models share
one feature extraction.

`glev-hybrid` v3 to v6 (v6 is the current `frozen_hybrid()`) order the cards by `ln p_student + w · cos`
instead, where `cos` is the static-embedding cosine of question and card text (`glev-embed`,
`w` fixed in its artifact: v3 used the pretrained table with `w = 6`, v4 the table fine-tuned for
routing with `w = 16`, v5 a table also trained on out-of-scope questions with `w = 12`, v6 that table also trained on
reach and shortest-path questions over a wider catalog, `w = 12`); the
confidence is still the frozen router's. v5 and v6 also abstain (`AbstainReason::OutOfScopeModel`)
when the question is nearer the "none of these" card text than every operation card by more than
`NONE_CARD_MARGIN` (0.1); callers that apply the rule and threshold themselves read this from
`Hybrid::route`. `frozen_hybrid_v2()`
keeps the student-only ranking. `glev-eval hybrid` / `hybrid-v2` score them
(`crates/glev-eval/baselines/hybrid-v6.*`, `hybrid-v2.*`; `hybrid-v3.*` to `hybrid-v5.*` are
kept as records).
