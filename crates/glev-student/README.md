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
