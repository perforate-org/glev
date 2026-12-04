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
