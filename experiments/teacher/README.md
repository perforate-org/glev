# Teacher labels

`label.py` asks an open-weight decision model, served locally behind a Jev-compatible endpoint, to
route each question; its distributions are the distillation targets for the Gleaph student and a
quality reference for the frozen router.

The teacher runs on the developer's machine (Hugging Face is not reachable from the cloud
containers), and its inputs are synthetic or hand-written questions only, never user data.

## Run

```sh
# 1. Serve the teacher (llama.cpp with the decision endpoint)
llama-server -hf ggml-org/Clef-GGUF:Q4_K_M --port 8080 -c 8192 -b 8192 -ub 8192

# 2. Smoke: one row, one order
python3 -I experiments/teacher/label.py --limit 1 --orders 1 \
  --input crates/glev-general-router/tests/fixtures/cases.jsonl --out target/teacher/smoke.jsonl

# 3. Measure the teacher on the fixture (evaluation only: never train on these labels)
python3 -I experiments/teacher/label.py \
  --input crates/glev-general-router/tests/fixtures/cases.jsonl --out target/teacher/fixture.jsonl

# 4. Build the training corpus (training splits only; fixture dev/test questions are dropped)
python3 -I experiments/teacher/build_corpus.py --out target/teacher/train-input.jsonl

# 5. Label it (option order did not change the teacher's top choice on the fixture, so one order)
python3 -I experiments/teacher/label.py --orders 1 \
  --input target/teacher/train-input.jsonl --out target/teacher/train-27b.jsonl

# 6. Train the student and score it with its own dev-tuned abstain thresholds
cargo run --release -p glev-student --bin glev-student-train -- \
  --corpus target/teacher/train-input.jsonl --alpha 1 --out target/student/student.bin
cargo run --release -p glev-eval -- --student target/student/student.bin --calibrate
```

The teacher is Clef 27B (`ggml-org/Clef-GGUF`, `Clef-Q4_K_M.gguf`, Apache-2.0), served by
`llama-server -c 8192 -b 8192 -ub 8192` (a 512 batch fails on long rows). On the fixture it scored
96.9% top-1 in domain against Clef-Flash's 93.8%; both chose "none of these" for only about 80% of
out-of-scope rows, so the student leaves out of scope to the versioned rule and its thresholds and
the trainer drops the teacher's abstain mass. `--alpha` mixes the one-hot expected operation with
the teacher distribution (1 = expected operation only). On this corpus every alpha below 1 made
the dev splits worse (27B reads several generated phrasings differently from their template's
expected operation), so the chosen student uses `--alpha 1`; `--teacher` stays for a cleaner corpus.

Each output line has the row index, the question, the averaged distribution over the operations
and the abstain option, whether the top choice flipped between option orders, and the input
tokens. A rerun appends only missing rows.
