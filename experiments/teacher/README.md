# Teacher labels

`label.py` asks an open-weight decision model, served locally behind a Jev-compatible endpoint, to
route each question; its distributions are the distillation targets for the Gleaph student and a
quality reference for the frozen router.

The teacher runs on the developer's machine (Hugging Face is not reachable from the cloud
containers), and its inputs are synthetic or hand-written questions only, never user data.

## Run

```sh
# 1. Serve the teacher (llama.cpp with the decision endpoint; JEV-9B is Apache-2.0)
llama-server -hf <JEV-9B GGUF repo>:Q4_K_M --port 8080 -c 8192

# 2. Smoke: one row, one order
python3 -I experiments/teacher/label.py --limit 1 --orders 1 \
  --input crates/glev-general-router/tests/fixtures/cases.jsonl --out target/teacher/smoke.jsonl

# 3. Measure the teacher on the fixture (evaluation only: never train on these labels)
python3 -I experiments/teacher/label.py \
  --input crates/glev-general-router/tests/fixtures/cases.jsonl --out target/teacher/fixture.jsonl

# 4. Label the training corpora
(cd experiments/general_routing && python3 generate.py --seed 7 --out data/examples.jsonl \
  && python3 paraphrase_train.py --seed 7)
python3 -I experiments/teacher/label.py --input experiments/general_routing/data/examples.jsonl \
  --out target/teacher/synthetic.jsonl
python3 -I experiments/teacher/label.py --input experiments/general_routing/data/real_style_train.jsonl \
  --out target/teacher/paraphrase.jsonl
```

Each output line has the row index, the question, the averaged distribution over the operations
and the abstain option, whether the top choice flipped between option orders, and the input
tokens. A rerun appends only missing rows.
