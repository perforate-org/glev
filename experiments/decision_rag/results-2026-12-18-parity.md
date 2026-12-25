# Parity: Oleaph's judge against run.py's judge-flat (2026-12-18)

Oleaph's judge (`oleaph-judge`, oleaph PR #329) is run.py's `judge-flat` written in Rust for an
Oleaph DB node: the same prompts, 25 passages per request, passages cut to 160 characters after
`(title) `, and a final `choice` over the best 20. Does it order the same candidates as run.py
does, given the same judge?

## Setup

- Input: `export_flat.py` on MIRACL-ja pages, the 200 questions of E1 (seed 20261205): each
  question's RRF top 50 as judge-flat reads them, with every relevant passage's grade. The top 10
  of all 200 lists equal E1's `rrf` rows.
- Judge: Clef-Flash Q4_K_M (sha256 `eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e`)
  on llama.cpp b12774 (CUDA 12.8), `-c 16384 -b 16384 -ub 16384`, one rented A6000, reached from
  a Mac through an ssh tunnel; the same build and flags as E1. Every request fresh, no cache.
- Oleaph's `parity` example (`cargo run --release -p oleaph-judge --example parity`). It counts
  gain as 2^g − 1 where run.py counts g; MIRACL-ja's grades are 0 or 1, so the two agree.
- GPU time about 66 minutes, about $0.47.

## Results

| | nDCG@10 searched (RRF order) | nDCG@10 judged | failed | s/question |
|---|---:|---:|---:|---:|
| run.py judge-flat (E1) | 0.519 | 0.725 | – | 4.4 |
| oleaph 708aa63 | 0.519 | 0.718 | 0 / 200 | 4.3 |
| oleaph 97526df | 0.519 | 0.725 | 0 / 200 | 5.0 |

708aa63 serialized a request's questions through serde_json's default map, which sorts its
keys: the judge read them as c1, c10, …, c19, c2, c20, … where run.py writes c1 … c25. Clef reads
all questions of a request together, and its answers depend on their order: the same 25
passages asked in the two orders moved a passage's probability by up to 0.19 (6 questions
checked), while the same request sent twice returned identical probabilities. 97526df writes the
questions and the choice's options in numeric order and matches run.py.

As a check on the server, run.py's judge-flat rerun without its cache on the same instance gave
E1's top 10 on all 64 questions it reached before it was stopped.

Not measured: MLDR. run.py judges MLDR by page (`--level page`, several passages per page,
300 characters), which Oleaph's judge (160 characters per passage) does not read, and
`export_flat.py` exports passage-level runs only.

## Conclusion

Oleaph's judge reproduces judge-flat: 0.519 → 0.725 nDCG@10 on MIRACL-ja at 3 requests per
question. The order of a request's questions is part of what the judge reads and is worth a
test wherever requests are built.
