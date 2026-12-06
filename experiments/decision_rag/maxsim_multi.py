#!/usr/bin/env python3
"""Does a MaxSim head trained on many languages work on languages it never saw?

Gleaph would ship one head for every language. `maxsim_head.py` trained it on MIRACL-ja's and
-fr's held-in queries (560 + 43), so its +0.09 on ja says little about other languages. This
trains the same linear head (bekko frozen, 384 -> `--dims`) on MIRACL's train split of many
languages (`miracl_train.py` output: each query with its ~10 judged passages, positives and hard
negatives) and scores it on `maxsim_head.py`'s held-out ja / fr queries over the fused top 50.

Each `--variant NAME=EXCLUDED` trains one head without the comma-separated languages, e.g.
`unseen=ja,fr` (ja and fr are zero-shot) or `all=` (every language). Append `+dev` to also train
on the eval sets' own held-in queries over their top 50, as `maxsim_head.py` did. Token vectors
of the training rows are cached under `--cache`/train, the eval sets reuse `maxsim_head.py`'s
cache. Needs numpy, torch and sentence-transformers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maxsim  # noqa: E402
import maxsim_head as mh  # noqa: E402
import run as dr  # noqa: E402


def load_train(path: Path, cache: Path, tokens: maxsim.Tokens | None) -> list[dict]:
    """Training rows with their token vectors: {"lang", "q": array, "passages": [array], "gold"}."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    texts = [t for r in rows for t in [r["query"], *r["passages"]]]
    index = cache / "index.json"
    if not (index.exists() and json.loads(index.read_text()) == {"source": str(path), "texts": len(texts)}):
        if tokens is None:
            raise SystemExit(f"{cache}: cache missing; pass --model to encode")
        cache.mkdir(parents=True, exist_ok=True)
        lengths = []
        with (cache / "tokens.f16").open("wb") as f:
            for start in range(0, len(texts), 512):
                for m in tokens.encode(texts[start : start + 512]):
                    f.write(np.ascontiguousarray(m, dtype=np.float16).tobytes())
                    lengths.append(len(m))
                tokens.cache.clear()
                print(f"train: encoded {min(start + 512, len(texts))}/{len(texts)}", file=sys.stderr, flush=True)
        np.save(cache / "offsets.npy", np.cumsum([0] + lengths))
        index.write_text(json.dumps({"source": str(path), "texts": len(texts)}))
    offsets = np.load(cache / "offsets.npy")
    flat = np.memmap(cache / "tokens.f16", dtype=np.float16, mode="r", shape=(int(offsets[-1]), 384))
    n = 0
    out = []
    for r in rows:
        arrays = [flat[offsets[k] : offsets[k + 1]] for k in range(n, n + 1 + len(r["passages"]))]
        n += 1 + len(r["passages"])
        out.append({"lang": r["lang"], "q": arrays[0], "passages": arrays[1:],
                    "gold": np.array(r["gold"], dtype=np.float32)})
    return out


def dev_rows(s: mh.Dataset) -> list[dict]:
    return [{"lang": s.name, "q": s.vectors[("q", q)], "passages": [s.vectors[("p", i)] for i in s.cands[q]],
             "gold": s.gold(q)} for q in s.train if s.gold(q).sum() > 0]


def train(rows: list[dict], dims: int, args: argparse.Namespace, seed: int):
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = torch.nn.Linear(384, dims, bias=False)
    torch.nn.init.orthogonal_(head.weight)
    log_scale = torch.nn.Parameter(torch.tensor(2.0))
    opt = torch.optim.Adam([*head.parameters(), log_scale], lr=args.lr)
    rows = list(rows)
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        total = 0.0
        for r in rows:
            q = torch.nn.functional.normalize(head(torch.from_numpy(np.asarray(r["q"], dtype=np.float32))), dim=-1)
            longest = max(len(p) for p in r["passages"])
            docs = np.zeros((len(r["passages"]), longest, 384), dtype=np.float32)
            mask = np.zeros((len(r["passages"]), longest), dtype=bool)
            for k, p in enumerate(r["passages"]):
                docs[k, : len(p)] = p
                mask[k, : len(p)] = True
            d = torch.nn.functional.normalize(head(torch.from_numpy(docs)), dim=-1)
            sims = torch.einsum("qe,pte->pqt", q, d).masked_fill(~torch.from_numpy(mask)[:, None, :], -2.0)
            scores = sims.max(dim=2).values.sum(dim=1)
            target = torch.from_numpy(r["gold"])
            logp = torch.log_softmax(scores * log_scale.exp() / len(q), dim=0)
            loss = -(logp * target).sum() / target.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"dims {dims} epoch {epoch + 1}: loss {total / len(rows):.4f} ({len(rows)} queries)", file=sys.stderr, flush=True)
    weight = head.weight.detach().numpy().T.copy()
    return lambda m: mh._normalise(np.asarray(m, dtype=np.float32) @ weight)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="eval set: name=data,emb,bm25,alpha")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="miracl_train.py output")
    parser.add_argument("--variant", action="append", required=True, help="NAME=EXCLUDED_LANGS[+dev]")
    parser.add_argument("--model", help="bekko sentence-transformers dir (not needed with full caches)")
    parser.add_argument("--cache", type=Path, required=True, help="maxsim_head.py's cache dir")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--tune", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--dims", default="64")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("maxsim_multi.json"))
    args = parser.parse_args()

    tokens = maxsim.Tokens(args.model, args.device, args.max_seq, False) if args.model else None
    sets = {}
    for spec in args.set:
        name, rest = spec.split("=", 1)
        sets[name] = mh.Dataset(name, rest, args, tokens)
    rows = load_train(args.train_jsonl, args.cache / "train", tokens)
    del tokens
    langs = sorted({r["lang"] for r in rows})
    print(f"training rows: {len(rows)} in {', '.join(langs)}", file=sys.stderr, flush=True)

    mean = lambda xs: sum(xs) / len(xs)
    results = []
    print("held-out nDCG@10 over the fused top 50, beta picked on tuning queries\n")
    print("| head | dims | trained on (queries) | dataset | in training | cc | MaxSim | cc + MaxSim (beta) | vs cc |")
    print("|---|---:|---|---|---|---:|---:|---|---|")
    for variant in args.variant:
        name, spec = variant.split("=", 1)
        dev = spec.endswith("+dev")
        excluded = {x for x in spec.removesuffix("+dev").split(",") if x}
        chosen = [r for r in rows if r["lang"] not in excluded]
        if dev:
            chosen += [r for s in sets.values() for r in dev_rows(s)]
        for dims in (int(d) for d in args.dims.split(",")):
            project = train(chosen, dims, args, args.train_seed)
            for s in sets.values():
                tuned, held, _ = mh.evaluate(s, project, 0)
                best = max((f"beta={b}" for b in maxsim.BETAS), key=lambda n: mean(tuned[n]))
                d, lo, hi = dr.bootstrap(held[best], held["cc"])
                seen = "no" if s.name in excluded else ("yes (+dev)" if dev else "train split")
                print(f"| {name} | {dims} | {len(langs) - len(excluded & set(langs))} langs ({len(chosen)}) | {s.name} | {seen} | "
                      f"{mean(held['cc']):.3f} | {mean(held['maxsim']):.3f} | {mean(held[best]):.3f} ({best[5:]}) | "
                      f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] |", flush=True)
                results.append({"head": name, "dims": dims, "dataset": s.name, "excluded": sorted(excluded), "dev": dev,
                                "cc": mean(held["cc"]), "maxsim": mean(held["maxsim"]), "picked": best,
                                "mixed": mean(held[best]), "delta": [d, lo, hi]})
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
