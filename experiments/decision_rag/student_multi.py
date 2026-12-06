#!/usr/bin/env python3
"""One student for every language: does a set reranker trained on several datasets hold up on
datasets it never saw?

Gleaph would ship one reranker, not one per language. This trains `student.py`'s model on the
training queries of the `--train` datasets together and scores it on the held-out 100 queries of
every `--eval` dataset, next to each dataset's own pool (the tuned fusion's top 50). A dataset in
`--eval` but not in `--train` is zero-shot.

Each dataset is `name=data,emb,bm25,level,alpha`, e.g.
`ja=$D/data/miracl-ja-pages,$D/emb/miracl-ja-pages,$D/bm25/ja.trec,passage,0.7`. The default
alpha 0.7 is Gleaph's default fusion (ADR 0153). Needs numpy and torch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as dr  # noqa: E402
import student  # noqa: E402


def dataset(spec: str) -> tuple[str, argparse.Namespace]:
    name, rest = spec.split("=", 1)
    data, emb, bm25, level, alpha = rest.split(",")
    return name, argparse.Namespace(
        data=Path(data), emb=Path(emb), bm25=Path(bm25), level=level, alpha=float(alpha),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="name=data,emb,bm25,level,alpha")
    parser.add_argument("--train", required=True, help="comma-separated dataset names to train on")
    parser.add_argument("--eval", required=True, help="comma-separated dataset names to score")
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-seeds", default="1,2,3")
    args = parser.parse_args()

    sets = dict(dataset(spec) for spec in args.set)
    train_names, eval_names = args.train.split(","), args.eval.split(",")
    built = {}
    for name in dict.fromkeys(train_names + eval_names):
        common = dict(test=args.test, seed=args.seed, labels="qrels", pool="cc", text_features=True,
                      cache=Path("unused"), model="clef", per_request_passages=25)
        built[name] = student.build(argparse.Namespace(**vars(sets[name]), **common))
        print(f"{name}: {len(built[name][0])} train, {len(built[name][1])} test queries", file=sys.stderr)

    train = [r for name in train_names for r in built[name][0] if r["target"].sum() > 0]
    print(f"training on {', '.join(train_names)}: {len(train)} queries", file=sys.stderr)

    per_seed: dict[str, list[tuple[list[dict], list[dict]]]] = {name: [] for name in eval_names}
    for seed in (int(s) for s in args.train_seeds.split(",")):
        model = student.fit(train, args, seed)
        for name in eval_names:
            _, test, qrels, _, _ = built[name]
            per_seed[name].append(student.score(model, test, qrels, sets[name].level))

    mean = lambda rows: sum(r["ndcg10"] for r in rows) / len(rows)
    print(f"trained on {'+'.join(train_names)} ({len(train)} queries), seeds {args.train_seeds}\n")
    print("| nDCG@10 (held-out) | seen in training | fusion pool | student (mean of seeds) | range | seed 1 vs pool |")
    print("|---|---|---:|---:|---|---|")
    for name in eval_names:
        runs = per_seed[name]
        base = runs[0][1]
        scores = [mean(ours) for ours, _ in runs]
        d, lo, hi = dr.bootstrap([r["ndcg10"] for r in runs[0][0]], [r["ndcg10"] for r in base])
        seen = "yes" if name in train_names else "no"
        print(f"| {name} | {seen} | {mean(base):.3f} | {sum(scores) / len(scores):.3f} | "
              f"{min(scores):.3f}-{max(scores):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")


if __name__ == "__main__":
    main()
