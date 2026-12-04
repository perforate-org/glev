#!/usr/bin/env python3
"""Compare abstain scores, and a small learned deferral head, on `glev-eval --rows` output.

Usage:
    python3 -I abstain.py --frozen frozen.rows.jsonl --student student.rows.jsonl [--seed 7]

The production route (`frozen_hybrid`) answers with the student's top card and abstains when the
frozen router's top probability is at or below the graph's threshold (or the rule abstains). This
script asks whether another score separates in-domain from out-of-scope (OOS) questions better:

* single scores: frozen top probability (production), frozen margin (p1 - p2), frozen negative
  entropy, the same three for the student, and whether the two models agree on the top card;
* a deferral head: logistic regression on those scores (8 inputs, standardised), trained on the
  pooled dev rows and applied to the pooled test rows - a few multiply-adds at inference.

Rule abstention always abstains (score -inf). Reported per pool: OOS AUROC (threshold-free), and
coverage / OOS abstention / balanced score at the threshold tuned on pooled dev (on dev itself,
5-fold cross-fitting; the head is also cross-fitted on dev). Paired bootstrap intervals compare
each score with the production score on test. Only the standard library is used.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

DEV = {"dev", "real_dev"}
TEST = {"test", "real_test", "wild"}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def describe(ranked: list) -> tuple[float, float, float]:
    probabilities = [p for _, p in ranked]
    top = probabilities[0]
    margin = top - (probabilities[1] if len(probabilities) > 1 else 0.0)
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0) / math.log(max(2, len(probabilities)))
    return top, margin, -entropy


def features(frozen: dict, student: dict) -> list[float]:
    ft, fm, fe = describe(frozen["ranked"])
    st, sm, se = describe(student["ranked"])
    agree = 1.0 if frozen["ranked"][0][0] == student["ranked"][0][0] else 0.0
    return [ft, fm, fe, st, sm, se, agree, ft * agree]


NAMES = ["frozen top (production)", "frozen margin", "frozen -entropy", "student top",
         "student margin", "student -entropy", "agree", "frozen top x agree"]


def fit_logistic(x: list[list[float]], y: list[int], l2: float = 1.0, steps: int = 3000, rate: float = 0.1):
    d = len(x[0])
    mean = [sum(r[j] for r in x) / len(x) for j in range(d)]
    std = [math.sqrt(sum((r[j] - mean[j]) ** 2 for r in x) / len(x)) or 1.0 for j in range(d)]
    z = [[(r[j] - mean[j]) / std[j] for j in range(d)] for r in x]
    # Balance the classes so the few OOS rows count as much as the in-domain ones.
    pos = sum(y)
    weight = [0.5 / pos if t else 0.5 / (len(y) - pos) for t in y]
    w, b = [0.0] * d, 0.0
    for _ in range(steps):
        gw, gb = [l2 * wj / len(y) for wj in w], 0.0
        for row, t, c in zip(z, y, weight):
            p = 1 / (1 + math.exp(-(b + sum(wj * xj for wj, xj in zip(w, row)))))
            g = c * (p - t)
            gb += g
            for j in range(d):
                gw[j] += g * row[j]
        w = [wj - rate * gj for wj, gj in zip(w, gw)]
        b -= rate * gb

    def score(row: list[float]) -> float:
        return b + sum(wj * (xj - m) / s for wj, xj, m, s in zip(w, row, mean, std))

    return score, [wj / s for wj, s in zip(w, std)]


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, t in zip(scores, labels) if t]
    neg = [s for s, t in zip(scores, labels) if not t]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def tune(scores: list[float], labels: list[int]) -> float:
    best_t, best = -math.inf, -1.0
    for t in sorted(set(scores)):
        cov = sum(s > t for s, l in zip(scores, labels) if l) / max(1, sum(labels))
        abst = sum(s <= t for s, l in zip(scores, labels) if not l) / max(1, len(labels) - sum(labels))
        if (cov + abst) / 2 > best:
            best_t, best = t, (cov + abst) / 2
    return best_t


def at(scores: list[float], labels: list[int], t: float) -> tuple[float, float, float]:
    cov = sum(s > t for s, l in zip(scores, labels) if l) / max(1, sum(labels))
    abst = sum(s <= t for s, l in zip(scores, labels) if not l) / max(1, len(labels) - sum(labels))
    return cov, abst, (cov + abst) / 2


def folds_of(labels: list[int], k: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    fold = [0] * len(labels)
    for flag in (0, 1):
        members = [i for i, l in enumerate(labels) if l == flag]
        rng.shuffle(members)
        for n, i in enumerate(members):
            fold[i] = n % k
    return fold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()

    frozen, student = read(args.frozen), read(args.student)
    assert [r["question"] for r in frozen] == [r["question"] for r in student]
    rows = []
    for f, s in zip(frozen, student):
        rows.append({"split": f["split"], "suite": f["suite"], "label": int(f["target"] is not None),
                     "rule": f["rule_abstain"] or s["rule_abstain"], "x": features(f, s)})
    dev = [r for r in rows if r["split"] in DEV]
    test = [r for r in rows if r["split"] in TEST]
    floor = -1e9

    def scored(pool: list[dict], j: int) -> list[float]:
        return [floor if r["rule"] else r["x"][j] for r in pool]

    k = 5
    dev_labels = [r["label"] for r in dev]
    test_labels = [r["label"] for r in test]
    fold = folds_of(dev_labels, k, args.seed)
    results = {}
    for j, name in enumerate(NAMES):
        d, t = scored(dev, j), scored(test, j)
        cross = [0.0] * len(dev)
        for f in range(k):
            thr = tune([s for s, g in zip(d, fold) if g != f], [l for l, g in zip(dev_labels, fold) if g != f])
            for i in range(len(dev)):
                if fold[i] == f:
                    cross[i] = 1.0 if d[i] > thr else 0.0
        results[name] = {"dev_auroc": auroc(d, dev_labels), "dev": at(cross, dev_labels, 0.5),
                         "test_auroc": auroc(t, test_labels), "test": at(t, test_labels, tune(d, dev_labels)),
                         "test_scores": t}

    # Deferral head: cross-fitted on dev; for test, trained on all of dev.
    usable = lambda pool: [r for r in pool]
    head_dev = [0.0] * len(dev)
    for f in range(k):
        train = [r for r, g in zip(dev, fold) if g != f and not r["rule"]]
        score, _ = fit_logistic([r["x"] for r in train], [r["label"] for r in train])
        for i, r in enumerate(dev):
            if fold[i] == f:
                head_dev[i] = floor if r["rule"] else score(r["x"])
    cross = [0.0] * len(dev)
    for f in range(k):
        thr = tune([s for s, g in zip(head_dev, fold) if g != f], [l for l, g in zip(dev_labels, fold) if g != f])
        for i in range(len(dev)):
            if fold[i] == f:
                cross[i] = 1.0 if head_dev[i] > thr else 0.0
    score, weights = fit_logistic([r["x"] for r in dev if not r["rule"]], [r["label"] for r in dev if not r["rule"]])
    head_dev_full = [floor if r["rule"] else score(r["x"]) for r in dev]
    head_test = [floor if r["rule"] else score(r["x"]) for r in usable(test)]
    results["deferral head (logistic)"] = {
        "dev_auroc": auroc(head_dev, dev_labels), "dev": at(cross, dev_labels, 0.5),
        "test_auroc": auroc(head_test, test_labels), "test": at(head_test, test_labels, tune(head_dev_full, dev_labels)),
        "test_scores": head_test,
    }

    print(f"pooled dev: {sum(dev_labels)} in-domain, {len(dev_labels) - sum(dev_labels)} OOS; "
          f"pooled test: {sum(test_labels)} in-domain, {len(test_labels) - sum(test_labels)} OOS\n")
    print("| abstain score | dev AUROC | dev cov / OOS abst / bal (cross-fit) | test AUROC | test cov / OOS abst / bal | ΔAUROC vs production [95% CI] |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    base = results[NAMES[0]]["test_scores"]
    rng = random.Random(args.seed)
    for name, r in results.items():
        diffs = []
        for _ in range(args.draws):
            idx = [rng.randrange(len(test)) for _ in test]
            labels = [test_labels[i] for i in idx]
            if 0 < sum(labels) < len(labels):
                diffs.append(auroc([r["test_scores"][i] for i in idx], labels) - auroc([base[i] for i in idx], labels))
        diffs.sort()
        ci = f"{r['test_auroc'] - results[NAMES[0]]['test_auroc']:+.3f} [{diffs[int(.025 * len(diffs))]:+.3f}, {diffs[int(.975 * len(diffs)) - 1]:+.3f}]"
        fmt = lambda v: " / ".join(f"{100 * x:.1f}" for x in v)
        print(f"| {name} | {r['dev_auroc']:.3f} | {fmt(r['dev'])} | {r['test_auroc']:.3f} | {fmt(r['test'])} | {ci} |")
    print("\nhead weights (per raw unit): " + ", ".join(f"{n}={w:+.2f}" for n, w in zip(NAMES, weights)))


if __name__ == "__main__":
    main()
