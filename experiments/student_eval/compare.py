#!/usr/bin/env python3
"""Threshold-free, pooled and paired comparison of routing models from `glev-eval --rows` output.

Usage:
    python3 -I compare.py NAME=rows.jsonl[,rows.jsonl...] [NAME=...] [--baseline NAME] [--seed 7]

Each NAME is one model; several files after `=` are seeds of the same setting, averaged per row
(top-1 and scores are per seed, metrics are the seed mean). Rows of every file must be the same
questions in the same order (`glev-eval --rows` prints the fixture order).

Why this exists: per-slice out-of-scope (OOS) abstain rates rest on 4-8 OOS rows, so a 95% Wilson
interval spans most of [0, 1], and a threshold tuned and scored on the same dev slice is optimistic.
This script reports, for the pooled dev splits (`dev`, `real_dev`) and the pooled test splits
(`test`, `real_test`, `wild`):

* top-1 over in-domain rows, with a Wilson interval;
* AURC over in-domain rows (answer the most confident first; lower is better) - threshold-free;
* OOS AUROC: how well the abstain score separates in-domain from OOS questions - threshold-free.
  The abstain score is the top probability, and -1 when the model's rule abstained;
* the balanced abstain score `(in-domain coverage + OOS abstention) / 2` and its two parts at one
  pooled threshold: on dev by 5-fold cross-fitting (each fold scored with a threshold tuned on the
  other four), on test with the threshold tuned on all dev rows;
* versus `--baseline`: paired bootstrap 95% intervals of the difference (rows resampled within
  suite) for top-1, AURC, OOS AUROC and test balanced score, and an exact McNemar p for top-1.

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

DEV = {"dev", "real_dev"}
TEST = {"test", "real_test", "wild"}


def load(spec: str) -> tuple[str, list[list[dict]]]:
    name, _, paths = spec.partition("=")
    seeds = [[json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()] for p in paths.split(",")]
    first = [row["question"] for row in seeds[0]]
    for rows in seeds[1:]:
        if [row["question"] for row in rows] != first:
            sys.exit(f"{name}: seed files do not list the same questions in the same order")
    return name, seeds


def per_row(seeds: list[list[dict]]) -> list[dict]:
    """Per question: hit (seed mean), abstain score (seed mean), OOS flag, suite, split."""
    out = []
    for index, row in enumerate(seeds[0]):
        hits, scores = [], []
        for rows in seeds:
            r = rows[index]
            ranked = r["ranked"]
            hits.append(1.0 if r["target"] is not None and ranked and ranked[0][0] == r["target"] else 0.0)
            scores.append(-1.0 if r["rule_abstain"] else ranked[0][1])
        out.append({
            "suite": row["suite"], "split": row["split"], "lang": row["lang"],
            "oos": row["target"] is None,
            "hit": sum(hits) / len(hits),
            "hits": hits,
            "score": sum(scores) / len(scores),
            "scores": scores,
        })
    return out


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def aurc(rows: list[dict], seed_index: int) -> float:
    ind = [r for r in rows if not r["oos"]]
    if not ind:
        return 0.0
    ordered = sorted(ind, key=lambda r: -r["scores"][seed_index])
    errors, total = 0.0, 0.0
    for k, r in enumerate(ordered, 1):
        errors += 1 - r["hits"][seed_index]
        total += errors / k
    return total / len(ordered)


def auroc(rows: list[dict], seed_index: int) -> float:
    pos = [r["scores"][seed_index] for r in rows if not r["oos"]]
    neg = [r["scores"][seed_index] for r in rows if r["oos"]]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def tune(rows: list[dict], seed_index: int) -> float:
    """The frozen router's recipe on pooled rows: maximise (coverage + OOS abstention) / 2."""
    ind = [r["scores"][seed_index] for r in rows if not r["oos"]]
    oos = [r["scores"][seed_index] for r in rows if r["oos"]]
    best_t, best = 0.0, -1.0
    for t in sorted(set(ind + oos)):
        cov = sum(s > t for s in ind) / max(1, len(ind))
        abst = sum(s <= t for s in oos) / max(1, len(oos))
        if (cov + abst) / 2 > best:
            best_t, best = t, (cov + abst) / 2
    return best_t


def at_threshold(rows: list[dict], seed_index: int, t: float) -> tuple[float, float, float]:
    ind = [r for r in rows if not r["oos"]]
    oos = [r for r in rows if r["oos"]]
    cov = sum(r["scores"][seed_index] > t for r in ind) / max(1, len(ind))
    abst = sum(r["scores"][seed_index] <= t for r in oos) / max(1, len(oos))
    return cov, abst, (cov + abst) / 2


def crossfit(rows: list[dict], seed_index: int, folds: int = 5, seed: int = 7) -> tuple[float, float, float]:
    """Each fold scored at the threshold tuned on the other folds (folds stratified by OOS)."""
    rng = random.Random(seed)
    assignment = {}
    for flag in (False, True):
        members = [i for i, r in enumerate(rows) if r["oos"] == flag]
        rng.shuffle(members)
        for k, i in enumerate(members):
            assignment[i] = k % folds
    covered = abstained = n_ind = n_oos = 0
    for f in range(folds):
        train = [r for i, r in enumerate(rows) if assignment[i] != f]
        held = [r for i, r in enumerate(rows) if assignment[i] == f]
        t = tune(train, seed_index)
        for r in held:
            if r["oos"]:
                n_oos += 1
                abstained += r["scores"][seed_index] <= t
            else:
                n_ind += 1
                covered += r["scores"][seed_index] > t
    cov, abst = covered / max(1, n_ind), abstained / max(1, n_oos)
    return cov, abst, (cov + abst) / 2


def metrics(rows: list[dict], dev_rows: list[dict] | None = None) -> dict:
    """Seed-mean metrics of one pool. `dev_rows` given: the threshold comes from them (test)."""
    n_seeds = len(rows[0]["hits"])
    ind = [r for r in rows if not r["oos"]]
    out = {"n_ind": len(ind), "n_oos": len(rows) - len(ind)}
    top1 = sum(r["hit"] for r in ind) / max(1, len(ind))
    out["top1"] = top1
    out["top1_ci"] = wilson(top1 * len(ind), len(ind))
    out["aurc"] = sum(aurc(rows, s) for s in range(n_seeds)) / n_seeds
    out["auroc"] = sum(auroc(rows, s) for s in range(n_seeds)) / n_seeds
    parts = []
    for s in range(n_seeds):
        if dev_rows is None:
            parts.append(crossfit(rows, s))
        else:
            parts.append(at_threshold(rows, s, tune(dev_rows, s)))
    out["coverage"], out["oos_abstain"], out["balanced"] = (sum(p[i] for p in parts) / n_seeds for i in range(3))
    out["oos_abstain_ci"] = wilson(out["oos_abstain"] * out["n_oos"], out["n_oos"])
    return out


def mcnemar(a: list[dict], b: list[dict]) -> float:
    """Exact two-sided McNemar p on in-domain top-1 (seed-mean hits rounded to the majority)."""
    b01 = b10 = 0
    for x, y in zip(a, b):
        if x["oos"]:
            continue
        hx, hy = x["hit"] >= 0.5, y["hit"] >= 0.5
        b01 += (not hx) and hy
        b10 += hx and not hy
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[dict], b: list[dict], dev_a: list[dict], dev_b: list[dict], draws: int, seed: int) -> dict:
    """95% intervals of (b - a) for top-1, AURC, AUROC and balanced score, resampling within suite."""
    rng = random.Random(seed)
    by_suite: dict[str, list[int]] = {}
    for i, r in enumerate(a):
        by_suite.setdefault(r["suite"], []).append(i)
    stats = {"top1": [], "aurc": [], "auroc": [], "balanced": []}
    for _ in range(draws):
        idx = [rng.choice(members) for members in by_suite.values() for _ in members]
        ra, rb = [a[i] for i in idx], [b[i] for i in idx]
        ma, mb = metrics(ra, dev_a), metrics(rb, dev_b)
        for key in stats:
            value = mb[key] - ma[key]
            if not math.isnan(value):
                stats[key].append(value)
    out = {}
    for key, values in stats.items():
        values.sort()
        if values:
            out[key] = (values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1])
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", type=Path, default=None, help="also write every metric here")
    args = parser.parse_args()

    models = dict(load(spec) for spec in args.models)
    pooled = {}
    for name, seeds in models.items():
        rows = per_row(seeds)
        dev = [r for r in rows if r["split"] in DEV]
        test = [r for r in rows if r["split"] in TEST]
        pooled[name] = {"dev_rows": dev, "test_rows": test, "dev": metrics(dev), "test": metrics(test, dev)}

    header = ("| model | seeds | top-1 [95% CI] | AURC | OOS AUROC | coverage | OOS abstain [95% CI] | balanced |\n"
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pool in ("dev", "test"):
        first = next(iter(pooled.values()))[pool]
        note = "5-fold cross-fit threshold" if pool == "dev" else "threshold tuned on pooled dev"
        print(f"\n### pooled {pool}: {first['n_ind']} in-domain, {first['n_oos']} OOS ({note})\n")
        print(header)
        for name, p in pooled.items():
            m = p[pool]
            print(f"| {name} | {len(models[name])} | {pct(m['top1'])} [{pct(m['top1_ci'][0])}, {pct(m['top1_ci'][1])}] "
                  f"| {m['aurc']:.4f} | {m['auroc']:.3f} | {pct(m['coverage'])} "
                  f"| {pct(m['oos_abstain'])} [{pct(m['oos_abstain_ci'][0])}, {pct(m['oos_abstain_ci'][1])}] | {pct(m['balanced'])} |")

    comparisons = {}
    if args.baseline:
        base = pooled[args.baseline]
        for pool in ("dev", "test"):
            print(f"\n### {pool}: difference versus {args.baseline} (paired bootstrap 95% CI, McNemar p on top-1)\n")
            print("| model | Δtop-1 | ΔAURC | ΔAUROC | Δbalanced | McNemar p |\n| --- | ---: | ---: | ---: | ---: | ---: |")
            for name, p in pooled.items():
                if name == args.baseline:
                    continue
                rows_a, rows_b = base[f"{pool}_rows"], p[f"{pool}_rows"]
                dev_a = None if pool == "dev" else base["dev_rows"]
                dev_b = None if pool == "dev" else p["dev_rows"]
                # Cross-fitting inside every bootstrap draw is slow; on dev the balanced interval
                # uses the threshold tuned on the draw itself (optimistic for both sides alike).
                if pool == "dev":
                    dev_a, dev_b = rows_a, rows_b
                ci = paired_bootstrap(rows_a, rows_b, dev_a, dev_b, args.draws, args.seed)
                d = {k: p[pool][k] - base[pool][k] for k in ("top1", "aurc", "auroc", "balanced")}
                fmt = lambda k, scale=100, digits=1: (f"{scale * d[k]:+.{digits}f} [{scale * ci[k][0]:+.{digits}f}, {scale * ci[k][1]:+.{digits}f}]"
                                                      if k in ci else "-")
                pv = mcnemar(rows_a, rows_b)
                print(f"| {name} | {fmt('top1')} | {fmt('aurc', 1, 4)} | {fmt('auroc', 1, 3)} | {fmt('balanced')} | {pv:.3f} |")
                comparisons.setdefault(pool, {})[name] = {"delta": d, "ci": ci, "mcnemar_p": pv}

    if args.json:
        args.json.write_text(json.dumps({
            "pooled": {name: {pool: p[pool] for pool in ("dev", "test")} for name, p in pooled.items()},
            "versus_baseline": comparisons,
        }, indent=2))


if __name__ == "__main__":
    main()
