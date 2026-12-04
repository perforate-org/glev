#!/usr/bin/env python3
"""Static word embeddings as an extra routing signal (offline probe).

For each question of `glev-eval --rows`, every card of its context is embedded as the mean of the
static embedding rows of its tokens (card text = Rust `RoutingContext::operation_text`), the
question likewise, and the cosine scored. Reports embedding-only top-1 and the combination with a
model's distribution, argmax over log p + w * cos (softmax of it has the same argmax), with w chosen
on pooled dev only (`dev`, `real_dev`, including blind/dev). Paired bootstrap (rows resampled
within suite) and exact McNemar against the model alone.

Needs numpy, safetensors, tokenizers. Models are read from local directories (not committed).
"""
from __future__ import annotations

import argparse, json, math, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = [ROOT / "crates/glev-general-router/tests/fixtures/cases.jsonl", ROOT / "crates/glev-eval/suites/blind-v1.jsonl"]
SUITES = {"synthetic", "gate", "holdout", "movie", "knowledge", "wild", "blind"}
DEV, TEST = {"dev", "real_dev"}, {"test", "real_test", "wild"}


def operation_text(op: dict) -> str:
    params = ", ".join(f"{p['name']}:{p['type']}" for p in op.get("parameters", []))
    return f"{op['id']}. {op['description']} Parameters: {params}."


def load_cases():
    out = []
    for path in FIXTURES:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            if c["suite"] in SUITES and c.get("split", "") != "train":
                out.append(c)
    return out


class Static:
    def __init__(self, directory: Path):
        sub = directory / "0_StaticEmbedding"
        base = sub if sub.exists() else directory
        tensors = load_file(str(base / "model.safetensors"))
        self.table = next(iter(tensors.values())).astype(np.float32)
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.unk = self.tok.token_to_id("[UNK]") if self.tok.token_to_id("[UNK]") is not None else self.tok.token_to_id("<unk>")

    def keep_mask(self, spec: str):
        import re
        model = json.loads(self.tok.to_str())["model"]
        keep = np.zeros(len(self.table), bool)
        if spec.startswith("top:"):
            k = int(spec[4:])
            vocab = model["vocab"]  # Unigram: [piece, log-prob] in id order
            order = sorted(range(len(vocab)), key=lambda i: -vocab[i][1])
            keep[order[:k]] = True
        elif spec == "scripts":
            ok = re.compile(r"^(##)?[\u0000-\u024f\u3000-\u30ff\u3400-\u9fff\uff00-\uffef\u2000-\u206f\u2581]+$")
            vocab = model["vocab"]
            items = vocab.items() if isinstance(vocab, dict) else ((p, i) for i, (p, _) in enumerate(vocab))
            for piece, i in items:
                keep[i] = bool(ok.match(piece))
        return keep

    def ids(self, text: str) -> list[int]:
        return [i for i in self.tok.encode(text, add_special_tokens=False).ids if i != self.unk]


def quantize(table, mode):
    """The table an int8 export would give back (dequantized), for accuracy only."""
    if mode == "none":
        return table
    if mode == "int8-global":
        scale = np.abs(table).max() / 127
        return np.clip(np.round(table / scale), -127, 127) * scale
    scale = np.maximum(np.abs(table).max(1, keepdims=True), 1e-12) / 127
    return np.clip(np.round(table / scale), -127, 127) * scale


def mean_vec(table, ids, dim, keep=None):
    if keep is not None:
        ids = [i for i in ids if keep[i]]
    if not ids:
        return np.zeros(dim, np.float32)
    return table[ids, :dim].mean(0)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(base, cand, suites, rng, reps=2000):
    """Difference in hit rate, 95% bootstrap interval (resampled within suite), McNemar p."""
    groups = defaultdict(list)
    for i, s in enumerate(suites):
        groups[s].append(i)
    diff = [c - b for b, c in zip(base, cand)]
    est = sum(diff) / len(diff)
    boots = []
    for _ in range(reps):
        tot = 0.0
        for idx in groups.values():
            tot += sum(diff[rng.choice(idx)] for _ in idx)
        boots.append(tot / len(diff))
    boots.sort()
    b = sum(1 for x, y in zip(base, cand) if x and not y)
    c = sum(1 for x, y in zip(base, cand) if y and not x)
    return est, boots[int(0.025 * reps)], boots[int(0.975 * reps)], b, c, mcnemar(b, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="glev-eval --rows of the model to combine with")
    ap.add_argument("--model", action="append", required=True, help="NAME=DIR of a static embedding")
    ap.add_argument("--dims", default="full,256,128,64")
    ap.add_argument("--quant", default="none", choices=["none", "int8-global", "int8-row"],
                    help="simulate an int8 table: one absmax scale for the table, or one per row")
    ap.add_argument("--keep", default="", help="restrict the table: top:K (unigram score order) or scripts (Latin, kana, CJK, digits)")
    ap.add_argument("--json", default="")
    ap.add_argument("--dump", default="", help="write per-question cosines here")
    ap.add_argument("--cache", default="", help="read per-question cosines from an earlier --dump")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.rows).read_text().splitlines() if l.strip()]
    cases = load_cases()
    assert len(rows) == len(cases), (len(rows), len(cases))
    for r, c in zip(rows, cases):
        assert r["question"] == c["question"] and r["suite"] == c["suite"], (r["question"], c["question"])
        ids = {op["id"] for op in c["context"]["operations"]}
        assert {k for k, _ in r["ranked"]} == ids, (r["question"], ids)

    ind = [i for i, r in enumerate(rows) if r["target"] is not None]
    slices = {
        "pooled/dev": [i for i in ind if rows[i]["split"] in DEV],
        "pooled/test": [i for i in ind if rows[i]["split"] in TEST],
        "blind/dev": [i for i in ind if rows[i]["suite"] == "blind" and rows[i]["split"] == "dev"],
        "blind/test": [i for i in ind if rows[i]["suite"] == "blind" and rows[i]["split"] == "test"],
        "wild": [i for i in ind if rows[i]["suite"] == "wild"],
        "knowledge/test": [i for i in ind if rows[i]["suite"] == "knowledge" and rows[i]["split"] == "test"],
        "movie/test": [i for i in ind if rows[i]["suite"] == "movie" and rows[i]["split"] == "test"],
        "gate/real_test": [i for i in ind if rows[i]["suite"] == "gate" and rows[i]["split"] == "real_test"],
        "fixture-dev": [i for i in ind if rows[i]["split"] in DEV and rows[i]["suite"] != "blind"],
    }
    base_hit = {i: rows[i]["ranked"][0][0] == rows[i]["target"] for i in ind}

    report = {"base": {k: sum(base_hit[i] for i in v) / len(v) for k, v in slices.items()}, "n": {k: len(v) for k, v in slices.items()}, "models": {}}
    print("n:", report["n"])
    print("hybrid top-1:", {k: round(100 * v, 1) for k, v in report["base"].items()})
    dump = {}
    cache = json.loads(Path(args.cache).read_text()) if args.cache else {}
    for spec in args.model:
        name, _, d = spec.partition("=")
        m = Static(Path(d)) if not cache else None
        keep = m.keep_mask(args.keep) if m is not None and args.keep else None
        if keep is not None:
            print(f"{name}: keeping {int(keep.sum())} of {len(keep)} rows")
        full = m.table.shape[1] if m is not None else max(int(k.split("@")[1]) for k in cache if k.startswith(name + "@"))
        card_cache = {}
        qids = [m.ids(rows[i]["question"]) for i in range(len(rows))] if m is not None else None
        for dimspec in args.dims.split(","):
            dim = full if dimspec == "full" else int(dimspec)
            if dim > full or (dimspec != "full" and dim == full):
                continue
            cosines = cache.get(f"{name}@{dim}")
            if cosines is None:
                cosines = []
                table = quantize(np.ascontiguousarray(m.table[:, :dim]), args.quant)
                for i, (r, c) in enumerate(zip(rows, cases)):
                    q = mean_vec(table, qids[i], dim, keep)
                    cs = {}
                    for op in c["context"]["operations"]:
                        t = operation_text(op)
                        if t not in card_cache:
                            card_cache[t] = m.ids(t)
                        cs[op["id"]] = cos(q, mean_vec(table, card_cache[t], dim, keep))
                    cosines.append(cs)
            dump[f"{name}@{dim}"] = cosines

            def hits(w, only_emb=False):
                out = {}
                for i in ind:
                    if only_emb:
                        best = max(cosines[i], key=cosines[i].get)
                    else:
                        best = max(rows[i]["ranked"], key=lambda kv: math.log(max(kv[1], 1e-12)) + w * cosines[i][kv[0]])[0]
                    out[i] = best == rows[i]["target"]
                return out

            emb = hits(0, True)
            grid = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]
            dev = slices["pooled/dev"]
            scores = [(sum(hits(w)[i] for i in dev), w) for w in grid]
            best_dev = max(s for s, _ in scores)
            w = min(w for s, w in scores if s == best_dev)  # smallest w attaining the dev optimum
            comb = hits(w)
            key = f"{name}@{dim}"
            res = {"w": w, "dev_curve": {str(w_): s / len(dev) for s, w_ in scores}, "slices": {}}
            rng = random.Random(7)
            for sname, idx in slices.items():
                suites = [rows[i]["suite"] for i in idx]
                est, lo, hi, b, c_, p = paired([base_hit[i] for i in idx], [comb[i] for i in idx], suites, rng)
                res["slices"][sname] = {
                    "emb": sum(emb[i] for i in idx) / len(idx),
                    "comb": sum(comb[i] for i in idx) / len(idx),
                    "diff": est, "ci": (lo, hi), "lost": b, "gained": c_, "mcnemar_p": p,
                }
            report["models"][key] = res
            print(f"\n## {key}  w={w}  dev curve: " + " ".join(f"{w_}:{100*s/len(dev):.1f}" for s, w_ in scores))
            print("| slice | n | hybrid | emb only | hybrid+emb | diff [95% CI] | lost/gained | McNemar p |")
            print("|---|--:|--:|--:|--:|--:|--:|--:|")
            for sname, v in res["slices"].items():
                print(f"| {sname} | {len(slices[sname])} | {100*report['base'][sname]:.1f} | {100*v['emb']:.1f} | {100*v['comb']:.1f} | "
                      f"{100*v['diff']:+.1f} [{100*v['ci'][0]:+.1f}, {100*v['ci'][1]:+.1f}] | {v['lost']}/{v['gained']} | {v['mcnemar_p']:.3g} |")
            sys.stdout.flush()
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if args.dump:
        Path(args.dump).write_text(json.dumps({k: v for k, v in dump.items()}))


if __name__ == "__main__":
    main()
