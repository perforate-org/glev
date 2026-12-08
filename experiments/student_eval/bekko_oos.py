"""Out-of-scope classifier on bekko sentence embeddings (offline experiment, 2026-12-08).

Every signal of the production route comes from bag-of-words models (`abstain_head.py`), and they
share one trade-off curve. This asks whether a contextual encoder, bekko-embedding-v1-a8m (the
model Gleaph already runs in-canister for query vectors, INT8 pack, `glev-infer`), separates
out-of-scope questions better. Features: the question's 384-d vector, its best cosine with the
context's card texts and the gap to the second, and its cosine with the none card text minus the
best card cosine; optionally the route's own signals (`abstain_head.vector`). A logistic model is
trained on the same rows as `abstain_head.py` (training domains, templates neither model saw);
the regularization and the threshold are chosen on the dev splits with the in-scope abstention
capped at the production route's; test splits are scored once.

    cargo build --release -p glev-student --example abstain_features
    cargo build --release -p glev-infer --features tokenizer --example embed_texts
    python3 experiments/student_eval/bekko_oos.py --tokenizer <bekko>/tokenizer.json --pack a8m.int8.pack
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abstain_head as ah  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EMBED = ROOT / "target" / "release" / "examples" / "embed_texts"
NONE_CARD_TEXT = "none-of-these. The request asks for something no operation of this catalog provides."


def card_text(card: dict) -> str:
    parameters = ", ".join(f"{p['name']}:{p['type']}" for p in card.get("parameters", []))
    return f"{card['id']}. {card['description']} Parameters: {parameters}."


def embed(texts: list[str], tokenizer: Path, pack: Path, cache: Path) -> dict[str, np.ndarray]:
    cache.mkdir(parents=True, exist_ok=True)
    listing, matrix = cache / "texts.jsonl", cache / "vectors.npy"
    lines = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts)
    if not (listing.exists() and listing.read_text(encoding="utf-8") == lines and matrix.exists()):
        listing.write_text(lines, encoding="utf-8")
        subprocess.run([str(EMBED), str(tokenizer), str(pack), str(listing), str(matrix)], check=True)
    return dict(zip(texts, np.load(matrix)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "target" / "bekko-oos")
    args = parser.parse_args()

    train = (ah.fill_templates(1, 1, 7) + ah.fill_path_reach(1, 1, 7) + ah.fill_oos(1, 1, 7)
             + ah.fill_twins(0, 1, 7) + ah.fill_twins(1, 1, 7))
    thresholds = json.loads((ah.FIXTURE / "expected.json").read_text())["metrics"]["thresholds"]
    evaluation = [r for r in ah.read_jsonl(ah.FIXTURE / "cases.jsonl") if r["split"] in ah.DEV | ah.TEST]
    for name in ("blind-v1.jsonl", "oos-probe-v1.jsonl", "oos-probe-v2.jsonl"):
        evaluation += [r for r in ah.read_jsonl(ah.SUITES / name) if r["split"] in ah.DEV | ah.TEST]
    rows = train + evaluation
    texts = {NONE_CARD_TEXT: None}
    for row in rows:
        texts.setdefault(row["question"], None)
        for card in row["context"]["operations"]:
            texts.setdefault(card_text(card), None)
    vectors = embed(list(texts), args.tokenizer, args.pack, args.cache)
    none = vectors[NONE_CARD_TEXT]

    def bekko(row: dict) -> list[float]:
        q = vectors[row["question"]]
        cos = sorted((float(vectors[card_text(c)] @ q) for c in row["context"]["operations"]), reverse=True)
        return [*q.tolist(), *cosines(row)]

    def cosines(row: dict) -> list[float]:
        q = vectors[row["question"]]
        cos = sorted((float(vectors[card_text(c)] @ q) for c in row["context"]["operations"]), reverse=True)
        return [cos[0], cos[0] - cos[1], float(none @ q) - cos[0]]

    train_f, eval_f = ah.featurize(train), ah.featurize(evaluation)
    keep = [i for i, f in enumerate(train_f) if not f["rule"]]
    y = np.array([ah.is_oos(train[i]) for i in keep], dtype=int)
    dev_idx = [i for i, r in enumerate(evaluation) if r["split"] in ah.DEV]
    test_idx = [i for i, r in enumerate(evaluation) if r["split"] in ah.TEST]

    def base(i: int) -> bool:
        suite = "gate" if evaluation[i]["suite"] == "holdout" else evaluation[i]["suite"]
        return eval_f[i]["rule"] or eval_f[i]["confidence"] < thresholds.get(suite, ah.UNCALIBRATED)

    def groups(policy, idx):
        out: dict[str, list[bool]] = {}
        for i in idx:
            row = evaluation[i]
            split = row["split"]
            key = ("oos " if ah.is_oos(row) else "in ") + (
                split if split.startswith("probe") else ("dev" if split in ah.DEV else "test"))
            out.setdefault(key, []).append(policy(i))
        return {k: 100 * sum(v) / len(v) for k, v in sorted(out.items())}

    v6 = lambda i: base(i) or eval_f[i]["none_wins"]
    cap = groups(v6, dev_idx)["in dev"]
    print(f"in-scope dev abstention cap (v6): {cap:.2f}%")
    print("| model | C | t | in dev | in test | probe_dev | probe2_dev | probe_test | probe2_test |")
    print("| --- | --: | --: | --: | --: | --: | --: | --: | --: |")
    report = lambda name, c, t, g: print(
        f"| {name} | {c} | {t} | {g['in dev']:.1f} | {g['in test']:.1f} | {g['oos probe_dev']:.1f} | "
        f"{g['oos probe2_dev']:.1f} | {g['oos probe_test']:.1f} | {g['oos probe2_test']:.1f} |")
    report("v6", "-", "-", groups(v6, dev_idx + test_idx))
    for name, make in (("bekko cosines + route signals", lambda r, f: cosines(r) + ah.vector(f)),
                       ("bekko", lambda r, f: bekko(r)),
                       ("bekko + route signals", lambda r, f: bekko(r) + ah.vector(f))):
        x = np.array([make(train[i], train_f[i]) for i in keep])
        scaler = StandardScaler().fit(x)
        xe = scaler.transform(np.array([make(r, f) for r, f in zip(evaluation, eval_f)]))
        best = None
        for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
            head = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(scaler.transform(x), y)
            scores = head.predict_proba(xe)[:, 1]
            for t in np.linspace(0.05, 0.995, 190):
                g = groups(lambda i: base(i) or scores[i] > t, dev_idx)
                if g["in dev"] > cap + 1e-9:
                    continue
                caught = (g["oos probe_dev"] * 84 + g["oos probe2_dev"] * 240) / 324
                if best is None or caught > best[0]:
                    best = (caught, c, t, scores)
        _, c, t, scores = best
        report(name, c, f"{t:.3f}", groups(lambda i: base(i) or scores[i] > t, dev_idx + test_idx))
        for t2 in (0.9, 0.8, 0.7, 0.5):
            report(f"{name} (same C)", c, t2, groups(lambda i: base(i) or scores[i] > t2, dev_idx + test_idx))


if __name__ == "__main__":
    main()
