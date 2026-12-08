"""A learned abstain head over the shipped route's signals (offline experiment, 2026-12-08).

The production route abstains on the rule, on the per-graph threshold over the frozen router's
confidence, or when the "none of these" card wins by `NONE_CARD_MARGIN`. This script asks whether
a small logistic model over the same signals plus "can the chosen card's parameters be filled
from the question" separates out-of-scope questions better than the none card.

Training rows are ones neither the student nor the embedding table saw: the held-out (odd)
style and path/reach templates (in scope), the held-out out-of-scope templates and every twin
pair (`experiments/static_embed/templates.py`), over the five training domains. The decision
threshold is chosen on the dev splits (fixture `dev`/`real_dev`, blind `dev`, `probe_dev`,
`probe2_dev`): the largest out-of-scope abstention whose in-scope abstention does not exceed the
production route's. Test splits are scored once.

    cargo build --release -p glev-student --example abstain_features
    python3 experiments/student_eval/abstain_head.py

Needs numpy and scikit-learn.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "static_embed"))
from templates import fill_oos, fill_path_reach, fill_templates, fill_twins  # noqa: E402

FEATURES = ROOT / "target" / "release" / "examples" / "abstain_features"
FIXTURE = ROOT / "crates" / "glev-general-router" / "tests" / "fixtures"
SUITES = ROOT / "crates" / "glev-eval" / "suites"
UNCALIBRATED = 0.2
DEV = {"dev", "real_dev", "probe_dev", "probe2_dev"}
TEST = {"test", "real_test", "wild", "probe_test", "probe2_test"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_oos(row: dict) -> bool:
    return bool(row.get("oos")) or row.get("expected_op") in (None, "none-of-these")


def featurize(rows: list[dict]) -> list[dict]:
    lines = "".join(json.dumps({"question": r["question"], "context": r["context"], "i": i},
                               ensure_ascii=False) + "\n" for i, r in enumerate(rows))
    out = subprocess.run([str(FEATURES)], input=lines, capture_output=True, text=True, check=True)
    features = [json.loads(line) for line in out.stdout.splitlines()]
    return [f["features"] for f in sorted(features, key=lambda f: f["i"])]


def vector(f: dict) -> list[float]:
    required = max(f["chosen_required"], 1)
    return [
        f["confidence"], f["frozen_top"] - f["frozen_second"],
        f["student_top"], f["student_top"] - f["student_second"],
        f["card_cos_top"], f["card_cos_top"] - f["card_cos_second"],
        f["none_cos"] - f["card_cos_top"], f["cue_score"],
        float(f["chosen_missing"] > 0), f["chosen_missing"] / required, float(f["any_complete"]),
        math.log1p(f["chars"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--c", type=float, default=1.0, help="inverse L2 strength")
    args = parser.parse_args()

    train = fill_templates(1, 1, 7) + fill_path_reach(1, 1, 7) + fill_oos(1, 1, 7) + fill_twins(0, 1, 7) + fill_twins(1, 1, 7)
    thresholds = json.loads((FIXTURE / "expected.json").read_text())["metrics"]["thresholds"]
    evaluation = [r for r in read_jsonl(FIXTURE / "cases.jsonl") if r["split"] in DEV | TEST]
    for name in ("blind-v1.jsonl", "oos-probe-v1.jsonl", "oos-probe-v2.jsonl"):
        evaluation += [r for r in read_jsonl(SUITES / name) if r["split"] in DEV | TEST]

    train_f, eval_f = featurize(train), featurize(evaluation)
    keep = [i for i, f in enumerate(train_f) if not f["rule"]]
    x = np.array([vector(train_f[i]) for i in keep])
    y = np.array([is_oos(train[i]) for i in keep], dtype=int)
    scaler = StandardScaler().fit(x)
    head = LogisticRegression(C=args.c, class_weight="balanced", max_iter=2000).fit(scaler.transform(x), y)
    print(f"trained on {len(y)} rows ({y.sum()} out of scope); weights "
          + ", ".join(f"{w:+.2f}" for w in head.coef_[0]))
    scores = head.predict_proba(scaler.transform(np.array([vector(f) for f in eval_f])))[:, 1]

    def base(row: dict, f: dict) -> bool:
        suite = "gate" if row["suite"] == "holdout" else row["suite"]
        threshold = thresholds.get(suite, UNCALIBRATED)
        return f["rule"] or f["confidence"] < threshold

    def table(policy, rows_idx):
        groups: dict[str, list[bool]] = {}
        for i in rows_idx:
            row = evaluation[i]
            split = row["split"]
            key = ("oos " if is_oos(row) else "in ") + (
                split if split.startswith("probe") else ("dev" if split in DEV else "test"))
            groups.setdefault(key, []).append(policy(i))
        return {k: (100 * sum(v) / len(v), len(v)) for k, v in sorted(groups.items())}

    v6 = lambda i: base(evaluation[i], eval_f[i]) or eval_f[i]["none_wins"]
    dev_idx = [i for i, r in enumerate(evaluation) if r["split"] in DEV]
    test_idx = [i for i, r in enumerate(evaluation) if r["split"] in TEST]
    v6_dev = table(v6, dev_idx)
    cap = v6_dev["in dev"][0]
    best = None
    for t in np.linspace(0.05, 0.99, 95):
        head_policy = lambda i, t=t: base(evaluation[i], eval_f[i]) or scores[i] > t
        result = table(head_policy, dev_idx)
        oos = [result[k] for k in result if k.startswith("oos")]
        caught = sum(r * n for r, n in oos) / sum(n for _, n in oos)
        if result["in dev"][0] <= cap + 1e-9 and (best is None or caught > best[1]):
            best = (t, caught)
    t = best[0]
    print(f"threshold {t:.2f} (in-scope dev abstention cap {cap:.2f}%)")
    chosen = lambda i: base(evaluation[i], eval_f[i]) or scores[i] > t
    both = lambda i: chosen(i) or eval_f[i]["none_wins"]
    print("| set | n | v6 | head | head + none card |")
    print("| --- | --: | --: | --: | --: |")
    for name, idx in (("dev", dev_idx), ("test", test_idx)):
        a, b, c = table(v6, idx), table(chosen, idx), table(both, idx)
        for key in a:
            print(f"| {name}: {key} | {a[key][1]} | {a[key][0]:.1f} | {b[key][0]:.1f} | {c[key][0]:.1f} |")


if __name__ == "__main__":
    main()
