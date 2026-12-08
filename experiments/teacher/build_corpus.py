"""Build the student's training corpus: training-split questions only, never the fixture's
dev/test/wild questions.

Sources (all synthetic or hand-written, no user data):
- `generate.py` for several seeds, rows with `split == "train"` only;
- `paraphrase_train.py` for the same seeds (training domains only by construction);
- `data/real_movie_train.jsonl`;
- with `--style-templates`, the training (even-numbered) templates of
  `experiments/static_embed/style_templates.json` and `path_reach_templates.json`, filled
  `--fills` times over the training domains, as the embedding table is trained on them
  (`experiments/static_embed/templates.py`).

Rows are deduplicated by (question, context), and any question that the fixture uses outside its
`train` split, or that the blind suite (`crates/glev-eval/suites/blind-v1.jsonl`) uses, is
dropped. Each output row keeps a `source` field. The same corpus is what
`label.py` labels with the teacher and what `glev-student-train` reads.

    python3 -I experiments/teacher/build_corpus.py --out target/teacher/train-input.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUTING = ROOT / "experiments" / "general_routing"
STATIC_EMBED = ROOT / "experiments" / "static_embed"
FIXTURE = ROOT / "crates" / "glev-general-router" / "tests" / "fixtures" / "cases.jsonl"
BLIND = ROOT / "crates" / "glev-eval" / "suites" / "blind-v1.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(script: str, args: list[str]) -> None:
    subprocess.run([sys.executable, str(ROUTING / script), *args], cwd=ROUTING, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13, 17, 19, 23])
    parser.add_argument("--per-op", type=int, default=32)
    parser.add_argument("--per-kind", type=int, default=16)
    parser.add_argument("--paraphrase-style", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--style-templates", action="store_true",
                        help="add the LLM-written style and path/reach training templates")
    parser.add_argument("--fills", type=int, default=3, help="fillings per style template")
    parser.add_argument("--fill-seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as scratch:
        for seed in args.seeds:
            generated = Path(scratch) / f"generate-{seed}.jsonl"
            run("generate.py", ["--seed", str(seed), "--per-op", str(args.per_op), "--out", str(generated)])
            rows += [dict(row, source="generate") for row in read_jsonl(generated) if row.get("split") == "train"]
            paraphrased = Path(scratch) / f"paraphrase-{seed}.jsonl"
            run("paraphrase_train.py", ["--seed", str(seed), "--per-kind", str(args.per_kind),
                                         "--style", args.paraphrase_style, "--out", str(paraphrased)])
            rows += [dict(row, source="paraphrase") for row in read_jsonl(paraphrased)]
    rows += [dict(row, source="real_movie") for row in read_jsonl(ROUTING / "data" / "real_movie_train.jsonl")]
    if args.style_templates:
        sys.path.insert(0, str(STATIC_EMBED))
        from templates import fill_path_reach, fill_templates

        rows += [dict(row, source="style") for row in fill_templates(0, args.fills, args.fill_seed)]
        rows += [dict(row, source="path_reach")
                 for row in fill_path_reach(0, args.fills, args.fill_seed)]

    held_out = {row["question"] for row in read_jsonl(FIXTURE) if row.get("split") != "train"}
    held_out |= {row["question"] for row in read_jsonl(BLIND)}
    seen: set[tuple[str, str]] = set()
    corpus: list[dict] = []
    dropped = 0
    for row in rows:
        if row["question"] in held_out:
            dropped += 1
            continue
        key = (row["question"], json.dumps(row["context"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        corpus.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in corpus:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter((row["source"], row.get("lang", "")) for row in corpus)
    print(f"wrote {len(corpus)} rows to {args.out} (dropped {dropped} held-out questions)")
    for (source, lang), count in sorted(counts.items()):
        print(f"  {source}/{lang}: {count}")


if __name__ == "__main__":
    main()
