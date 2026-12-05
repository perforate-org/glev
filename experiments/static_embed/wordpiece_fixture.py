#!/usr/bin/env python3
"""Expected WordPiece ids for `crates/glev-embed/tests/wordpiece.rs`.

Encodes (without special tokens, [UNK] kept) every question of the router fixture and the blind
suite, every distinct card text (`RoutingContext::operation_text`) in first-seen order, and the
edge cases listed in EDGE, with the Hugging Face `tokenizers` library. The Rust test enumerates
the same texts in the same order; the fixture stores the texts only for the edge cases.

    python -I experiments/static_embed/wordpiece_fixture.py \
        --tokenizer target/embed/models/static-similarity-mrl-multilingual-v1/0_StaticEmbedding/tokenizer.json \
        --out crates/glev-embed/tests/fixtures/wordpiece-ids.json
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = [ROOT / "crates/glev-general-router/tests/fixtures/cases.jsonl", ROOT / "crates/glev-eval/suites/blind-v1.jsonl"]

EDGE = [
    "", " ", "\t\n\r", "Hello, World!", "Héllo wörld — naïve café façade",
    "ÅNGSTRÖM İstanbul ΣΟΦΟΣ straße ﬁne", "Ｆｕｌｌ　ｗｉｄｔｈ　１２３", "ｶﾀｶﾅ ﾃﾞｰﾀ",
    "東京タワーの高さは？", "閲覧者がアクセスできる文書を検索して", "한국어 문장 테스트", "Привет, мир!",
    "مرحبا بالعالم", "नमस्ते दुनिया", "สวัสดีชาวโลก", "emoji 😀👍🏽 and ♥ ★",
    "zero​width‍joiner﻿bom", "soft­hyphen", "ctrl\x01\x07\x7fchars\x00nul�",
    "tab\tsep　ideographic nbsp", "a" * 100, "a" * 101, "x" + "é" * 100,
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "[CLS] [SEP] [MASK] [PAD] [UNK] [unused1] [CLS][SEP]x[MASK]y", "[[CLS]]",
    "https://example.com/papers/graphrag?q=long%20context&x=1", "e-mail: a.b@c.d; #tag $5 100% ~/x",
    "C++ / C# / F#", "1,234.56 ٣٤٥ ⅷ ①②", "ǅ ǈ ǋ ǲ", "𠀋𠮟 𪚲 𫝆", "Ｑ＆Ａ：何？「引用」『二重』【括弧】",
    "ー〜…‥・", "ゔゕゖ ゟ ヷヸヹヺ ㇰㇱ", "Ǆ ǅ ǆ", "ﬀ ﬃ ﬄ", "Ⅻ ⅻ", "℃ ℉ № ™",
]


def card_texts(context):
    for op in context["operations"]:
        params = ", ".join(f"{p['name']}:{p['type']}" for p in op.get("parameters", []))
        yield f"{op['id']}. {op['description']} Parameters: {params}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.tokenizer).read_bytes()
    tok = Tokenizer.from_str(raw.decode())
    questions, cards, seen = [], [], set()
    for path in FIXTURES:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            questions.append(case["question"])
            for text in card_texts(case["context"]):
                if text not in seen:
                    seen.add(text)
                    cards.append(text)
    ids = lambda text: tok.encode(text, add_special_tokens=False).ids
    out = {
        "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "tokenizers_version": tokenizers.__version__,
        "questions": [ids(t) for t in questions],
        "cards": [ids(t) for t in cards],
        "edge": [[t, ids(t)] for t in EDGE],
    }
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    text = text.replace("],[", "],\n[")
    Path(args.out).write_text(text + "\n")
    print(len(questions), "questions,", len(cards), "cards,", len(EDGE), "edge cases,", len(text), "bytes")


if __name__ == "__main__":
    main()
