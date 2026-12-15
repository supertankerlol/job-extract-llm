"""Small data helpers: JSONL IO, HTML cleanup, dedupe and a reproducible split."""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
from collections.abc import Iterable, Iterator
from html.parser import HTMLParser
from pathlib import Path

_BLOCK_TAGS = {"p", "br", "li", "ul", "ol", "div", "h1", "h2", "h3", "h4", "tr"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_text(raw: str) -> str:
    """Turn hh.ru description HTML into plain text with line breaks and list dashes."""
    parser = _TextExtractor()
    parser.feed(raw or "")
    text = html.unescape("".join(parser.parts))
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def dedupe(rows: Iterable[dict], key: str = "text") -> list[dict]:
    """Drop rows whose text repeats (the same posting is often re-published)."""
    seen: set[str] = set()
    out: list[dict] = []
    for row in rows:
        h = text_hash(row[key])
        if h not in seen:
            seen.add(h)
            out.append(row)
    return out


def split(rows: list[dict], n_gold: int, seed: int = 13) -> tuple[list[dict], list[dict]]:
    """Reproducible split into a gold (eval) set and a training pool. Order-independent."""
    ordered = sorted(rows, key=lambda r: str(r["id"]))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[:n_gold], ordered[n_gold:]


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Dedupe raw postings and split gold/train.")
    p.add_argument("--raw", default="data/raw/vacancies.jsonl")
    p.add_argument("--gold-out", default="data/gold_candidates.jsonl")
    p.add_argument("--train-out", default="data/train_pool.jsonl")
    p.add_argument("--n-gold", type=int, default=200)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    rows = dedupe(read_jsonl(args.raw))
    gold, train = split(rows, args.n_gold, args.seed)
    write_jsonl(args.gold_out, gold)
    write_jsonl(args.train_out, train)
    print(f"{len(rows)} unique postings -> gold {len(gold)}, train pool {len(train)}")


if __name__ == "__main__":
    main()
