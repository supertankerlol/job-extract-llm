"""Convert the public Kaggle dataset "HH.ru IT vacancies" into our JSONL format.

hh.ru closed anonymous access to its vacancy API in 2026, so the project uses a public
snapshot instead: 47k IT postings with full descriptions (Moscow and Saint Petersburg,
Oct-Dec 2021), https://www.kaggle.com/datasets/vyacheslavpanteleev1/hhru-it-vacancies-from-20211025-to-20211202

In a Kaggle notebook: Add Input -> search "HH.ru IT vacancies" -> Add, then

    python -m jobx.load_kaggle_hh --n 2500

The raw data is not committed to git.
"""

from __future__ import annotations

import argparse
import csv
import glob
import random
import sys

from jobx.data import html_to_text, write_jsonl

DEFAULT_GLOB = "/kaggle/input/**/IT_vacancies_full.csv"


def _pick(row: dict, *names: str) -> str:
    """Case-insensitive column lookup; the dataset's header names vary in case."""
    lower = {k.lower().strip(): v for k, v in row.items() if k}
    for n in names:
        v = lower.get(n.lower())
        if v not in (None, ""):
            return v
    return ""


def to_record(row: dict) -> dict | None:
    vid = _pick(row, "Ids", "id")
    name = _pick(row, "Name", "name")
    desc = html_to_text(_pick(row, "Description", "description"))
    if not vid or not desc:
        return None
    return {
        "id": f"hh21-{vid}",
        "text": f"{name}\n\n{desc}",
        "source": "kaggle:hhru-it-vacancies-2021",
        "hh_meta": {
            "salary_from": _pick(row, "From") or None,
            "salary_to": _pick(row, "To") or None,
            "experience": _pick(row, "Experience") or None,
            "schedule": _pick(row, "Schedule") or None,
            "key_skills": _pick(row, "Keys") or None,
            "area": _pick(row, "Area", "City") or None,
        },
    }


def load(path: str, n: int, seed: int = 13, max_chars: int = 6000) -> list[dict]:
    """Read the CSV, drop empty and very long postings, return a reproducible sample of n."""
    csv.field_size_limit(sys.maxsize)
    rows: list[dict] = []
    with open(path, encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rec = to_record(raw)
            if rec and len(rec["text"]) <= max_chars:
                rows.append(rec)
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main() -> None:
    p = argparse.ArgumentParser(description="Sample the Kaggle hh.ru IT dataset into JSONL.")
    p.add_argument("--csv", default=None, help=f"Path to the CSV (default: {DEFAULT_GLOB})")
    p.add_argument("--n", type=int, default=2500, help="How many postings to keep")
    p.add_argument("--out", default="data/raw/vacancies.jsonl")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    path = args.csv
    if path is None:
        found = glob.glob(DEFAULT_GLOB, recursive=True)
        if not found:
            sys.exit("CSV not found. In Kaggle: Add Input -> 'HH.ru IT vacancies' -> Add.")
        path = found[0]
    rows = load(path, args.n, args.seed)
    write_jsonl(args.out, rows)
    print(f"{len(rows)} postings from {path} -> {args.out}")


if __name__ == "__main__":
    main()
