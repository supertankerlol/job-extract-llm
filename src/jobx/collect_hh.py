"""Download IT job postings for Kazakhstan from the hh.ru API.

hh.ru closed anonymous access to /vacancies in 2026: requests now need an application
token from https://dev.hh.ru (set HH_TOKEN). Without one, use jobx.load_kaggle_hh.

    HH_TOKEN=... python -m jobx.collect_hh --email you@example.com --max-per-query 300

Respect hh.ru's API terms: keep the request rate low and use the data for research only.
The raw data stays in data/ and is not committed to git.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from jobx.data import html_to_text, read_jsonl

API = "https://api.hh.ru"
AREA_KAZAKHSTAN = 40

DEFAULT_QUERIES = [
    "python",
    "java",
    "golang",
    "frontend",
    "backend",
    "fullstack",
    "devops",
    "data analyst",
    "data scientist",
    "machine learning",
    "qa",
    "1c",
    "android",
    "ios",
    "системный администратор",
    "аналитик",
    "product manager",
    "sql",
]


class HHClient:
    def __init__(self, email: str, delay_s: float = 0.35, timeout_s: float = 20.0) -> None:
        agent = f"job-extract-llm/0.1 ({email})"
        self.headers = {"User-Agent": agent, "HH-User-Agent": agent}
        token = os.environ.get("HH_TOKEN")
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.delay_s = delay_s
        self.timeout_s = timeout_s

    def get(self, path: str, params: dict | None = None, retries: int = 3) -> dict:
        url = f"{API}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        for attempt in range(retries):
            time.sleep(self.delay_s)
            req = urllib.request.Request(url, headers=self.headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 403:
                    sys.exit(
                        "hh.ru returned 403: the vacancy API needs an application token "
                        "(set HH_TOKEN). Without one, use: python -m jobx.load_kaggle_hh"
                    )
                if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
            except urllib.error.URLError:
                if attempt < retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError("unreachable")

    def search_ids(self, query: str, limit: int) -> list[str]:
        ids: list[str] = []
        page = 0
        while len(ids) < limit:
            data = self.get(
                "/vacancies",
                {"text": query, "area": AREA_KAZAKHSTAN, "per_page": 100, "page": page},
            )
            ids += [item["id"] for item in data.get("items", [])]
            page += 1
            if page >= data.get("pages", 0):
                break
        return ids[:limit]


def to_record(v: dict) -> dict:
    """Keep the posting text plus hh's own structured fields for later sanity checks."""
    text = f"{v.get('name', '')}\n\n{html_to_text(v.get('description', ''))}"
    return {
        "id": f"hh-{v['id']}",
        "text": text,
        "source": "hh.kz",
        "url": v.get("alternate_url"),
        "hh_meta": {
            "salary": v.get("salary"),
            "experience": (v.get("experience") or {}).get("id"),
            "schedule": (v.get("schedule") or {}).get("id"),
            "employment": (v.get("employment") or {}).get("id"),
            "area": (v.get("area") or {}).get("name"),
            "key_skills": [s.get("name") for s in v.get("key_skills") or []],
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--email", required=True, help="Contact email for the User-Agent header.")
    p.add_argument("--out", default="data/raw/vacancies.jsonl")
    p.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    p.add_argument("--max-per-query", type=int, default=300)
    args = p.parse_args()

    client = HHClient(args.email)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}  # resume after a crash

    ids: list[str] = []
    for q in args.queries:
        found = client.search_ids(q, args.max_per_query)
        print(f"{q!r}: {len(found)} postings", flush=True)
        ids += found
    todo = [i for i in dict.fromkeys(ids) if f"hh-{i}" not in done]
    print(f"{len(todo)} new postings to download ({len(done)} already saved)")

    with out.open("a", encoding="utf-8") as f:
        for n, vid in enumerate(todo, 1):
            try:
                record = to_record(client.get(f"/vacancies/{vid}"))
            except urllib.error.HTTPError as e:
                print(f"skip {vid}: HTTP {e.code}")
                continue
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                f.flush()
                print(f"{n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
