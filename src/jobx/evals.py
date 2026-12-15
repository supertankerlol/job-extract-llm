"""Evaluate predictions against the human-checked gold set.

    python -m jobx.evals score   --gold data/gold.jsonl --pred runs/preds/a.jsonl --name a
    python -m jobx.evals compare --gold data/gold.jsonl --a runs/preds/a.jsonl \\
                                 --b runs/preds/b.jsonl

Every field gets a score in [0, 1] per example. "overall" is the mean of the field
scores; "core_exact" is 1 only if every field except title and skills is exactly right.
Confidence intervals come from a bootstrap over examples; comparisons use a paired
bootstrap, because both models answer the same postings.
"""

from __future__ import annotations

import argparse
import random
import re
import statistics
from collections.abc import Callable
from pathlib import Path

from jobx.data import read_jsonl

CATEGORICAL = (
    "seniority",
    "employment",
    "work_format",
    "english_level",
    "salary_currency",
    "salary_period",
)
SALARY = ("salary_min", "salary_max")
CORE = CATEGORICAL + SALARY + ("experience_years_min", "city")
FIELDS = ("title",) + CORE + ("skills",)

SKILL_ALIASES = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "py": "python",
    "golang": "go",
    "react.js": "react",
    "reactjs": "react",
    "node": "node.js",
    "nodejs": "node.js",
    "vue.js": "vue",
    "vuejs": "vue",
    "ms sql": "sql server",
    "mssql": "sql server",
    "1с": "1c",
    "power bi": "powerbi",
}
CITY_ALIASES = {
    "алматы": "almaty",
    "алма-ата": "almaty",
    "almaty": "almaty",
    "астана": "astana",
    "нур-султан": "astana",
    "nur-sultan": "astana",
    "astana": "astana",
    "шымкент": "shymkent",
    "shymkent": "shymkent",
    "караганда": "karaganda",
}


def norm_skill(s: str) -> str:
    s = s.strip().lower().rstrip(".,;")
    return SKILL_ALIASES.get(s, s)


def norm_city(c: str | None) -> str | None:
    if c is None:
        return None
    c = c.strip().lower()
    return CITY_ALIASES.get(c, c) or None


def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[^\w+#.]+", s.lower()) if t]


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def _num_match(pred, gold, rel: float = 0.0, abs_tol: float = 0.0) -> float:  # noqa: ANN001
    if pred is None and gold is None:
        return 1.0
    if pred is None or gold is None:
        return 0.0
    return float(abs(pred - gold) <= max(abs_tol, rel * abs(gold)))


def score_example(gold: dict, pred: dict | None) -> dict[str, float]:
    if pred is None:
        scores = dict.fromkeys(FIELDS, 0.0)
    else:
        scores = {f: float(pred.get(f) == gold.get(f)) for f in CATEGORICAL}
        for f in SALARY:
            scores[f] = _num_match(pred.get(f), gold.get(f), rel=0.02)
        scores["experience_years_min"] = _num_match(
            pred.get("experience_years_min"), gold.get("experience_years_min"), abs_tol=0.5
        )
        scores["city"] = float(norm_city(pred.get("city")) == norm_city(gold.get("city")))
        scores["title"] = f1(set(_tokens(pred.get("title", ""))), set(_tokens(gold["title"])))
        scores["skills"] = f1(
            {norm_skill(s) for s in pred.get("skills", [])},
            {norm_skill(s) for s in gold.get("skills", [])},
        )
    scores["overall"] = statistics.fmean(scores[f] for f in FIELDS)
    scores["core_exact"] = float(all(scores[f] == 1.0 for f in CORE))
    scores["valid"] = float(pred is not None)
    return scores


def bootstrap_ci(
    values: list[float], n: int = 2000, seed: int = 0, stat: Callable = statistics.fmean
) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(values)
    samples = sorted(stat([values[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
    return samples[int(0.025 * n)], samples[int(0.975 * n) - 1]


def per_example(gold_rows: list[dict], pred_rows: list[dict]) -> dict[str, dict]:
    """Scores keyed by gold id. A gold id with no prediction counts as invalid."""
    preds = {r["id"]: r for r in pred_rows}
    return {
        g["id"]: score_example(g["label"], (preds.get(g["id"]) or {}).get("output"))
        for g in gold_rows
    }


def summarize(gold_rows: list[dict], pred_rows: list[dict]) -> dict:
    by_id = per_example(gold_rows, pred_rows)
    metrics = {}
    for key in ("overall", "core_exact", "valid", *FIELDS):
        vals = [s[key] for s in by_id.values()]
        lo, hi = bootstrap_ci(vals)
        metrics[key] = {"mean": statistics.fmean(vals), "ci95": (lo, hi)}
    ids = set(by_id)
    lat = sorted(r["latency_s"] for r in pred_rows if r["id"] in ids and "latency_s" in r)
    out_tok = [r.get("completion_tokens", 0) for r in pred_rows if r["id"] in ids]
    return {
        "n": len(by_id),
        "metrics": metrics,
        "latency_p50_s": lat[len(lat) // 2] if lat else None,
        "latency_p95_s": lat[int(len(lat) * 0.95) - 1] if lat else None,
        "mean_completion_tokens": statistics.fmean(out_tok) if out_tok else None,
    }


def paired_diff(
    gold_rows: list[dict],
    a_rows: list[dict],
    b_rows: list[dict],
    key: str = "overall",
    n: int = 2000,
    seed: int = 0,
) -> dict:
    """Mean of (b - a) per example with a paired bootstrap CI."""
    a, b = per_example(gold_rows, a_rows), per_example(gold_rows, b_rows)
    diffs = [b[i][key] - a[i][key] for i in a]
    lo, hi = bootstrap_ci(diffs, n=n, seed=seed)
    rng = random.Random(seed)
    k = len(diffs)
    not_better = sum(
        statistics.fmean(diffs[rng.randrange(k)] for _ in range(k)) <= 0 for _ in range(n)
    )
    return {
        "key": key,
        "n": k,
        "mean_diff": statistics.fmean(diffs),
        "ci95": (lo, hi),
        "p_b_not_better": not_better / n,
    }


def _fmt(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{m['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def report_markdown(name: str, s: dict) -> str:
    lines = [f"### {name}", "", f"n = {s['n']}", "", "| metric | mean [95% CI] |", "| --- | --- |"]
    lines += [f"| {k} | {_fmt(m)} |" for k, m in s["metrics"].items()]
    if s["latency_p50_s"] is not None:
        lines += [
            "",
            f"Latency p50 {s['latency_p50_s']:.2f} s, p95 {s['latency_p95_s']:.2f} s; "
            f"mean completion tokens {s['mean_completion_tokens']:.0f}.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate extraction predictions.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--gold", required=True)
    sc.add_argument("--pred", required=True)
    sc.add_argument("--name", default=None)
    sc.add_argument("--report", default=None, help="Append a markdown table to this file")
    cp = sub.add_parser("compare")
    cp.add_argument("--gold", required=True)
    cp.add_argument("--a", required=True)
    cp.add_argument("--b", required=True)
    cp.add_argument("--key", default="overall")
    args = p.parse_args()

    gold = read_jsonl(args.gold)
    if args.cmd == "score":
        name = args.name or Path(args.pred).stem
        md = report_markdown(name, summarize(gold, read_jsonl(args.pred)))
        print(md)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            with open(args.report, "a", encoding="utf-8") as f:
                f.write(md + "\n")
    else:
        d = paired_diff(gold, read_jsonl(args.a), read_jsonl(args.b), key=args.key)
        lo, hi = d["ci95"]
        print(
            f"{args.key}: B - A = {d['mean_diff']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
            f"P(B not better) = {d['p_b_not_better']:.3f}  (n={d['n']})"
        )


if __name__ == "__main__":
    main()
