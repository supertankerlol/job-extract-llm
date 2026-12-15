"""Terminal tool to build the gold set: check the teacher's answer and fix it by hand.

    python -m jobx.label --candidates data/gold_candidates.jsonl \\
        --pre runs/preds/teacher-gold.jsonl --out data/gold.jsonl

Commands at the prompt:
  Enter            accept the label as shown
  field=value      set a field, e.g. seniority=junior, salary_max=null, city=Almaty
  skills=A,B,C     replace the skill list
  skills+=A,B      add skills          skills-=A     remove skills
  m                show the full posting
  s                skip this posting   q             save and quit
The tool resumes where you stopped. Never edit gold labels after you start comparing
models, or the comparison is no longer fair.
"""

from __future__ import annotations

import argparse
import json
import textwrap

from pydantic import ValidationError

from jobx.data import read_jsonl
from jobx.schema import Vacancy

BLANK = {
    "title": "",
    "seniority": "unknown",
    "employment": "unknown",
    "work_format": "unknown",
    "city": None,
    "salary_min": None,
    "salary_max": None,
    "salary_currency": None,
    "salary_period": None,
    "experience_years_min": None,
    "english_level": "unknown",
    "skills": [],
}


def _parse_value(field: str, raw: str):  # noqa: ANN202
    raw = raw.strip()
    if raw.lower() in ("null", "none", ""):
        return None
    if field in ("salary_min", "salary_max"):
        return int(raw.replace(" ", "").replace("_", ""))
    if field == "experience_years_min":
        return float(raw.replace(",", "."))
    return raw


def apply_command(label: dict, cmd: str) -> dict:
    """Return a new label with one edit command applied. Raises ValueError on bad input."""
    label = dict(label)
    if cmd.startswith("skills+="):
        add = [s.strip() for s in cmd[len("skills+=") :].split(",") if s.strip()]
        label["skills"] = list(label.get("skills", [])) + add
    elif cmd.startswith("skills-="):
        drop = {s.strip().lower() for s in cmd[len("skills-=") :].split(",")}
        label["skills"] = [s for s in label.get("skills", []) if s.lower() not in drop]
    elif cmd.startswith("skills="):
        label["skills"] = [s.strip() for s in cmd[len("skills=") :].split(",") if s.strip()]
    elif "=" in cmd:
        field, value = cmd.split("=", 1)
        field = field.strip()
        if field not in BLANK:
            raise ValueError(f"unknown field {field!r}")
        label[field] = _parse_value(field, value)
    else:
        raise ValueError(f"unknown command {cmd!r}")
    return label


def _show(item: dict, label: dict, full: bool = False) -> None:
    text = item["text"] if full else textwrap.shorten(item["text"], 1500, placeholder=" [...]")
    print("\n" + "=" * 80 + f"\n{item['id']}\n" + "-" * 80)
    print(text)
    print("-" * 80)
    print(json.dumps(label, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Review teacher labels to build the gold set.")
    p.add_argument("--candidates", default="data/gold_candidates.jsonl")
    p.add_argument("--pre", default="runs/preds/teacher-gold.jsonl")
    p.add_argument("--out", default="data/gold.jsonl")
    args = p.parse_args()

    pre = {r["id"]: r.get("output") for r in read_jsonl(args.pre)}
    done = {r["id"] for r in read_jsonl(args.out)}
    todo = [c for c in read_jsonl(args.candidates) if c["id"] not in done]
    print(f"{len(done)} labelled, {len(todo)} to go. Type ? for help.")

    with open(args.out, "a", encoding="utf-8") as out:
        for item in todo:
            start = pre.get(item["id"]) or dict(BLANK)
            label, edited, full = dict(start), False, False
            while True:
                _show(item, label, full)
                cmd = input("> ").strip()
                if cmd == "?":
                    print(__doc__)
                    continue
                if cmd == "q":
                    print("Saved. Bye.")
                    return
                if cmd == "s":
                    break
                if cmd == "m":
                    full = True
                    continue
                if cmd == "":
                    try:
                        clean = Vacancy.model_validate(label).model_dump(mode="json")
                    except ValidationError as e:
                        print(f"Not valid yet: {e.errors()[0]['msg']}")
                        continue
                    rec = {
                        "id": item["id"],
                        "text": item["text"],
                        "label": clean,
                        "edited": edited,
                        "from_teacher": pre.get(item["id"]) is not None,
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    break
                try:
                    label = apply_command(label, cmd)
                    edited = True
                except ValueError as e:
                    print(f"Error: {e}")


if __name__ == "__main__":
    main()
