import json

import pytest

from jobx.build_sft import build_examples
from jobx.collect_hh import to_record
from jobx.data import dedupe, html_to_text, split
from jobx.label import apply_command


def test_html_to_text_keeps_structure():
    raw = "<p>Требования:</p><ul><li>Python&nbsp;3</li><li>SQL</li></ul><p>Офис</p>"
    assert html_to_text(raw) == "Требования:\n- Python 3\n- SQL\nОфис"


def test_dedupe_ignores_case_and_spaces():
    rows = [{"id": 1, "text": "Python  Dev"}, {"id": 2, "text": "python dev"}]
    assert [r["id"] for r in dedupe(rows)] == [1]


def test_split_is_reproducible_and_order_independent():
    rows = [{"id": f"x{i}", "text": str(i)} for i in range(50)]
    g1, t1 = split(rows, 10)
    g2, _ = split(list(reversed(rows)), 10)
    assert [r["id"] for r in g1] == [r["id"] for r in g2]
    assert len(g1) == 10 and len(t1) == 40


def test_to_record_from_hh_payload():
    v = {
        "id": "123",
        "name": "Python Dev",
        "description": "<p>Нужен Python</p>",
        "alternate_url": "https://hh.kz/vacancy/123",
        "experience": {"id": "between1And3"},
        "key_skills": [{"name": "Python"}],
        "area": {"name": "Алматы"},
    }
    r = to_record(v)
    assert r["id"] == "hh-123" and r["text"] == "Python Dev\n\nНужен Python"
    assert r["hh_meta"]["experience"] == "between1And3"
    assert r["hh_meta"]["key_skills"] == ["Python"]


def test_build_sft_excludes_gold_and_invalid(good):
    pool = [
        {"id": "g", "text": "gold text"},
        {"id": "g2", "text": "Gold  TEXT"},
        {"id": "t", "text": "train text"},
        {"id": "bad", "text": "other"},
    ]
    teacher = [{"id": i, "output": good} for i in ("g", "g2", "t")] + [
        {"id": "bad", "output": None}
    ]
    gold = [{"id": "g", "text": "gold text", "label": good}]
    ex = build_examples(pool, teacher, gold)
    assert [e["id"] for e in ex] == ["t"]  # g by id, g2 by text hash, bad invalid
    assert ex[0]["prompt"][-1]["role"] == "user"
    assert len(ex[0]["prompt"]) == 2  # no few-shot for the student
    assert json.loads(ex[0]["completion"][0]["content"]) == good


def test_label_commands(good):
    lab = apply_command(good, "seniority=junior")
    lab = apply_command(lab, "salary_max=null")
    lab = apply_command(lab, "skills+=Redis, Kafka")
    lab = apply_command(lab, "skills-=docker")
    lab = apply_command(lab, "experience_years_min=1,5")
    assert lab["seniority"] == "junior" and lab["salary_max"] is None
    assert lab["skills"] == ["Python", "Django", "PostgreSQL", "Redis", "Kafka"]
    assert lab["experience_years_min"] == 1.5
    with pytest.raises(ValueError):
        apply_command(good, "company=ACME")


def test_kaggle_loader_reads_csv_and_samples(tmp_path):
    import csv

    from jobx.load_kaggle_hh import load

    path = tmp_path / "IT_vacancies_full.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["Ids", "Employer", "Name", "From", "To", "Experience", "Keys", "Description", "Area"]
        )
        for i in range(10):
            w.writerow(
                [
                    i,
                    "ACME",
                    f"Python Dev {i}",
                    "100000",
                    "",
                    "between1And3",
                    "['Python']",
                    f"<p>Нужен Python {i}</p>",
                    "Москва",
                ]
            )
        w.writerow([99, "ACME", "Empty", "", "", "", "", "", ""])  # no description: dropped
    rows = load(str(path), n=5)
    assert len(rows) == 5 and all(r["id"].startswith("hh21-") for r in rows)
    assert rows[0]["text"].startswith("Python Dev") and "<p>" not in rows[0]["text"]
    assert rows == load(str(path), n=5)  # reproducible
