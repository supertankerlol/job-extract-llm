import pytest

from jobx.evals import FIELDS, bootstrap_ci, paired_diff, score_example, summarize


def test_perfect_prediction_scores_one(good):
    s = score_example(good, dict(good))
    assert all(s[f] == 1.0 for f in FIELDS)
    assert s["overall"] == 1.0 and s["core_exact"] == 1.0


def test_missing_prediction_scores_zero(good):
    s = score_example(good, None)
    assert s["overall"] == 0.0 and s["valid"] == 0.0


def test_salary_within_two_percent_counts(good):
    pred = dict(good, salary_min=810000)  # +1.25%
    assert score_example(good, pred)["salary_min"] == 1.0
    pred = dict(good, salary_min=900000)  # +12.5%
    assert score_example(good, pred)["salary_min"] == 0.0


def test_skill_aliases_and_case(good):
    pred = dict(good, skills=["python", "django", "postgres", "docker"])
    assert score_example(good, pred)["skills"] == 1.0
    pred = dict(good, skills=["Python", "Django"])
    assert score_example(good, pred)["skills"] == pytest.approx(2 * 1 * 0.5 / 1.5)


def test_city_normalisation(good):
    assert score_example(good, dict(good, city="Алматы"))["city"] == 1.0


def test_core_exact_ignores_title_and_skills(good):
    s = score_example(good, dict(good, title="Backend Engineer", skills=["Go"]))
    assert s["core_exact"] == 1.0 and s["overall"] < 1.0


def test_summary_counts_missing_ids_as_invalid(good):
    gold = [{"id": "a", "label": good}, {"id": "b", "label": good}]
    preds = [{"id": "a", "output": good, "latency_s": 0.5, "completion_tokens": 80}]
    s = summarize(gold, preds)
    assert s["n"] == 2 and s["metrics"]["valid"]["mean"] == 0.5


def test_bootstrap_ci_brackets_mean():
    vals = [1.0] * 80 + [0.0] * 20
    lo, hi = bootstrap_ci(vals)
    assert lo < 0.8 < hi and hi - lo < 0.2


def test_paired_diff_detects_clear_win(good):
    gold = [{"id": str(i), "label": good} for i in range(60)]
    a = [{"id": str(i), "output": None} for i in range(60)]
    b = [{"id": str(i), "output": good} for i in range(60)]
    d = paired_diff(gold, a, b, n=500)
    assert d["mean_diff"] == 1.0 and d["p_b_not_better"] == 0.0
