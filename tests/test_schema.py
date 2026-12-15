import pytest
from pydantic import ValidationError

from jobx.schema import FIELDS, Vacancy, json_schema, response_format


def test_valid_label_passes(good):
    v = Vacancy.model_validate(good)
    assert v.salary_min == 800000


def test_salary_order_enforced(good):
    good["salary_min"], good["salary_max"] = 2_000_000, 1_000_000
    with pytest.raises(ValidationError):
        Vacancy.model_validate(good)


def test_currency_required_with_salary(good):
    good["salary_currency"] = None
    with pytest.raises(ValidationError):
        Vacancy.model_validate(good)


def test_no_currency_without_salary(good):
    good.update(salary_min=None, salary_max=None)
    with pytest.raises(ValidationError):
        Vacancy.model_validate(good)  # currency/period still set
    good.update(salary_currency=None, salary_period=None)
    Vacancy.model_validate(good)


def test_extra_fields_rejected(good):
    good["company"] = "ACME"
    with pytest.raises(ValidationError):
        Vacancy.model_validate(good)


def test_skills_deduplicated_case_insensitive(good):
    good["skills"] = ["Python", "python ", "SQL", ""]
    assert Vacancy.model_validate(good).skills == ["Python", "SQL"]


def test_bad_enum_rejected(good):
    good["seniority"] = "rockstar"
    with pytest.raises(ValidationError):
        Vacancy.model_validate(good)


def test_json_schema_is_strict_compatible():
    s = json_schema()
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(FIELDS)
    rf = response_format()
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True


def test_few_shot_example_matches_schema():
    from jobx.prompts import FEW_SHOT_OUTPUT

    Vacancy.model_validate(FEW_SHOT_OUTPUT)
