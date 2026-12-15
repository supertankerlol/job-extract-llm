import pytest

GOOD = {
    "title": "Python Developer",
    "seniority": "middle",
    "employment": "full_time",
    "work_format": "hybrid",
    "city": "Almaty",
    "salary_min": 800000,
    "salary_max": 1200000,
    "salary_currency": "KZT",
    "salary_period": "month",
    "experience_years_min": 2,
    "english_level": "intermediate",
    "skills": ["Python", "Django", "PostgreSQL", "Docker"],
}


@pytest.fixture
def good() -> dict:
    return dict(GOOD, skills=list(GOOD["skills"]))
