"""Output schema for a job posting.

The JSON schema sent to the model has no numeric or length constraints on purpose:
OpenAI strict mode and some grammar backends reject them. Value checks live in
pydantic validators and run after parsing, so every backend gets the same rules.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

Seniority = Literal["intern", "junior", "middle", "senior", "lead", "unknown"]
Employment = Literal["full_time", "part_time", "contract", "internship", "unknown"]
WorkFormat = Literal["office", "remote", "hybrid", "unknown"]
Currency = Literal["KZT", "USD", "EUR", "RUB"]
SalaryPeriod = Literal["month", "year", "hour"]
EnglishLevel = Literal["none", "basic", "intermediate", "upper_intermediate", "advanced", "unknown"]

MAX_SKILLS = 25


class Vacancy(BaseModel):
    """Fields extracted from one job posting."""

    model_config = ConfigDict(extra="forbid")

    title: str
    seniority: Seniority
    employment: Employment
    work_format: WorkFormat
    city: str | None
    salary_min: int | None
    salary_max: int | None
    salary_currency: Currency | None
    salary_period: SalaryPeriod | None
    experience_years_min: float | None
    english_level: EnglishLevel
    skills: list[str]

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("title must not be empty")
        return v

    @field_validator("salary_min", "salary_max")
    @classmethod
    def _salary_non_negative(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError("salary must be >= 0")
        return v

    @field_validator("experience_years_min")
    @classmethod
    def _experience_range(cls, v: float | None) -> float | None:
        if v is not None and not 0 <= v <= 30:
            raise ValueError("experience_years_min must be between 0 and 30")
        return v

    @field_validator("skills")
    @classmethod
    def _clean_skills(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for s in v:
            s = s.strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        if len(out) > MAX_SKILLS:
            raise ValueError(f"at most {MAX_SKILLS} skills")
        return out

    @model_validator(mode="after")
    def _salary_consistent(self) -> Vacancy:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min must be <= salary_max")
        has_amount = self.salary_min is not None or self.salary_max is not None
        if has_amount and self.salary_currency is None:
            raise ValueError("salary_currency is required when a salary is given")
        if not has_amount and (self.salary_currency or self.salary_period):
            raise ValueError("salary_currency/period must be null when there is no salary")
        return self


def json_schema() -> dict:
    """JSON schema for structured outputs (vLLM / OpenAI response_format)."""
    return Vacancy.model_json_schema()


def response_format() -> dict:
    """OpenAI-compatible response_format block, accepted by vLLM and OpenAI."""
    return {
        "type": "json_schema",
        "json_schema": {"name": "vacancy", "schema": json_schema(), "strict": True},
    }


FIELDS: tuple[str, ...] = tuple(Vacancy.model_fields)
