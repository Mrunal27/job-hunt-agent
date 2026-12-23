"""Tests for the mock job_search tool and the sample job file it reads."""

import pytest
from pydantic import ValidationError

from config import settings
from models import Job
from tools.job_search import JobSearchInput, job_search, load_jobs

EXPECTED_MOCK_JOBS = 20


def make_job(job_id: str, title: str, *, description: str = "", **extra: object) -> Job:
    """Build a Job with only the fields a test cares about."""
    data: dict[str, object] = {
        "id": job_id,
        "title": title,
        "company": "Acme",
        "location": "Bangalore, India",
        "description": description,
    }
    data.update(extra)
    return Job.model_validate(data)


SAMPLE_JOBS = [
    make_job("j1", "AI Engineer", description="Python and LLM agents", remote=True),
    make_job("j2", "Java Developer", description="Spring services", location="Pune, India"),
    make_job("j3", "Email Marketing Lead", description="Campaigns and newsletters"),
    make_job("j4", "Python Developer", description="Django apps", remote=True),
]


def search(**kwargs: object) -> list[str]:
    """Run job_search on SAMPLE_JOBS and return the matching ids in order."""
    args = JobSearchInput.model_validate(kwargs)
    return [job.id for job in job_search(args, jobs=SAMPLE_JOBS).jobs]


def test_mock_file_has_twenty_valid_unique_jobs() -> None:
    jobs = load_jobs()
    assert len(jobs) == EXPECTED_MOCK_JOBS
    assert len({job.id for job in jobs}) == EXPECTED_MOCK_JOBS


def test_matches_keyword_in_title_or_description() -> None:
    assert search(query="spring") == ["j2"]


def test_match_is_case_insensitive() -> None:
    assert search(query="DJANGO") == ["j4"]


def test_matches_whole_words_only() -> None:
    # "ai" must not match inside "email"
    assert search(query="ai") == ["j1"]


def test_more_keyword_hits_rank_first() -> None:
    # j1 matches both words, j4 matches only "python"
    assert search(query="python llm") == ["j1", "j4"]


def test_remote_only_drops_onsite_jobs() -> None:
    assert search(query="developer", remote_only=True) == ["j4"]


def test_location_filter_is_case_insensitive_substring() -> None:
    assert search(query="developer", location="pune") == ["j2"]


def test_no_match_returns_empty_result() -> None:
    result = job_search(JobSearchInput(query="kubernetes"), jobs=SAMPLE_JOBS)
    assert result.jobs == []
    assert result.total_matches == 0


def test_limit_caps_jobs_but_total_counts_every_match() -> None:
    result = job_search(JobSearchInput(query="developer", limit=1), jobs=SAMPLE_JOBS)
    assert len(result.jobs) == 1
    assert result.total_matches == 2


def test_limit_defaults_to_config_value() -> None:
    assert JobSearchInput(query="x").limit == settings.job_search_default_limit


@pytest.mark.parametrize(
    "bad_input",
    [
        {"query": ""},
        {"query": "x", "limit": 0},
        {"query": "x", "limit": settings.job_search_max_limit + 1},
    ],
)
def test_input_rejects_invalid_arguments(bad_input: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        JobSearchInput.model_validate(bad_input)


def test_searches_the_mock_file_when_no_jobs_given() -> None:
    result = job_search(JobSearchInput(query="sdet"))
    assert result.total_matches > 0
