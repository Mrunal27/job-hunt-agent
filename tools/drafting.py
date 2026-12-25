"""draft_bullets tool: Claude tailors resume bullets to a job; code checks they're grounded."""

import re
from pathlib import Path

from pydantic import BaseModel, Field

from config import settings
from llm.client import LLMClient
from models import DraftedBullet, Job, JobDraft
from tools.cache import cache_key, load_cached, save_cached
from tools.job_search import load_jobs
from tools.prompts import DRAFTING_PROMPT
from tools.registry import ToolOutput
from tools.resume import extract_text, parse_resume

DRAFT_BULLETS = "draft_bullets"

# Typographic characters that PDFs and Claude use interchangeably with plain ones.
PLAIN_CHARACTERS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")  # 60, 2,400, 3.5


class BulletDraft(BaseModel):
    """One bullet as Claude writes it, before the grounding check."""

    text: str = Field(description="The tailored bullet: one line, starting with a strong verb.")
    evidence: str = Field(description="The resume passage that backs it, copied exactly.")


class BulletDrafts(BaseModel):
    """What Claude returns for one job."""

    bullets: list[BulletDraft] = Field(description="The tailored bullets, strongest first.")


class DraftBulletsInput(BaseModel):
    """The arguments Claude sends when it calls draft_bullets."""

    job_id: str = Field(description="Id of one job from the score_jobs results.")


class DraftBulletsResult(ToolOutput, JobDraft):
    """What draft_bullets returns to Claude: the job's bullets, each grounding-checked."""


def normalize(text: str) -> str:
    """Lower-case, plain punctuation and single spaces, so line breaks and case don't matter."""
    return " ".join(text.translate(PLAIN_CHARACTERS).lower().split())


def numbers_in(text: str) -> set[str]:
    """Every number in the text, without thousands separators: '2,400 tests' -> {'2400'}."""
    return {match.replace(",", "") for match in NUMBER.findall(text)}


def check_grounding(draft: BulletDraft, resume_text: str) -> DraftedBullet:
    """Flag a bullet whose evidence isn't in the resume or that adds numbers the resume lacks."""
    issues = []
    evidence = normalize(draft.evidence)
    if not evidence or evidence not in normalize(resume_text):
        issues.append("evidence quote not found in the resume")
    invented = numbers_in(draft.text) - numbers_in(resume_text)
    if invented:
        issues.append(f"numbers not in the resume: {', '.join(sorted(invented))}")
    return DraftedBullet(
        text=draft.text, evidence=draft.evidence, grounded=not issues, issues=issues
    )


def draft_bullets(
    args: DraftBulletsInput, resume_path: Path, llm: LLMClient, jobs: list[Job] | None = None
) -> DraftBulletsResult:
    """The draft_bullets tool: tailored, grounding-checked bullets for one job."""
    by_id = {job.id: job for job in (load_jobs() if jobs is None else jobs)}
    job = by_id.get(args.job_id)
    if job is None:
        raise ValueError(f"unknown job id: {args.job_id}; use an id from score_jobs")
    resume, usage = parse_resume(extract_text(resume_path), llm)
    name = f"draft-{cache_key(settings.drafting_version, resume.raw_text, job.model_dump_json())}"
    drafts = load_cached(settings.cache_dir, name, BulletDrafts)
    if drafts is None:
        posting = f"{job.title} at {job.company} ({job.location})\n\n{job.description}"
        drafts, spent = llm.parse(
            system=DRAFTING_PROMPT,
            prompt=f"<resume>\n{resume.raw_text}\n</resume>\n\n<job>\n{posting}\n</job>",
            output_model=BulletDrafts,
            effort=settings.tool_effort,
        )
        save_cached(settings.cache_dir, name, drafts)  # Claude's raw draft, not the verdicts
        usage = usage + spent
    bullets = [check_grounding(draft, resume.raw_text) for draft in drafts.bullets]
    return DraftBulletsResult(job_id=job.id, bullets=bullets, usage=usage)
