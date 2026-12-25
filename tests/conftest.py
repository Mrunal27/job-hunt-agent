"""Shared test setup: keep every test away from the real data/ folder."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from config import settings


@pytest.fixture(autouse=True)
def isolated_data_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point the cache and upload folders at a temporary folder for each test.

    Without this, a test's fake resume parse would be cached in data/cache, and the real
    app would later read those fake facts back for the same resume.
    """
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    yield
