"""A small JSON-file cache for Pydantic models, keyed by a hash of the inputs."""

import hashlib
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)

KEY_LENGTH = 16  # hex characters of the SHA-256 digest; plenty to avoid collisions here
PART_SEPARATOR = "\x1f"  # ASCII unit separator: can't appear in ordinary text


def cache_key(*parts: str) -> str:
    """A short, stable key from every input that decides the cached result."""
    digest = hashlib.sha256(PART_SEPARATOR.join(parts).encode("utf-8")).hexdigest()
    return digest[:KEY_LENGTH]


def load_cached(cache_dir: Path, name: str, model: type[ModelT]) -> ModelT | None:
    """The cached value, or None if it is missing or no longer fits the model."""
    path = cache_dir / f"{name}.json"
    if not path.exists():
        return None
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError:
        return None  # written by an older version of the model: recompute it


def save_cached(cache_dir: Path, name: str, value: BaseModel) -> None:
    """Write a value to the cache, creating the folder if needed."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{name}.json").write_text(value.model_dump_json(indent=2), encoding="utf-8")
