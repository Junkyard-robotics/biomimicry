"""Helpers shared by tests (kept out of conftest so they can be imported by name)."""

from __future__ import annotations

import warnings
from importlib.util import find_spec
from pathlib import Path

from biomimicry import api

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def build(folder: Path, example: str, capture_set: str) -> Path:
    project = folder / f"{example}-{capture_set}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        api.init(project, media=EXAMPLES / example, capture_set=capture_set, force=True)
        api.run(project)
        if find_spec("biomimicry.verify"):
            api.verify(project)
    return project
